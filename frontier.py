"""
crawler/frontier.py — URL frontier with priority queue and SQLite persistence.

Why SQLite over Redis for a single-machine crawler:
  • Zero infrastructure — no separate server process
  • ACID transactions — crash-safe; if the crawler dies it resumes cleanly
  • Sufficient throughput for single-machine crawling (1 000+ URL ops/s)
  • Easy to inspect: ``sqlite3 frontier.db "SELECT * FROM urls LIMIT 5"``

Switch to Redis when you need multi-machine distributed crawling.

Priority semantics (lower = higher priority):
  0 = seed URLs (crawl first)
  1 = links from seed pages
  2+ = links discovered later
"""
import hashlib
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse


# ──────────────────────────────────────────────────────────────────────
# Data class for a URL that lives in the frontier
# ──────────────────────────────────────────────────────────────────────

@dataclass
class CrawlURL:
    url: str
    priority: int = 1
    depth: int = 0
    domain: str = ""
    added_at: float = 0.0

    def __post_init__(self):
        if not self.domain:
            self.domain = urlparse(self.url).netloc
        if not self.added_at:
            self.added_at = time.time()


# ──────────────────────────────────────────────────────────────────────
# Frontier implementation
# ──────────────────────────────────────────────────────────────────────

class URLFrontier:
    """
    SQLite-backed URL frontier with domain-aware priority scheduling.

    Design notes:
      • WAL mode for concurrent reads while crawling writes.
      • Composite index on (status, priority, added_at) for fast dequeue.
      • Domain-level ``last_request_time`` drives rate-limiting in
        ``get_next_batch``.
    """

    def __init__(self, db_path: str = "frontier.db"):
        self.db_path = db_path
        self._local = threading.local()
        self._init_db()

    # -- thread-local connection -------------------------------------

    @property
    def conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path, timeout=30)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    # -- schema creation ---------------------------------------------

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS urls (
                url_hash        TEXT PRIMARY KEY,
                url             TEXT NOT NULL,
                domain          TEXT NOT NULL,
                priority        INTEGER DEFAULT 1,
                depth           INTEGER DEFAULT 0,
                status          TEXT DEFAULT 'pending',
                added_at        REAL,
                started_at      REAL,
                completed_at    REAL,
                error_message   TEXT,
                retry_count     INTEGER DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_status_priority
                ON urls(status, priority, added_at);

            CREATE INDEX IF NOT EXISTS idx_domain
                ON urls(domain);

            CREATE TABLE IF NOT EXISTS domain_state (
                domain              TEXT PRIMARY KEY,
                last_request_time   REAL DEFAULT 0,
                request_count       INTEGER DEFAULT 0
            );
            """
        )
        conn.commit()
        conn.close()

    # -- public API --------------------------------------------------

    def add_urls(self, urls: list[CrawlURL]) -> int:
        """Insert URLs, silently skipping duplicates.  Returns new count."""
        added = 0
        cursor = self.conn.cursor()
        for u in urls:
            url_hash = hashlib.sha256(u.url.encode()).hexdigest()[:16]
            cursor.execute(
                """INSERT OR IGNORE INTO urls
                   (url_hash, url, domain, priority, depth, status, added_at)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
                (url_hash, u.url, u.domain, u.priority, u.depth, u.added_at),
            )
            added += cursor.rowcount
        self.conn.commit()
        return added

    def get_next_batch(
        self,
        batch_size: int = 50,
        min_domain_delay: float = 1.0,
    ) -> list[CrawlURL]:
        """
        Dequeue a batch of URLs respecting per-domain rate limits.

        Strategy:
          1.  Select pending URLs ordered by (priority ASC, added_at ASC).
          2.  Exclude domains whose ``last_request_time`` is too recent.
          3.  Take at most **one URL per domain** per batch for politeness.
          4.  Mark selected URLs as ``in_progress``.
        """
        now = time.time()
        cutoff = now - min_domain_delay

        rows = self.conn.execute(
            """
            SELECT u.url_hash, u.url, u.domain, u.priority, u.depth
            FROM urls u
            LEFT JOIN domain_state d ON u.domain = d.domain
            WHERE u.status = 'pending'
              AND (d.last_request_time IS NULL OR d.last_request_time < ?)
            ORDER BY u.priority ASC, u.added_at ASC
            LIMIT ?
            """,
            (cutoff, batch_size * 3),
        ).fetchall()

        seen_domains: set[str] = set()
        selected: list[sqlite3.Row] = []
        for row in rows:
            if row["domain"] not in seen_domains and len(selected) < batch_size:
                seen_domains.add(row["domain"])
                selected.append(row)

        if selected:
            hashes = [r["url_hash"] for r in selected]
            ph = ",".join(["?"] * len(hashes))
            self.conn.execute(
                f"UPDATE urls SET status='in_progress', started_at=? "
                f"WHERE url_hash IN ({ph})",
                [now, *hashes],
            )
            self.conn.commit()

        return [
            CrawlURL(
                url=r["url"],
                priority=r["priority"],
                depth=r["depth"],
                domain=r["domain"],
            )
            for r in selected
        ]

    def mark_done(self, url: str) -> None:
        url_hash = hashlib.sha256(url.encode()).hexdigest()[:16]
        domain = urlparse(url).netloc
        now = time.time()
        with self.conn:
            self.conn.execute(
                "UPDATE urls SET status='done', completed_at=? WHERE url_hash=?",
                (now, url_hash),
            )
            self.conn.execute(
                """INSERT INTO domain_state (domain, last_request_time, request_count)
                   VALUES (?, ?, 1)
                   ON CONFLICT(domain) DO UPDATE SET
                       last_request_time = excluded.last_request_time,
                       request_count     = request_count + 1""",
                (domain, now),
            )
        self.conn.commit()

    def mark_failed(self, url: str, error: str, max_retries: int = 3) -> None:
        url_hash = hashlib.sha256(url.encode()).hexdigest()[:16]
        with self.conn:
            self.conn.execute(
                """UPDATE urls
                   SET status = CASE WHEN retry_count < ? THEN 'pending'
                                     ELSE 'failed' END,
                       retry_count   = retry_count + 1,
                       error_message = ?
                   WHERE url_hash = ?""",
                (max_retries, error, url_hash),
            )
        self.conn.commit()

    def reset_stale(self, timeout_seconds: float = 300) -> int:
        """Move URLs stuck in 'in_progress' back to 'pending' (crash recovery)."""
        cutoff = time.time() - timeout_seconds
        cursor = self.conn.execute(
            "UPDATE urls SET status='pending' "
            "WHERE status='in_progress' AND started_at < ?",
            (cutoff,),
        )
        self.conn.commit()
        return cursor.rowcount

    def get_stats(self) -> dict:
        row = self.conn.execute(
            """
            SELECT COUNT(*)                                          AS total,
                   SUM(CASE WHEN status='pending'     THEN 1 ELSE 0 END) AS pending,
                   SUM(CASE WHEN status='in_progress' THEN 1 ELSE 0 END) AS in_progress,
                   SUM(CASE WHEN status='done'        THEN 1 ELSE 0 END) AS done,
                   SUM(CASE WHEN status='failed'      THEN 1 ELSE 0 END) AS failed
            FROM urls
            """
        ).fetchone()
        return dict(row)
