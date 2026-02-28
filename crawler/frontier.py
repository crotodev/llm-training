"""
SQLite-backed URL frontier with priority queue semantics and domain-level rate limiting.

URLFrontier manages a distributed crawl frontier, storing URLs in SQLite with:
- Duplicate detection via SHA256-based hash
- Priority and depth tracking
- Domain-level rate limiting and state management
- Crash recovery via stale task reset
- Thread-safe concurrent access via thread-local connections and WAL mode

This module requires no external dependencies beyond Python's stdlib.
"""

import hashlib
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse


@dataclass
class CrawlURL:
    """
    A URL to be crawled with metadata.

    Attributes:
        url: Full HTTP(S) URL to crawl.
        priority: Priority level (higher = process sooner). Default 1.
        depth: Graph distance from seed URL. Default 0.
        domain: Base domain (e.g., 'example.com'). Auto-derived if empty.
        added_at: Unix timestamp when added. Auto-set if 0.
    """

    url: str
    priority: int = 1
    depth: int = 0
    domain: str = ""
    added_at: float = field(default_factory=time.time)


class URLFrontier:
    """
    SQLite-backed URL frontier with priority queue and domain rate limiting.

    Manages crawl state, deduplication, and politeness constraints at domain
    granularity. Thread-safe via thread-local SQLite connections and WAL mode.
    """

    def __init__(self, db_path: str):
        """
        Initialize the URL frontier with SQLite backend.

        Args:
            db_path: Path to SQLite database file. Created if missing.
        """
        self.db_path = db_path
        self._local = threading.local()  # Thread-local storage for connections
        self._create_tables()

    def _get_connection(self) -> sqlite3.Connection:
        """
        Get or create a thread-local SQLite connection.

        Uses WAL mode for concurrent reader access without blocking.

        Returns:
            sqlite3.Connection bound to the current thread.
        """
        if not hasattr(self._local, "connection") or self._local.connection is None:
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=10000")
            self._local.connection = conn
        return self._local.connection

    def _create_tables(self):
        """Create database schema if not present."""
        conn = self._get_connection()
        cursor = conn.cursor()

        # URLs table: tracks crawl state for each discovered URL
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS urls (
                url_hash TEXT PRIMARY KEY,
                url TEXT NOT NULL UNIQUE,
                domain TEXT NOT NULL,
                priority INTEGER DEFAULT 1,
                depth INTEGER DEFAULT 0,
                status TEXT DEFAULT 'pending',
                added_at REAL NOT NULL,
                started_at REAL,
                completed_at REAL,
                error_message TEXT,
                retry_count INTEGER DEFAULT 0
            )
            """
        )

        # Domain state table: tracks rate-limiting and request volume per domain
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS domain_state (
                domain TEXT PRIMARY KEY,
                last_request_time REAL,
                request_count INTEGER DEFAULT 0
            )
            """
        )

        # Index for efficient priority queue retrieval
        cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_queue
            ON urls(status, priority DESC, added_at ASC)
            """
        )

        conn.commit()

    def _url_hash(self, url: str) -> str:
        """
        Compute compact SHA256 hash of URL for PK.

        Uses first 16 chars of hex digest for compact storage.

        Args:
            url: Full URL string.

        Returns:
            16-character hex string.
        """
        return hashlib.sha256(url.encode()).hexdigest()[:16]

    def _extract_domain(self, url: str) -> str:
        """
        Extract base domain from URL.

        Args:
            url: Full HTTP(S) URL.

        Returns:
            Base domain (e.g., 'example.com').
        """
        try:
            parsed = urlparse(url)
            netloc = parsed.netloc
            # Remove port if present
            return netloc.split(":")[0]
        except Exception:
            return ""

    def add_urls(self, urls: list[CrawlURL]) -> int:
        """
        Add URLs to frontier, skipping duplicates.

        Uses INSERT OR IGNORE to silently skip URLs already in frontier.
        Auto-derives domain from URL if not provided.
        Auto-sets added_at timestamp if not provided.

        Args:
            urls: List of CrawlURL objects to add.

        Returns:
            Count of genuinely new URLs inserted (ignores skipped duplicates).
        """
        if not urls:
            return 0

        conn = self._get_connection()
        cursor = conn.cursor()
        inserted = 0

        for crawl_url in urls:
            # Auto-derive domain if missing
            domain = crawl_url.domain or self._extract_domain(crawl_url.url)
            if not domain:
                continue

            # Auto-set timestamp if missing
            added_at = crawl_url.added_at if crawl_url.added_at > 0 else time.time()

            url_hash = self._url_hash(crawl_url.url)

            # INSERT OR IGNORE skips duplicates silently
            cursor.execute(
                """
                INSERT OR IGNORE INTO urls
                (url_hash, url, domain, priority, depth, status, added_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    url_hash,
                    crawl_url.url,
                    domain,
                    crawl_url.priority,
                    crawl_url.depth,
                    added_at,
                ),
            )

            if cursor.rowcount > 0:
                inserted += 1

        conn.commit()
        return inserted

    def get_next_batch(
        self, batch_size: int = 50, min_domain_delay: float = 1.0
    ) -> list[CrawlURL]:
        """
        Fetch next batch of URLs respecting domain rate limits and priority.

        Implements fair queuing: at most ONE URL per domain per batch.

        Excludes domains that had a request within min_domain_delay seconds.
        Marks selected URLs as 'in_progress' and records start time.

        Args:
            batch_size: Max URLs to return per call.
            min_domain_delay: Minimum seconds between requests to same domain.

        Returns:
            List of CrawlURL objects ready to crawl.
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        now = time.time()
        batch = []
        seen_domains = set()

        # Fetch pending URLs, ordered by priority and added_at
        cursor.execute(
            """
            SELECT url_hash, url, domain, priority, depth, added_at
            FROM urls
            WHERE status = 'pending'
            ORDER BY priority DESC, added_at ASC
            LIMIT ?
            """,
            (batch_size * 3,),  # Fetch extras to account for rate-limited domains
        )

        candidates = cursor.fetchall()

        for url_hash, url, domain, priority, depth, added_at in candidates:
            if len(batch) >= batch_size:
                break

            # Skip if we already took a URL from this domain
            if domain in seen_domains:
                continue

            # Check domain rate limit
            cursor.execute(
                "SELECT last_request_time FROM domain_state WHERE domain = ?",
                (domain,),
            )
            domain_row = cursor.fetchone()
            if domain_row:
                last_request_time = domain_row[0]
                if last_request_time and (now - last_request_time) < min_domain_delay:
                    # Rate limit active; skip this domain
                    continue

            # All checks passed; add to batch and mark as in_progress
            batch.append(
                CrawlURL(
                    url=url,
                    priority=priority,
                    depth=depth,
                    domain=domain,
                    added_at=added_at,
                )
            )
            seen_domains.add(domain)

            # Mark URL as in_progress
            cursor.execute(
                "UPDATE urls SET status = 'in_progress', started_at = ? WHERE url_hash = ?",
                (now, url_hash),
            )

            # Update domain state
            cursor.execute(
                """
                INSERT INTO domain_state (domain, last_request_time, request_count)
                VALUES (?, ?, 1)
                ON CONFLICT(domain) DO UPDATE SET
                    last_request_time = excluded.last_request_time,
                    request_count = request_count + 1
                """,
                (domain, now),
            )

        conn.commit()
        return batch

    def mark_done(self, url: str) -> None:
        """
        Mark URL as successfully crawled.

        Args:
            url: Full URL string.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        url_hash = self._url_hash(url)
        now = time.time()

        cursor.execute(
            "UPDATE urls SET status = 'done', completed_at = ? WHERE url_hash = ?",
            (now, url_hash),
        )
        conn.commit()

    def mark_failed(self, url: str, error: str, max_retries: int = 3) -> None:
        """
        Mark URL as failed, with retry logic.

        If retry_count < max_retries, resets status to 'pending' for retry.
        Otherwise, sets status to 'failed' permanently.

        Args:
            url: Full URL string.
            error: Error message to store.
            max_retries: Maximum retry attempts before permanent failure.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        url_hash = self._url_hash(url)
        now = time.time()

        # Increment retry count and fetch new value
        cursor.execute(
            "UPDATE urls SET retry_count = retry_count + 1 WHERE url_hash = ?",
            (url_hash,),
        )

        cursor.execute(
            "SELECT retry_count FROM urls WHERE url_hash = ?",
            (url_hash,),
        )
        row = cursor.fetchone()
        retry_count = row[0] if row else 0

        # Decide final status
        if retry_count < max_retries:
            new_status = "pending"
        else:
            new_status = "failed"

        cursor.execute(
            "UPDATE urls SET status = ?, error_message = ?, completed_at = ? WHERE url_hash = ?",
            (new_status, error, now, url_hash),
        )
        conn.commit()

    def reset_stale(self, timeout_seconds: int = 300) -> int:
        """
        Reset stale in-progress URLs back to pending (crash recovery).

        Recovers from crawler crashes by moving URLs stuck in 'in_progress'
        state for too long back to 'pending' for retry.

        Args:
            timeout_seconds: Time in seconds; URLs started before (now - timeout)
                           are considered stale.

        Returns:
            Count of URLs reset from in_progress to pending.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        now = time.time()
        cutoff_time = now - timeout_seconds

        cursor.execute(
            "SELECT COUNT(*) FROM urls WHERE status = 'in_progress' AND started_at < ?",
            (cutoff_time,),
        )
        count = cursor.fetchone()[0]

        cursor.execute(
            "UPDATE urls SET status = 'pending', started_at = NULL WHERE status = 'in_progress' AND started_at < ?",
            (cutoff_time,),
        )
        conn.commit()

        return count

    def get_stats(self) -> dict:
        """
        Retrieve statistics about frontier state.

        Returns:
            Dict with keys:
                - total: Total URLs in frontier
                - pending: URLs awaiting crawl
                - in_progress: URLs currently being crawled
                - done: Successfully crawled
                - failed: Failed after max retries
                - unique_domains: Count of distinct domains
                - avg_priority: Mean priority of pending URLs
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM urls")
        total = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM urls WHERE status = 'pending'")
        pending = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM urls WHERE status = 'in_progress'")
        in_progress = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM urls WHERE status = 'done'")
        done = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM urls WHERE status = 'failed'")
        failed = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(DISTINCT domain) FROM urls")
        unique_domains = cursor.fetchone()[0]

        cursor.execute("SELECT AVG(priority) FROM urls WHERE status = 'pending'")
        avg_priority_row = cursor.fetchone()
        avg_priority = avg_priority_row[0] if avg_priority_row[0] is not None else 0.0

        return {
            "total": total,
            "pending": pending,
            "in_progress": in_progress,
            "done": done,
            "failed": failed,
            "unique_domains": unique_domains,
            "avg_priority": avg_priority,
        }
