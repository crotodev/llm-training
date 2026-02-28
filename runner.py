"""
crawler/runner.py — Main crawler orchestrator.

Data flow per batch:
  1. Pull URLs from the frontier (domain-rate-limit–aware).
  2. Check robots.txt for each URL.
  3. Fetch HTML concurrently via ``AsyncFetcher``.
  4. Extract main text with trafilatura.
  5. Discover new links; filter through the Bloom filter; add to frontier.
  6. Write successful extractions as JSONL partitioned by date and domain.
  7. Update frontier status (done / failed).
"""
import asyncio
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

from config import CrawlerConfig
from crawler.bloom_filter import URLBloomFilter
from crawler.extractor import extract_text
from crawler.fetcher import AsyncFetcher
from crawler.frontier import CrawlURL, URLFrontier
from crawler.robots import RobotsChecker

logger = logging.getLogger(__name__)


class CrawlerRunner:
    """Top-level crawler that coordinates all sub-components."""

    def __init__(self, config: CrawlerConfig):
        self.config = config
        self.frontier = URLFrontier(config.frontier_db_path)
        self.bloom = URLBloomFilter(
            save_path=config.bloom_filter_path,
            initial_capacity=config.bloom_expected_items,
            error_rate=config.bloom_false_positive_rate,
        )
        self.robots = RobotsChecker(user_agent=config.user_agents[0])
        self.stats: dict[str, int] = {
            "pages_crawled": 0,
            "pages_failed": 0,
            "pages_skipped_robots": 0,
            "bytes_downloaded": 0,
            "texts_extracted": 0,
            "urls_discovered": 0,
        }

    # ── public API ──────────────────────────────────────────────────

    def seed(self, urls: list[str], priority: int = 0) -> None:
        crawl_urls = [CrawlURL(url=u, priority=priority) for u in urls]
        added = self.frontier.add_urls(crawl_urls)
        logger.info("Seeded %d new URLs (of %d provided)", added, len(urls))

    async def run(self, max_pages: int = 10_000, batch_size: int = 50) -> dict:
        """
        Main crawl loop.  Runs until *max_pages* is reached or the
        frontier is exhausted.
        """
        logger.info("Starting crawl — max_pages=%d  batch_size=%d", max_pages, batch_size)
        self.frontier.reset_stale()

        async with AsyncFetcher(
            max_concurrent=self.config.max_concurrent_requests,
            max_per_host=self.config.max_per_domain,
            timeout_seconds=self.config.request_timeout_seconds,
            max_retries=self.config.max_retries,
            max_content_length=self.config.max_content_length_bytes,
            user_agents=self.config.user_agents,
        ) as fetcher:
            while self.stats["pages_crawled"] < max_pages:
                batch = self.frontier.get_next_batch(
                    batch_size=batch_size,
                    min_domain_delay=self.config.domain_delay_seconds,
                )
                if not batch:
                    logger.info("Frontier empty — crawl complete.")
                    break

                await self._process_batch(batch, fetcher)

                if self.stats["pages_crawled"] % 500 == 0:
                    self.bloom.save()
                    logger.info("Progress: %s", self.stats)

        self.bloom.save()
        logger.info("Crawl finished.  Final stats: %s", self.stats)
        return self.stats

    # ── internals ───────────────────────────────────────────────────

    async def _process_batch(
        self,
        batch: list[CrawlURL],
        fetcher: AsyncFetcher,
    ) -> None:
        session = fetcher._session
        assert session is not None

        # 1. robots.txt filter
        allowed: list[CrawlURL] = []
        for cu in batch:
            if await self.robots.is_allowed(cu.url, session):
                allowed.append(cu)
            else:
                self.stats["pages_skipped_robots"] += 1
                self.frontier.mark_done(cu.url)
        if not allowed:
            return

        # 2. fetch concurrently
        results = await fetcher.fetch_batch([cu.url for cu in allowed])

        # 3. process results
        for cu, result in zip(allowed, results):
            if result.status_code == 200 and result.html:
                extracted = extract_text(
                    url=result.url,
                    html=result.html,
                    min_text_length=self.config.min_text_length,
                )
                if extracted.extraction_success:
                    self._write_record(cu, result, extracted)
                    self.stats["texts_extracted"] += 1
                    self._discover_links(result.html, result.url, cu)

                self.frontier.mark_done(cu.url)
                self.stats["pages_crawled"] += 1
                self.stats["bytes_downloaded"] += len(result.html)

            elif result.error:
                self.frontier.mark_failed(cu.url, result.error)
                self.stats["pages_failed"] += 1
            else:
                self.frontier.mark_done(cu.url)
                self.stats["pages_crawled"] += 1

    # ── JSONL output ────────────────────────────────────────────────

    def _write_record(self, cu, result, extracted) -> None:
        domain_safe = cu.domain.replace(":", "_").replace("/", "_")
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        out_dir = Path(self.config.output_dir) / f"date={date_str}" / f"domain={domain_safe}"
        out_dir.mkdir(parents=True, exist_ok=True)

        record = {
            "url": cu.url,
            "domain": cu.domain,
            "crawl_date": date_str,
            "crawl_timestamp": datetime.now(timezone.utc).isoformat(),
            "text": extracted.text,
            "title": extracted.title,
            "author": extracted.author,
            "date": extracted.date,
            "language": extracted.language,
            "word_count": extracted.word_count,
            "fetch_status": result.status_code,
            "fetch_time_ms": result.fetch_time_ms,
            "content_type": result.content_type,
        }
        with open(out_dir / "data.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ── link discovery ──────────────────────────────────────────────

    def _discover_links(self, html: str, base_url: str, parent: CrawlURL) -> None:
        links: list[str] = []
        for m in re.finditer(r'href=["\']([^"\']+)["\']', html):
            href = m.group(1)
            if href.startswith(("http://", "https://")):
                links.append(href)
            elif href.startswith("/"):
                links.append(urljoin(base_url, href))

        new_urls = self.bloom.add_batch(links)
        if new_urls:
            self.frontier.add_urls(
                [
                    CrawlURL(url=u, priority=parent.priority + 1, depth=parent.depth + 1)
                    for u in new_urls[:100]          # Limit links per page
                ]
            )
            self.stats["urls_discovered"] += len(new_urls)


# ── convenience entry point ─────────────────────────────────────────

async def run_crawler(
    config: CrawlerConfig,
    seed_urls: list[str],
    max_pages: int = 10_000,
) -> dict:
    runner = CrawlerRunner(config)
    runner.seed(seed_urls)
    return await runner.run(max_pages=max_pages)
