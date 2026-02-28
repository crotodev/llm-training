"""
Main crawler orchestrating frontier, robots checker, fetcher, and extractor.

CrawlerRunner ties together all components into a coherent crawl loop:
- SQLite frontier for URL prioritization and domain rate limiting
- Bloom filter for duplicate detection
- robots.txt compliance checking
- Async HTTP fetching with retries
- Content extraction and metadata preservation
- Link discovery and frontier replenishment
- Partitioned JSONL output by date and domain

Produces training data ready for quality filtering and deduplication.

Requires: pip install aiohttp trafilatura pybloom-live
"""

import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime
from typing import Optional
from urllib.parse import urljoin, urlparse

import aiohttp

from config import CrawlerConfig
from crawler.bloom_filter import URLBloomFilter
from crawler.extractor import extract_text
from crawler.fetcher import AsyncFetcher
from crawler.frontier import CrawlURL, URLFrontier
from crawler.robots import RobotsChecker

logger = logging.getLogger(__name__)


class CrawlerRunner:
    """
    Main web crawler orchestrating all pipeline components.

    Manages the crawl loop: fetch URLs from frontier, check robots.txt,
    download and extract content, discover new links, and persist results.
    """

    def __init__(self, config: CrawlerConfig):
        """
        Initialize crawler with config and instantiate all sub-components.

        Args:
            config: CrawlerConfig with all crawler settings.
        """
        self.config = config

        # Ensure output directory exists
        os.makedirs(config.output_dir, exist_ok=True)

        # Initialize sub-components
        self.frontier = URLFrontier(config.frontier_db_path)
        self.bloom_filter = URLBloomFilter(
            config.bloom_filter_path,
            initial_capacity=config.bloom_expected_items,
            error_rate=config.bloom_false_positive_rate,
        )
        self.robots_checker = RobotsChecker(user_agent=config.user_agents[0])

        # Statistics tracking
        self.stats = {
            "pages_crawled": 0,
            "pages_failed": 0,
            "pages_skipped_robots": 0,
            "bytes_downloaded": 0,
            "texts_extracted": 0,
            "urls_discovered": 0,
        }

    def seed(self, urls: list[str], priority: int = 0) -> int:
        """
        Add seed URLs to frontier.

        Args:
            urls: List of seed URL strings.
            priority: Priority level for seed URLs (default 0 = low).

        Returns:
            Count of genuinely new URLs added.
        """
        crawl_urls = [CrawlURL(url=url, priority=priority, depth=0) for url in urls]
        return self.frontier.add_urls(crawl_urls)

    def _extract_links(self, url: str, html: str, max_links: int = 100) -> list[str]:
        """
        Extract URLs from href attributes in HTML.

        Simple regex-based extraction; limits to max_links per page.

        Args:
            url: Base URL for resolving relative links.
            html: Raw HTML content.
            max_links: Max links to extract (default 100).

        Returns:
            List of absolute URLs found in href attributes.
        """
        links = []
        # Simple regex to find href attributes
        href_pattern = r'href=(["\'])([^"\']+)\1'
        for match in re.finditer(href_pattern, html, re.IGNORECASE):
            href = match.group(2)
            try:
                # Resolve relative URLs
                absolute_url = urljoin(url, href)
                # Only keep http(s) URLs
                parsed = urlparse(absolute_url)
                if parsed.scheme in ("http", "https"):
                    links.append(absolute_url)
                    if len(links) >= max_links:
                        break
            except Exception:
                continue
        return links

    def _write_jsonl_record(
        self, record: dict, url: str, domain: str, crawl_date: str
    ) -> None:
        """
        Write a single JSONL record to partitioned output directory.

        Partitions by date and domain for easier data processing.

        Args:
            record: Dict with all content fields.
            url: Source URL (for directory determination).
            domain: Domain name.
            crawl_date: Date string (YYYY-MM-DD).
        """
        # Create partition directory: data/raw_crawl/date=YYYY-MM-DD/domain=example.com/
        partition_dir = os.path.join(
            self.config.output_dir, f"date={crawl_date}", f"domain={domain}"
        )
        os.makedirs(partition_dir, exist_ok=True)

        # Append to data.jsonl
        output_file = os.path.join(partition_dir, "data.jsonl")
        with open(output_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    async def run(self, max_pages: int = 10000, batch_size: int = 50) -> dict:
        """
        Main crawl loop.

        Fetches URLs from frontier, checks robots.txt, downloads, extracts,
        discovers links, and persists results to JSONL.

        Args:
            max_pages: Max pages to crawl before stopping.
            batch_size: URLs to fetch per batch.

        Returns:
            Stats dict with crawl results.
        """
        # Crash recovery: reset stale in-progress URLs
        stale_reset = self.frontier.reset_stale(timeout_seconds=300)
        if stale_reset > 0:
            logger.info(f"Reset {stale_reset} stale URLs from crash recovery")

        # Create async HTTP session
        async with AsyncFetcher(
            max_concurrent=self.config.max_concurrent_requests,
            max_per_host=self.config.max_per_domain,
            timeout_seconds=self.config.request_timeout_seconds,
            max_retries=self.config.max_retries,
            backoff_base=self.config.retry_backoff_base,
            max_content_length=self.config.max_content_length_bytes,
            user_agents=self.config.user_agents,
        ) as fetcher:
            # Create aiohttp session for robots.txt checking
            async with aiohttp.ClientSession() as session:
                while self.stats["pages_crawled"] < max_pages:
                    # Get next batch from frontier
                    batch = self.frontier.get_next_batch(
                        batch_size=batch_size,
                        min_domain_delay=self.config.domain_delay_seconds,
                    )

                    if not batch:
                        # Frontier exhausted
                        logger.info("Frontier exhausted; crawl complete")
                        break

                    # Check robots.txt and filter
                    allowed_urls = []
                    for crawl_url in batch:
                        if await self.robots_checker.is_allowed(crawl_url.url, session):
                            allowed_urls.append(crawl_url)
                        else:
                            self.stats["pages_skipped_robots"] += 1
                            self.frontier.mark_done(crawl_url.url)

                    if not allowed_urls:
                        continue

                    # Fetch batch concurrently
                    fetch_results = await fetcher.fetch_batch(
                        [u.url for u in allowed_urls]
                    )

                    # Process results: extract, discover links, save
                    for crawl_url, fetch_result in zip(allowed_urls, fetch_results):
                        try:
                            # Check fetch success
                            if fetch_result.status_code != 200:
                                self.stats["pages_failed"] += 1
                                self.frontier.mark_failed(
                                    crawl_url.url,
                                    f"HTTP {fetch_result.status_code}",
                                    max_retries=self.config.max_retries,
                                )
                                continue

                            if not fetch_result.html:
                                self.stats["pages_failed"] += 1
                                self.frontier.mark_failed(
                                    crawl_url.url,
                                    fetch_result.error or "No content",
                                    max_retries=self.config.max_retries,
                                )
                                continue

                            # Extract text and metadata
                            extracted = extract_text(
                                crawl_url.url,
                                fetch_result.html,
                                min_text_length=self.config.min_text_length,
                            )

                            # Mark successful crawl
                            self.frontier.mark_done(crawl_url.url)
                            self.stats["pages_crawled"] += 1
                            self.stats["bytes_downloaded"] += len(
                                fetch_result.html.encode()
                            )

                            # Write JSONL record if extraction successful
                            if extracted.extraction_success:
                                crawl_date = datetime.utcnow().strftime("%Y-%m-%d")
                                record = {
                                    "url": crawl_url.url,
                                    "domain": crawl_url.domain,
                                    "crawl_date": crawl_date,
                                    "crawl_timestamp": datetime.utcnow().isoformat(),
                                    "text": extracted.text,
                                    "title": extracted.title,
                                    "author": extracted.author,
                                    "date": extracted.date,
                                    "language": extracted.language,
                                    "word_count": extracted.word_count,
                                    "fetch_status": fetch_result.status_code,
                                    "fetch_time_ms": fetch_result.fetch_time_ms,
                                    "content_type": fetch_result.content_type,
                                }
                                self._write_jsonl_record(
                                    record,
                                    crawl_url.url,
                                    crawl_url.domain,
                                    crawl_date,
                                )
                                self.stats["texts_extracted"] += 1

                            # Discover and enqueue links
                            discovered_links = self._extract_links(
                                crawl_url.url, fetch_result.html, max_links=100
                            )
                            new_links = self.bloom_filter.add_batch(discovered_links)
                            if new_links:
                                new_crawl_urls = [
                                    CrawlURL(
                                        url=link,
                                        priority=crawl_url.priority + 1,
                                        depth=crawl_url.depth + 1,
                                    )
                                    for link in new_links
                                ]
                                self.frontier.add_urls(new_crawl_urls)
                                self.stats["urls_discovered"] += len(new_links)

                        except Exception as e:
                            logger.error(
                                f"Error processing {crawl_url.url}: {e}",
                                exc_info=True,
                            )
                            self.stats["pages_failed"] += 1
                            self.frontier.mark_failed(
                                crawl_url.url,
                                f"Processing error: {str(e)}",
                                max_retries=self.config.max_retries,
                            )

                    # Save bloom filter every 500 pages
                    if self.stats["pages_crawled"] % 500 == 0:
                        self.bloom_filter.save()
                        logger.info(
                            f"Saved bloom filter at {self.stats['pages_crawled']} pages"
                        )

                    # Log progress every 500 pages
                    if self.stats["pages_crawled"] % 500 == 0:
                        logger.info(
                            f"Progress: {self.stats['pages_crawled']} crawled, "
                            f"{self.stats['urls_discovered']} discovered, "
                            f"{self.stats['texts_extracted']} extracted"
                        )

        # Final save and stats
        self.bloom_filter.save()
        frontier_stats = self.frontier.get_stats()
        self.stats["frontier"] = frontier_stats

        logger.info(f"Crawl complete. Stats: {self.stats}")
        return self.stats


async def run_crawler(
    config: CrawlerConfig, seed_urls: list[str], max_pages: int = 10000
) -> dict:
    """
    Convenience function to run crawler from seed URLs.

    Args:
        config: CrawlerConfig instance.
        seed_urls: Initial URLs to crawl.
        max_pages: Max pages to crawl.

    Returns:
        Stats dict from crawl run.
    """
    runner = CrawlerRunner(config)
    new_seeds = runner.seed(seed_urls, priority=0)
    logger.info(f"Seeded frontier with {new_seeds} new URLs from {len(seed_urls)}")
    return await runner.run(max_pages=max_pages)
