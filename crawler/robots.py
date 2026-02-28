"""
Async robots.txt compliance checker with in-memory caching.

RobotsChecker provides O(1) per-domain lookup of crawl delays and user-agent
allowed paths, with automatic cache expiration and graceful degradation
(allow crawling on robots.txt fetch failure).

Requires: pip install aiohttp
"""

import asyncio
import time
from typing import Optional
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import aiohttp


class RobotsChecker:
    """
    Async robots.txt compliance checker with TTL caching.

    Fetches and parses robots.txt files per domain, caching results to avoid
    repeated network requests. If robots.txt fetch fails or times out, allows
    crawling (matches Google/Bing behavior).

    Thread-safe via asyncio event loop (single-threaded async model).
    """

    def __init__(self, user_agent: str, cache_ttl: float = 86400):
        """
        Initialize robots.txt checker.

        Args:
            user_agent: User-Agent header to identify crawler to robots.txt.
            cache_ttl: Cache time-to-live in seconds (default 24 hours).
        """
        self.user_agent = user_agent
        self.cache_ttl = cache_ttl
        self._cache = {}  # domain -> (RobotFileParser, timestamp)

    async def _fetch_robots_txt(
        self, domain: str, session: aiohttp.ClientSession
    ) -> Optional[str]:
        """
        Fetch robots.txt content for a domain.

        Args:
            domain: Base domain (e.g., 'example.com').
            session: aiohttp ClientSession for HTTP requests.

        Returns:
            robots.txt content as string, or None if fetch failed/timed out.
        """
        url = f"https://{domain}/robots.txt"
        try:
            async with session.get(
                url, timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                if resp.status == 200:
                    return await resp.text()
                else:
                    # Non-200 response: allow crawling
                    return None
        except asyncio.TimeoutError:
            # Timeout: allow crawling (don't block crawler)
            return None
        except aiohttp.ClientError:
            # Network error: allow crawling
            return None

    async def is_allowed(self, url: str, session: aiohttp.ClientSession) -> bool:
        """
        Check if URL is allowed by robots.txt.

        Args:
            url: Full HTTP(S) URL to check.
            session: aiohttp ClientSession for potential robots.txt fetch.

        Returns:
            True if URL is allowed (or robots.txt unreachable).
            False if robots.txt explicitly disallows it.
        """
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.split(":")[0]  # Remove port if present
        except Exception:
            return True  # Malformed URL: allow

        now = time.time()

        # Check cache validity
        if domain in self._cache:
            parser, timestamp = self._cache[domain]
            if now - timestamp < self.cache_ttl:
                # Cache hit, not expired
                return parser.can_fetch(self.user_agent, url)

        # Cache miss or expired: fetch robots.txt
        robots_content = await self._fetch_robots_txt(domain, session)

        if robots_content is None:
            # Fetch failed or non-200: allow crawling
            # Create a permissive parser and cache it
            parser = RobotFileParser()
            parser.set_url(f"https://{domain}/robots.txt")
            # Manually set empty rules (allows all)
            parser.rules = {}
            self._cache[domain] = (parser, now)
            return True

        # Parse robots.txt
        parser = RobotFileParser()
        parser.set_url(f"https://{domain}/robots.txt")
        try:
            parser.parse(robots_content.split("\n"))
        except Exception:
            # Parse error: allow crawling
            parser.rules = {}

        self._cache[domain] = (parser, now)
        return parser.can_fetch(self.user_agent, url)

    def get_crawl_delay(self, domain: str) -> Optional[float]:
        """
        Get crawl delay for a domain from cached robots.txt.

        Returns None if domain not cached or no crawl delay specified.

        Args:
            domain: Base domain (e.g., 'example.com').

        Returns:
            Crawl delay in seconds, or None if not specified.
        """
        if domain not in self._cache:
            return None

        parser, timestamp = self._cache[domain]
        now = time.time()

        # Cache expired: invalidate
        if now - timestamp >= self.cache_ttl:
            del self._cache[domain]
            return None

        try:
            return parser.crawl_delay(self.user_agent)
        except Exception:
            return None
