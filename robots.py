"""
crawler/robots.py — Async robots.txt fetching and compliance checking.

Every crawl request MUST check robots.txt first.  We cache the parsed
result per domain for ``cache_ttl`` seconds (default 24 h) so the
overhead is negligible after the first request per domain.

Standard fallback: if robots.txt cannot be fetched (404, timeout, etc.)
we *allow* crawling — this matches how major search engines behave.
"""
import time
from typing import Optional
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import aiohttp


class RobotsChecker:
    """Async robots.txt compliance checker with in-memory caching."""

    def __init__(self, user_agent: str, cache_ttl: float = 86_400):
        self.user_agent = user_agent
        self.cache_ttl = cache_ttl
        self._cache: dict[str, tuple[RobotFileParser, float]] = {}

    async def is_allowed(self, url: str, session: aiohttp.ClientSession) -> bool:
        """Return ``True`` if *url* may be crawled according to robots.txt."""
        parsed = urlparse(url)
        domain = parsed.netloc
        robots_url = f"{parsed.scheme}://{domain}/robots.txt"

        # ── check cache ──────────────────────────────────────────────
        if domain in self._cache:
            parser, fetched_at = self._cache[domain]
            if time.time() - fetched_at < self.cache_ttl:
                return parser.can_fetch(self.user_agent, url)

        # ── fetch robots.txt ─────────────────────────────────────────
        parser = RobotFileParser()
        try:
            async with session.get(
                robots_url, timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                if resp.status == 200:
                    text = await resp.text()
                    parser.parse(text.splitlines())
                else:
                    parser.allow_all = True          # No robots.txt → allow
        except Exception:
            parser.allow_all = True                  # Network error → allow

        self._cache[domain] = (parser, time.time())
        return parser.can_fetch(self.user_agent, url)

    def get_crawl_delay(self, domain: str) -> Optional[float]:
        """Return the Crawl-delay directive for *domain*, if cached."""
        if domain in self._cache:
            parser, _ = self._cache[domain]
            return parser.crawl_delay(self.user_agent)
        return None
