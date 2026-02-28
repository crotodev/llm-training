"""
crawler/fetcher.py — Async HTTP fetcher with exponential-backoff retry.

Key design decisions
  • ``TCPConnector`` with per-host limits — prevents hammering any single
    domain even when total concurrency is high.
  • Content-Length check *before* downloading body — skips huge files
    without wasting bandwidth.
  • User-Agent rotation — reduces the chance of being blocked by WAFs
    that fingerprint on a single static UA string.
  • Exponential backoff with jitter — prevents thundering-herd retries
    after transient failures.
"""
import asyncio
import random
import time
from dataclasses import dataclass
from typing import Optional

import aiohttp


@dataclass
class FetchResult:
    """Result of a single HTTP fetch attempt."""
    url: str
    status_code: int
    html: Optional[str] = None
    content_type: Optional[str] = None
    fetch_time_ms: float = 0.0
    error: Optional[str] = None
    redirected_url: Optional[str] = None


class AsyncFetcher:
    """
    Async HTTP client wrapping ``aiohttp.ClientSession`` with retry logic.

    Usage::

        async with AsyncFetcher(max_concurrent=100) as fetcher:
            results = await fetcher.fetch_batch(["https://..."])
    """

    def __init__(
        self,
        max_concurrent: int = 100,
        max_per_host: int = 2,
        timeout_seconds: int = 30,
        max_retries: int = 3,
        backoff_base: float = 2.0,
        max_content_length: int = 10_000_000,
        user_agents: Optional[list[str]] = None,
    ):
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.max_content_length = max_content_length
        self.user_agents = user_agents or [
            "Mozilla/5.0 (compatible; LLMDataBot/1.0)"
        ]
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._connector = aiohttp.TCPConnector(
            limit=max_concurrent,
            limit_per_host=max_per_host,
            ttl_dns_cache=300,
            enable_cleanup_closed=True,
        )
        self._timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self._session: Optional[aiohttp.ClientSession] = None

    # -- context manager ---------------------------------------------

    async def __aenter__(self):
        self._session = aiohttp.ClientSession(
            connector=self._connector, timeout=self._timeout
        )
        return self

    async def __aexit__(self, *exc):
        if self._session:
            await self._session.close()

    # -- helpers -----------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": random.choice(self.user_agents),
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate",
        }

    # -- public API --------------------------------------------------

    async def fetch(self, url: str) -> FetchResult:
        """Fetch *url* with concurrency limiting and retry."""
        async with self._semaphore:
            return await self._fetch_with_retry(url)

    async def fetch_batch(self, urls: list[str]) -> list[FetchResult]:
        """Fetch many URLs concurrently; return results in same order."""
        return list(await asyncio.gather(*(self.fetch(u) for u in urls)))

    # -- internal ----------------------------------------------------

    async def _fetch_with_retry(self, url: str) -> FetchResult:
        last_error: Optional[str] = None

        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                delay = self.backoff_base ** attempt + random.uniform(0, 1)
                await asyncio.sleep(delay)

            try:
                t0 = time.monotonic()
                async with self._session.get(  # type: ignore[union-attr]
                    url,
                    headers=self._headers(),
                    allow_redirects=True,
                    max_redirects=5,
                ) as resp:
                    elapsed_ms = (time.monotonic() - t0) * 1000

                    content_type = resp.headers.get("Content-Type", "")
                    if "text/html" not in content_type.lower():
                        return FetchResult(
                            url=url,
                            status_code=resp.status,
                            content_type=content_type,
                            fetch_time_ms=elapsed_ms,
                            error="non-html content type",
                        )

                    cl = resp.headers.get("Content-Length")
                    if cl and int(cl) > self.max_content_length:
                        return FetchResult(
                            url=url,
                            status_code=resp.status,
                            fetch_time_ms=elapsed_ms,
                            error=f"content too large: {cl} bytes",
                        )

                    html = await resp.text(errors="replace")
                    final_url = str(resp.url)

                    return FetchResult(
                        url=url,
                        status_code=resp.status,
                        html=html if resp.status == 200 else None,
                        content_type=content_type,
                        fetch_time_ms=elapsed_ms,
                        redirected_url=final_url if final_url != url else None,
                    )

            except asyncio.TimeoutError:
                last_error = "timeout"
            except aiohttp.ClientError as exc:
                last_error = f"client_error: {type(exc).__name__}: {str(exc)[:200]}"
            except Exception as exc:
                last_error = f"unexpected: {type(exc).__name__}: {str(exc)[:200]}"

        return FetchResult(url=url, status_code=0, error=last_error)
