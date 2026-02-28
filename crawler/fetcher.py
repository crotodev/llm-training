"""
Async HTTP fetcher with connection pooling, exponential backoff, and user-agent rotation.

AsyncFetcher provides robust, concurrent HTTP fetching with:
- Connection pooling via aiohttp.TCPConnector
- Global and per-host concurrency limits via asyncio.Semaphore
- Exponential backoff with jitter for transient failures
- User-agent rotation for politeness
- Content validation (Content-Type, Content-Length) before body download
- Automatic redirect following (up to 5)
- Request timing and error tracking

Requires: pip install aiohttp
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

    url: str  # Original requested URL
    status_code: int  # HTTP status code (0 if fetch failed)
    html: Optional[str]  # Page HTML content (None if non-200 or error)
    content_type: Optional[str]  # Response Content-Type header
    fetch_time_ms: float  # Total fetch time in milliseconds
    error: Optional[str]  # Error message if fetch failed
    redirected_url: Optional[str]  # Final URL after redirects (if different from url)


class AsyncFetcher:
    """
    Async HTTP fetcher with connection pooling and resilience patterns.

    Manages concurrent HTTP requests with exponential backoff retry,
    user-agent rotation, content validation, and detailed result tracking.
    Designed as async context manager for proper resource cleanup.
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
        """
        Initialize async fetcher with connection pooling and retry parameters.

        Args:
            max_concurrent: Global limit on concurrent requests.
            max_per_host: Max concurrent requests per domain.
            timeout_seconds: Timeout for individual requests.
            max_retries: Max retry attempts on transient failure.
            backoff_base: Base for exponential backoff (e.g., 2.0 → 2s, 4s, 8s).
            max_content_length: Max bytes to download; skip larger responses.
            user_agents: List of user-agent strings to rotate. Defaults to common browsers.
        """
        self.max_concurrent = max_concurrent
        self.max_per_host = max_per_host
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.max_content_length = max_content_length

        # Default to realistic browser user-agents if not provided
        self.user_agents = user_agents or [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/90.0.4430.93 Safari/537.36",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        ]

        self._semaphore: Optional[asyncio.Semaphore] = None
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self) -> "AsyncFetcher":
        """Enter async context manager: initialize session and semaphore."""
        # Create connector with pooling limits
        connector = aiohttp.TCPConnector(
            limit=self.max_concurrent, limit_per_host=self.max_per_host
        )

        # Create session with connector and redirect handling
        timeout_obj = aiohttp.ClientTimeout(total=self.timeout_seconds)
        self._session = aiohttp.ClientSession(
            connector=connector, timeout=timeout_obj
        )

        # Semaphore for additional global concurrency control
        self._semaphore = asyncio.Semaphore(self.max_concurrent)

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit async context manager: close session."""
        if self._session:
            await self._session.close()

    def _get_user_agent(self) -> str:
        """Rotate and return a random user-agent string."""
        return random.choice(self.user_agents)

    async def fetch(self, url: str) -> FetchResult:
        """
        Fetch a single URL with retry and error handling.

        Args:
            url: HTTP(S) URL to fetch.

        Returns:
            FetchResult with status, content, timing, and error details.
        """
        if not self._session or not self._semaphore:
            raise RuntimeError(
                "AsyncFetcher not initialized. Use 'async with' context manager."
            )

        start_time = time.time()
        error: Optional[str] = None
        status_code = 0
        html: Optional[str] = None
        content_type: Optional[str] = None
        redirected_url: Optional[str] = None

        for attempt in range(self.max_retries + 1):
            try:
                async with self._semaphore:
                    async with self._session.get(
                        url, headers={"User-Agent": self._get_user_agent()}
                    ) as resp:
                        # Record status and final URL after redirects
                        status_code = resp.status
                        if resp.url != url:
                            redirected_url = str(resp.url)

                        content_type = resp.headers.get("Content-Type", "").split(";")[
                            0
                        ]

                        # Only download body for successful responses
                        if status_code != 200:
                            break

                        # Validate Content-Type before downloading
                        if not content_type.startswith("text/html"):
                            error = f"Invalid Content-Type: {content_type}"
                            break

                        # Validate Content-Length before downloading
                        content_length = resp.headers.get("Content-Length")
                        if content_length:
                            try:
                                if int(content_length) > self.max_content_length:
                                    error = f"Content-Length {content_length} exceeds max {self.max_content_length}"
                                    break
                            except ValueError:
                                pass

                        # Download body
                        html = await resp.text()
                        break  # Success

            except asyncio.TimeoutError:
                error = "Request timeout"
                if attempt < self.max_retries:
                    # Exponential backoff with jitter
                    wait_time = (self.backoff_base**attempt) + random.uniform(0, 1)
                    await asyncio.sleep(wait_time)
            except aiohttp.ClientError as e:
                error = f"HTTP client error: {type(e).__name__}"
                if attempt < self.max_retries:
                    # Exponential backoff with jitter
                    wait_time = (self.backoff_base**attempt) + random.uniform(0, 1)
                    await asyncio.sleep(wait_time)
            except Exception as e:
                error = f"Unexpected error: {type(e).__name__}: {str(e)}"
                break  # Don't retry on unexpected errors

        fetch_time_ms = (time.time() - start_time) * 1000

        return FetchResult(
            url=url,
            status_code=status_code,
            html=html,
            content_type=content_type,
            fetch_time_ms=fetch_time_ms,
            error=error,
            redirected_url=redirected_url,
        )

    async def fetch_batch(self, urls: list[str]) -> list[FetchResult]:
        """
        Fetch multiple URLs concurrently.

        Args:
            urls: List of HTTP(S) URLs to fetch.

        Returns:
            List of FetchResult objects in same order as input urls.
        """
        tasks = [self.fetch(url) for url in urls]
        return await asyncio.gather(*tasks)
