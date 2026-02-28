"""
URL-level deduplication filter using Bloom filters.

URLBloomFilter wraps pybloom_live.ScalableBloomFilter for memory-efficient
duplicate URL detection before frontier insertion. A Bloom filter provides
O(1) probabilistic membership testing with bounded false positive rate.

Before adding a URL to SQLite frontier, check the Bloom filter to avoid
millions of useless database inserts for URLs already seen.

Requires: pip install pybloom-live
"""

import os
import pickle
from pybloom_live import ScalableBloomFilter


class URLBloomFilter:
    """
    Bloom filter for URL deduplication.

    Prevents duplicate URL insertions into the frontier by checking membership
    in O(1) time with configurable false positive rate. Supports persistence
    via pickle.

    Memory footprint for 10M URLs at 0.1% FP rate: ~5 MB (before scaling).
    Scales automatically as new URLs arrive beyond initial capacity.
    """

    def __init__(
        self,
        save_path: str,
        initial_capacity: int = 10_000_000,
        error_rate: float = 0.001,
    ):
        """
        Initialize Bloom filter, loading from disk if it exists.

        Args:
            save_path: Path to pickle file for persistence.
            initial_capacity: Expected number of unique URLs (default 10M).
            error_rate: Target false positive rate (default 0.1%).
                       Higher rate = compact filter; lower = larger filter.
        """
        self.save_path = save_path
        self.initial_capacity = initial_capacity
        self.error_rate = error_rate

        if os.path.exists(save_path):
            self.load()
        else:
            # Create new ScalableBloomFilter with LARGE_SET_GROWTH strategy.
            # This auto-scales: when insertions exceed capacity, a new filter
            # is chained and the union of both is checked on membership tests.
            self.bloom = ScalableBloomFilter(
                initial_capacity=initial_capacity,
                error_rate=error_rate,
                mode=ScalableBloomFilter.LARGE_SET_GROWTH,
            )

    def contains(self, url: str) -> bool:
        """
        Check if URL is in the filter.

        Args:
            url: URL string to check.

        Returns:
            True if URL is (probably) in filter, False if definitely not.
        """
        return url in self.bloom

    def add(self, url: str) -> bool:
        """
        Add URL to filter and return whether it was genuinely new.

        Args:
            url: URL string to add.

        Returns:
            True if URL was not in filter before (genuinely new).
            False if URL was already in filter.
        """
        was_new = url not in self.bloom
        self.bloom.add(url)
        return was_new

    def add_batch(self, urls: list[str]) -> list[str]:
        """
        Add multiple URLs and return only the genuinely new ones.

        Args:
            urls: List of URL strings to add.

        Returns:
            Subset of urls that were not previously in the filter.
        """
        new_urls = []
        for url in urls:
            if self.add(url):
                new_urls.append(url)
        return new_urls

    def save(self) -> None:
        """
        Persist Bloom filter to disk via pickle.

        Allows recovery of seen URLs across pipeline restarts.
        """
        with open(self.save_path, "wb") as f:
            pickle.dump(self.bloom, f)

    def load(self) -> None:
        """Load Bloom filter from disk via pickle."""
        with open(self.save_path, "rb") as f:
            self.bloom = pickle.load(f)

    @property
    def count(self) -> int:
        """
        Get approximate count of elements in filter.

        Note: This is an estimate; exact count unavailable from Bloom filter.
        For ScalableBloomFilter, this sums counts across all chained filters.

        Returns:
            Approximate number of added items.
        """
        return len(self.bloom)
