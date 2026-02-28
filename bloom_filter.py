"""
crawler/bloom_filter.py — Probabilistic URL deduplication using Bloom filters.

Why Bloom filters instead of a plain set:
  • 100 M URLs at 0.1 % FP rate ≈ 150 MB memory (vs ≈ 6 GB for a Python set)
  • O(1) lookup and insert with **zero** false negatives
  • Trade-off: 0.1 % of truly-new URLs are silently skipped — acceptable
    for web crawling where the same URL is discovered thousands of times.
"""
import os
import pickle
from pybloom_live import ScalableBloomFilter


class URLBloomFilter:
    """
    Scalable Bloom filter for URL-level deduplication.

    ``ScalableBloomFilter`` grows automatically when capacity is reached,
    keeping the target false-positive rate.
    """

    def __init__(
        self,
        save_path: str = "url_bloom.pkl",
        initial_capacity: int = 10_000_000,
        error_rate: float = 0.001,
    ):
        self.save_path = save_path
        if os.path.exists(save_path):
            self.load()
        else:
            self.bloom = ScalableBloomFilter(
                initial_capacity=initial_capacity,
                error_rate=error_rate,
                mode=ScalableBloomFilter.LARGE_SET_GROWTH,
            )

    # -- lookup / insert ---------------------------------------------

    def contains(self, url: str) -> bool:
        """May return a false positive; never a false negative."""
        return url in self.bloom

    def add(self, url: str) -> bool:
        """Add *url*.  Returns ``True`` if it was genuinely new."""
        if url in self.bloom:
            return False
        self.bloom.add(url)
        return True

    def add_batch(self, urls: list[str]) -> list[str]:
        """Add multiple URLs; return the subset that were new."""
        return [u for u in urls if self.add(u)]

    # -- persistence -------------------------------------------------

    def save(self) -> None:
        with open(self.save_path, "wb") as f:
            pickle.dump(self.bloom, f)

    def load(self) -> None:
        with open(self.save_path, "rb") as f:
            self.bloom = pickle.load(f)

    @property
    def count(self) -> int:
        return len(self.bloom)
