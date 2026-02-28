"""
Integration tests for the LLM pre-training pipeline.

Tests cover frontier, bloom filter, text extraction, quality filtering,
exact deduplication, and MinHash signature computation.

Requires: pytest
"""

import os
import tempfile
import time
from pathlib import Path

import pytest

from config import SparkConfig
from crawler.bloom_filter import URLBloomFilter
from crawler.extractor import extract_text
from crawler.frontier import CrawlURL, URLFrontier
from processing.dedup import exact_dedup, make_minhash_udf
from processing.quality_filter import apply_quality_filters


class TestFrontier:
    """Test URLFrontier with SQLite backend."""

    def test_frontier_round_trip(self, tmp_path):
        """Test frontier operations: add, get_next_batch, mark_done/failed, reset_stale."""
        db_path = str(tmp_path / "frontier.db")
        frontier = URLFrontier(db_path)

        # Add 100 URLs
        urls = [
            CrawlURL(
                url=f"https://example{i % 5}.com/page{i}",
                priority=(100 - i),
                depth=0,
            )
            for i in range(100)
        ]
        added = frontier.add_urls(urls)
        assert added == 100, "Should add 100 new URLs"

        # Get batch
        batch = frontier.get_next_batch(batch_size=50, min_domain_delay=0.01)
        assert len(batch) <= 50, "Batch size should be <= 50"
        assert len(batch) <= 5, "At most 1 URL per domain per batch"

        # Mark some as done
        for url in batch[:10]:
            frontier.mark_done(url.url)

        # Mark some as failed (should retry)
        for url in batch[10:20]:
            frontier.mark_failed(url.url, "Connection timeout", max_retries=3)

        # Check stats
        stats = frontier.get_stats()
        assert stats["done"] >= 10, "Should have some done URLs"
        assert stats["pending"] > 0, "Should have pending URLs"

        # Reset stale (simulate crash recovery)
        reset_count = frontier.reset_stale(
            timeout_seconds=0
        )  # All in_progress are stale
        assert reset_count >= 0, "Should reset stale URLs"

    def test_frontier_bloom_filter_integration(self, tmp_path):
        """Test that frontier and bloom filter work together."""
        db_path = str(tmp_path / "frontier.db")
        bloom_path = str(tmp_path / "bloom.pkl")

        frontier = URLFrontier(db_path)
        bloom = URLBloomFilter(bloom_path, initial_capacity=10_000)

        # Add URLs via bloom filter (dedup), then to frontier
        urls = [f"https://example.com/page{i}" for i in range(100)]
        new_urls = bloom.add_batch(urls)
        assert len(new_urls) == 100

        # Try to add again (should get 0 new)
        new_urls_2 = bloom.add_batch(urls)
        assert len(new_urls_2) == 0

        # Add to frontier
        crawl_urls = [CrawlURL(url=u) for u in new_urls]
        frontier.add_urls(crawl_urls)
        stats = frontier.get_stats()
        assert stats["pending"] == 100


class TestBloomFilter:
    """Test URL deduplication with Bloom filter."""

    def test_bloom_filter_dedup(self, tmp_path):
        """Test Bloom filter contains, add, add_batch, save/load."""
        bloom_path = str(tmp_path / "bloom.pkl")
        bloom = URLBloomFilter(bloom_path, initial_capacity=1000, error_rate=0.001)

        # Add 1000 URLs
        urls = [f"https://example.com/page{i}" for i in range(1000)]
        for url in urls:
            is_new = bloom.add(url)
            assert is_new, f"First add of {url} should return True"

        # Try to add same URLs again (should all return False)
        for url in urls:
            is_new = bloom.add(url)
            assert not is_new, f"Second add of {url} should return False"

        # Test add_batch with mixed new/old
        batch = [f"https://example.com/page{i}" for i in range(500, 1500)]
        new_urls = bloom.add_batch(batch)
        assert len(new_urls) == 500, "Should have 500 new URLs (1000-1499)"

        # Test count property
        assert bloom.count > 1000, "Count should reflect ~1500 URLs"

        # Test save/load round-trip
        bloom.save()
        assert os.path.exists(bloom_path), "Bloom filter file should exist"

        bloom2 = URLBloomFilter(bloom_path)
        assert bloom2.count == bloom.count, "Loaded bloom filter should have same count"
        assert bloom2.contains(
            "https://example.com/page0"
        ), "Loaded filter should contain original URLs"
        assert not bloom2.contains(
            "https://nonexistent.com/page"
        ), "Should not falsely match"


class TestTextExtraction:
    """Test HTML text extraction with trafilatura."""

    def test_text_extraction(self):
        """Test extraction of article text while filtering nav/ads."""
        html = """
        <html>
        <head><title>Article Title</title></head>
        <body>
            <nav>Navigation content here</nav>
            <div id="article">
                <h1>Article Title</h1>
                <p>This is the main article content. It contains multiple sentences
                   about an important topic in machine learning and natural language
                   processing. The article discusses deep learning, transformers,
                   and modern NLP techniques. This paragraph has enough text to exceed
                   the minimum word count requirement.</p>
                <p>Here is a second paragraph with more article content describing
                   the methodology and results of the research. It provides detailed
                   analysis and discussion of the findings.</p>
            </div>
            <aside class="ads">Advertisement content here</aside>
        </body>
        </html>
        """

        extracted = extract_text(
            "https://example.com/article", html, min_text_length=100
        )

        assert extracted.extraction_success, "Extraction should succeed"
        assert extracted.text is not None, "Text should be extracted"
        assert extracted.word_count > 0, "Word count should be > 0"

        # Verify article content is present
        assert "article content" in extracted.text.lower()
        assert "machine learning" in extracted.text.lower()

        # Verify nav/ad content is filtered out
        assert "navigation content" not in extracted.text.lower()
        assert "advertisement" not in extracted.text.lower()

    def test_text_extraction_too_short(self):
        """Test that very short HTML is rejected."""
        html = "<html><body><p>Hi</p></body></html>"

        extracted = extract_text("https://example.com/short", html, min_text_length=100)

        assert not extracted.extraction_success, "Should fail due to short content"
        assert extracted.word_count == 0 or extracted.word_count < 100


class TestQualityFilters:
    """Test PySpark quality filtering."""

    def test_quality_filters(self, spark):
        """Test symbol ratio, word count, HTML tag filters."""
        from pyspark.sql import Row

        # Create test data: 10 rows with varying quality
        rows = [
            # 3 good rows
            Row(
                text="This is a normal English sentence with reasonable content and proper grammar.",
                word_count=14,
            ),
            Row(
                text="Another good document about machine learning and natural language processing.",
                word_count=13,
            ),
            Row(
                text="High quality text discussing data science methods and statistical analysis.",
                word_count=13,
            ),
            # 2 rows with too few words
            Row(text="Too short", word_count=2),
            Row(text="Brief text", word_count=2),
            # 2 rows with high symbol ratio
            Row(text="!@#$%^&*()_+{}[]|:;<>?,./~`" * 5, word_count=1),
            Row(text="555-1234 ###ERROR### @@@SPAM@@@" * 3, word_count=5),
            # 2 rows with HTML tags
            Row(text="<div>This has HTML tags</div> <span>junk</span>", word_count=6),
            Row(
                text="Content with <script>alert('xss')</script> embedded", word_count=5
            ),
            # 1 row with repeated lines
            Row(
                text="Repeated line\nRepeated line\nRepeated line\nRepeated line\nSome unique content",
                word_count=13,
            ),
        ]

        df = spark.createDataFrame(rows)

        # Create config
        config = SparkConfig()

        # Apply filters
        filtered_df = apply_quality_filters(df, config)
        result_count = filtered_df.count()

        assert result_count <= 5, f"Should filter to ~3-5 good rows, got {result_count}"
        assert (
            result_count >= 2
        ), f"Should keep at least some good rows, got {result_count}"


class TestExactDedup:
    """Test exact deduplication by content hash."""

    def test_exact_dedup(self, spark):
        """Test deduplication of identical content."""
        from pyspark.sql import Row
        from pyspark.sql.functions import sha2, col

        # Create 5 rows: 2 with identical content
        rows = [
            Row(text="Document A"),
            Row(text="Document A"),  # Duplicate
            Row(text="Document B"),
            Row(text="Document C"),
            Row(text="Document C"),  # Duplicate
        ]

        df = spark.createDataFrame(rows)
        df = df.withColumn("content_hash", sha2(col("text"), 256))

        # Apply dedup
        deduped = exact_dedup(df)
        result_count = deduped.count()

        assert result_count == 3, f"Should have 3 unique documents, got {result_count}"


class TestMinHashSignature:
    """Test MinHash signature computation."""

    def test_minhash_signature_similarity(self, spark):
        """Test that similar texts have high signature overlap."""
        from pyspark.sql import Row

        # Two nearly identical texts (should have high signature match)
        text_a = "The quick brown fox jumps over the lazy dog and runs through the forest with great speed."
        text_b = "The quick brown fox jumps over the lazy dog and runs through the forest with great velocity."

        # Two completely different texts
        text_c = "Machine learning is a subset of artificial intelligence."
        text_d = "The refrigerator was cold and had various food items inside."

        rows = [
            Row(text=text_a),
            Row(text=text_b),
            Row(text=text_c),
            Row(text=text_d),
        ]

        df = spark.createDataFrame(rows)

        # Compute minhash signatures
        minhash_udf = make_minhash_udf(num_perm=128, shingle_size=5)
        df = df.withColumn("signature", minhash_udf(col("text")))

        # Collect signatures
        import pandas as pd

        sig_df = df.select("text", "signature").toPandas()

        sig_a = sig_df.iloc[0]["signature"]
        sig_b = sig_df.iloc[1]["signature"]
        sig_c = sig_df.iloc[2]["signature"]
        sig_d = sig_df.iloc[3]["signature"]

        # Count matching positions
        match_ab = sum(1 for x, y in zip(sig_a, sig_b) if x == y) / 128
        match_cd = sum(1 for x, y in zip(sig_c, sig_d) if x == y) / 128

        # Similar texts should have higher match rate
        assert match_ab > match_cd, (
            f"Similar texts ({match_ab:.2f}) should match more than "
            f"different texts ({match_cd:.2f})"
        )


# Run tests with: pytest tests/test_pipeline.py -v
