"""
config.py — Central configuration for the entire LLM data pipeline.

All tunable parameters live here. Every module imports from this file.
This makes it trivial to reconfigure the pipeline for different scales,
domains, or languages without touching any implementation code.
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CrawlerConfig:
    """Configuration for the async web crawler."""

    # ── Concurrency ──────────────────────────────────────────────────
    max_concurrent_requests: int = 100        # Total concurrent HTTP connections
    max_per_domain: int = 2                   # Max concurrent requests per domain
    domain_delay_seconds: float = 1.0         # Minimum gap between requests to same domain

    # ── Retry ────────────────────────────────────────────────────────
    max_retries: int = 3
    retry_backoff_base: float = 2.0           # Exponential backoff multiplier
    request_timeout_seconds: int = 30

    # ── User agents (rotated to reduce blocking risk) ────────────────
    user_agents: list[str] = field(default_factory=lambda: [
        "Mozilla/5.0 (compatible; LLMDataBot/1.0; +https://example.com/bot)",
        "Mozilla/5.0 (compatible; ResearchCrawler/1.0)",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    ])

    # ── Storage paths ────────────────────────────────────────────────
    output_dir: str = "data/raw_crawl"
    frontier_db_path: str = "data/frontier.db"
    bloom_filter_path: str = "data/url_bloom.pkl"

    # ── Bloom filter sizing ──────────────────────────────────────────
    bloom_expected_items: int = 100_000_000    # Capacity: 100 M URLs
    bloom_false_positive_rate: float = 0.001   # 0.1 % false positive rate

    # ── Content limits ───────────────────────────────────────────────
    max_content_length_bytes: int = 10_000_000  # 10 MB max page size
    min_text_length: int = 200                  # Min extracted text chars


@dataclass
class SparkConfig:
    """Configuration for the PySpark processing pipeline."""

    # ── Spark cluster ────────────────────────────────────────────────
    app_name: str = "LLM-Data-Pipeline"
    master: str = "local[*]"                   # All local cores; override for cluster
    driver_memory: str = "8g"
    executor_memory: str = "16g"

    # ── Data paths ───────────────────────────────────────────────────
    raw_data_path: str = "data/raw_crawl"
    delta_cleaned_path: str = "data/delta/cleaned"
    delta_deduped_path: str = "data/delta/deduplicated"
    delta_quarantine_path: str = "data/delta/quarantine"
    final_output_path: str = "data/final"

    # ── Quality-filter thresholds ────────────────────────────────────
    min_word_count: int = 50
    max_word_count: int = 100_000
    max_symbol_ratio: float = 0.3              # Non-alpha / total chars
    max_line_repetition_ratio: float = 0.3     # Fraction of duplicated lines

    # ── Language filtering ───────────────────────────────────────────
    target_language: str = "en"
    language_confidence_threshold: float = 0.7
    fasttext_model_path: str = "models/lid.176.ftz"

    # ── MinHash deduplication ────────────────────────────────────────
    minhash_num_perm: int = 128                # Signature size (must = bands × rows)
    minhash_shingle_size: int = 5              # Word n-gram size for shingling
    lsh_threshold: float = 0.80                # Jaccard similarity threshold
    lsh_num_bands: int = 16                    # LSH bands (16 × 8 = 128)

    # ── Delta Lake ───────────────────────────────────────────────────
    delta_partition_columns: list[str] = field(default_factory=lambda: ["crawl_date"])


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration composing all sub-configs."""
    crawler: CrawlerConfig = field(default_factory=CrawlerConfig)
    spark: SparkConfig = field(default_factory=SparkConfig)

    # ── Tracking ─────────────────────────────────────────────────────
    wandb_project: str = "llm-data-pipeline"
    wandb_enabled: bool = False                # Flip to True when W&B is configured
