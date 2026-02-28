"""
Configuration dataclasses for the LLM pre-training data pipeline.

Defines CrawlerConfig, SparkConfig, and PipelineConfig with sensible defaults
for async web crawling, PySpark batch processing, and end-to-end orchestration.
"""

from dataclasses import dataclass, field


@dataclass
class CrawlerConfig:
    """
    Configuration for the async web crawler component.

    Controls concurrency, politeness (domain rate-limiting), robustness
    (retries), content filtering, and storage backends.
    """

    # Concurrency and politeness
    max_concurrent_requests: int = (
        100  # Balance throughput vs resource usage and politeness
    )
    max_per_domain: int = 2  # Avoid overwhelming any single domain
    domain_delay_seconds: float = 1.0  # Respect robots.txt and serve load

    # Reliability
    max_retries: int = 3  # Handle transient failures without excessive attempts
    retry_backoff_base: float = 2.0  # Exponential backoff: 2s, 4s, 8s delays
    request_timeout_seconds: int = 30  # Standard HTTP timeout, avoid hanging

    # Rotating user agents for politeness
    user_agents: list[str] = field(
        default_factory=lambda: [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/90.0.4430.93 Safari/537.36",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        ]
    )

    # Storage paths
    output_dir: str = "data/raw_crawl"  # Where to store crawled HTML/text
    frontier_db_path: str = "data/frontier.db"  # URL frontier queue (SQLite)
    bloom_filter_path: str = "data/url_bloom.pkl"  # Serialized bloom filter for dedup

    # Bloom filter tuning for URL deduplication
    bloom_expected_items: int = 100_000_000  # Expect ~100M unique URLs in crawl
    bloom_false_positive_rate: float = 0.001  # 0.1% FPR acceptable trade-off for memory

    # Content filtering
    max_content_length_bytes: int = 10_000_000  # 10MB max; skip bloated/binary files
    min_text_length: int = 200  # Minimum viable text content in characters


@dataclass
class SparkConfig:
    """
    Configuration for PySpark batch processing and Delta Lake operations.

    Controls resource allocation, data paths, quality filtering (word count,
    symbol ratio, repetition), language detection, and deduplication (MinHash/LSH).
    """

    # Spark cluster setup
    app_name: str = "llm-pretraining-pipeline"
    master: str = (
        "local[*]"  # Use all available cores; change to yarn/k8s in production
    )
    driver_memory: str = "8g"
    executor_memory: str = "8g"

    # Data paths (all use Delta format for ACID transactions)
    raw_data_path: str = "data/delta/raw"  # Input: crawled documents
    delta_cleaned_path: str = "data/delta/cleaned"  # After quality & language filters
    delta_deduped_path: str = "data/delta/deduped"  # After MinHash/LSH deduplication
    delta_quarantine_path: str = (
        "data/delta/quarantine"  # Rejected documents for inspection
    )
    final_output_path: str = "data/final_training_corpus"  # Ready for model training

    # Quality filters
    min_word_count: int = 50  # Skip very short documents (fragments, titles only)
    max_word_count: int = 50_000  # Skip unreasonably long documents (likely corrupted)
    max_symbol_ratio: float = 0.10  # Skip if >10% non-alphanumeric (code, binary, spam)
    max_line_repetition_ratio: float = (
        0.30  # Skip if >30% lines repeated (boilerplate, headers)
    )

    # Language detection and filtering
    target_language: str = "en"  # Only keep English documents
    language_confidence_threshold: float = 0.90  # Only keep detections >90% confident
    fasttext_model_path: str = "models/lid.176.ftz"  # FastText language ID model

    # MinHash + LSH deduplication tuning
    minhash_num_perm: int = 128  # Higher = better precision, more memory/compute
    minhash_shingle_size: int = (
        5  # 5-token shingles: balance between granularity and memory
    )
    lsh_threshold: float = 0.80  # Treat as duplicates if Jaccard similarity >= 0.80
    lsh_num_bands: int = (
        16  # 128 perms / 16 bands = 8 rows per band; tune collision/coverage trade-off
    )

    # Delta Lake partitioning
    delta_partition_columns: list[str] = field(default_factory=lambda: ["crawl_date"])


@dataclass
class PipelineConfig:
    """
    Top-level pipeline configuration composed of crawler and Spark configs.

    Also controls experiment tracking via Weights & Biases (optional).
    """

    # Subconfigurations
    crawler: CrawlerConfig = field(default_factory=CrawlerConfig)
    spark: SparkConfig = field(default_factory=SparkConfig)

    # Experiment tracking
    wandb_project: str = "llm-pretraining"
    wandb_enabled: bool = False  # Set to True to log runs to Weights & Biases
