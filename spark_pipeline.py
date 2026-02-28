"""
processing/spark_pipeline.py — Full PySpark processing pipeline orchestrator.

Reads raw JSONL from the crawler → enforces schema → quality filters →
language detection → content hash → writes to Delta Lake.
"""
import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col, length
from pyspark.sql.types import (
    FloatType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from config import SparkConfig
from processing.delta_writer import write_delta
from processing.language_filter import add_language_detection
from processing.quality_filter import apply_quality_filters
from processing.spark_session import create_spark_session

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────
# Schema for raw JSONL
# ────────────────────────────────────────────────────────────────────

RAW_CRAWL_SCHEMA = StructType(
    [
        StructField("url", StringType(), nullable=False),
        StructField("domain", StringType(), nullable=False),
        StructField("crawl_date", StringType(), nullable=False),
        StructField("crawl_timestamp", StringType(), nullable=True),
        StructField("text", StringType(), nullable=True),
        StructField("title", StringType(), nullable=True),
        StructField("author", StringType(), nullable=True),
        StructField("date", StringType(), nullable=True),
        StructField("language", StringType(), nullable=True),
        StructField("word_count", IntegerType(), nullable=True),
        StructField("fetch_status", IntegerType(), nullable=True),
        StructField("fetch_time_ms", FloatType(), nullable=True),
        StructField("content_type", StringType(), nullable=True),
    ]
)


# ────────────────────────────────────────────────────────────────────
# Ingestion
# ────────────────────────────────────────────────────────────────────

def ingest_raw_data(spark: SparkSession, raw_path: str) -> DataFrame:
    """
    Read JSONL crawl output into a Spark DataFrame with schema enforcement.

    ``mode=PERMISSIVE`` means bad records get null fields rather than
    failing the whole job — essential for web-crawled data which is
    inherently messy.
    """
    df = (
        spark.read.schema(RAW_CRAWL_SCHEMA)
        .option("mode", "PERMISSIVE")
        .json(raw_path)
    )
    # Drop records that have no text at all
    df = df.filter(col("text").isNotNull() & (length(col("text")) > 0))
    df = df.withColumn("ingested_at", F.current_timestamp())
    return df


# ────────────────────────────────────────────────────────────────────
# Pipeline entry point
# ────────────────────────────────────────────────────────────────────

def run_processing(config: SparkConfig) -> dict[str, int]:
    """
    Execute the full processing pipeline.

    Returns a dict of record counts at each stage for logging / W&B.
    """
    spark = create_spark_session(config)
    counts: dict[str, int] = {}

    try:
        # ── 1. Ingest ───────────────────────────────────────────────
        logger.info("[1/4] Ingesting raw crawl data from %s …", config.raw_data_path)
        df = ingest_raw_data(spark, config.raw_data_path)
        counts["raw"] = df.count()
        logger.info("  Raw records: %s", f"{counts['raw']:,}")

        # ── 2. Quality filters ──────────────────────────────────────
        logger.info("[2/4] Applying quality filters …")
        df = apply_quality_filters(df, config)
        counts["after_quality"] = df.count()
        logger.info(
            "  After quality: %s (%.1f%% retained)",
            f"{counts['after_quality']:,}",
            counts["after_quality"] / max(counts["raw"], 1) * 100,
        )

        # ── 3. Language detection ───────────────────────────────────
        logger.info("[3/4] Running language detection …")
        df = add_language_detection(df, spark, config)
        counts["after_language"] = df.count()
        logger.info(
            "  After language filter: %s (%.1f%% of original)",
            f"{counts['after_language']:,}",
            counts["after_language"] / max(counts["raw"], 1) * 100,
        )

        # ── 4. Content hash + write ────────────────────────────────
        logger.info("[4/4] Writing to Delta Lake at %s …", config.delta_cleaned_path)
        df = df.withColumn("content_hash", F.sha2(col("text"), 256))
        write_delta(
            df,
            config.delta_cleaned_path,
            mode="overwrite",
            partition_cols=config.delta_partition_columns,
        )
        counts["written"] = (
            spark.read.format("delta").load(config.delta_cleaned_path).count()
        )
        logger.info("  Written: %s records", f"{counts['written']:,}")

    finally:
        spark.stop()

    return counts
