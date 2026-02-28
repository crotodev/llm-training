"""
Main Spark pipeline orchestrating data ingestion, quality filtering, language detection, and Delta Lake write.

Chains together:
1. JSONL ingestion with schema enforcement
2. Quality filtering (symbols, repetition, HTML)
3. Language detection and filtering
4. Delta Lake partitioned write

Produces clean, deduplicated, language-filtered training data.

Requires: pyspark delta-spark
"""

import logging
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sha2
from pyspark.sql.types import (
    DoubleType,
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

# JSONL schema for crawled content
CRAWL_SCHEMA = StructType(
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
        StructField("fetch_time_ms", DoubleType(), nullable=True),
        StructField("content_type", StringType(), nullable=True),
    ]
)


def ingest_raw_data(spark: SparkSession, raw_path: str) -> dict:
    """
    Ingest raw JSONL data with schema enforcement.

    Reads JSONL files from raw_path, applies schema, filters out null/empty
    text, and adds ingested_at timestamp.

    Args:
        spark: SparkSession instance.
        raw_path: Path to raw JSONL files (partition structure: date=*/domain=*).

    Returns:
        Dict with 'dataframe' and 'count' keys.
    """
    logger.info(f"Ingesting raw data from {raw_path}")

    # Read JSONL with schema, permissive mode
    df = spark.read.schema(CRAWL_SCHEMA).mode("PERMISSIVE").json(raw_path)

    # Filter out null/empty text
    df = df.filter(col("text").isNotNull() & (col("text") != ""))

    # Add ingestion timestamp
    df = df.withColumn("ingested_at", col("crawl_timestamp"))

    count = df.count()
    logger.info(f"Raw data ingested: {count} records")

    return {"dataframe": df, "count": count}


def run_processing(config: SparkConfig) -> dict:
    """
    Run full processing pipeline: ingest → quality → language → Delta write.

    Orchestrates the complete pipeline with logging at each stage.
    Ensures SparkSession is stopped in finally block.

    Args:
        config: SparkConfig with all settings.

    Returns:
        Dict with step counts: {raw, after_quality, after_language, written}.
    """
    spark = None
    stats = {
        "raw": 0,
        "after_quality": 0,
        "after_language": 0,
        "written": 0,
    }

    try:
        # Create SparkSession
        spark = create_spark_session(config)
        logger.info(f"SparkSession created: {config.app_name}")

        # Step 1: Ingest raw data
        ingest_result = ingest_raw_data(spark, config.raw_data_path)
        df = ingest_result["dataframe"]
        stats["raw"] = ingest_result["count"]
        logger.info(f"Step 1 - Raw ingestion: {stats['raw']} records")

        # Step 2: Apply quality filters
        df = apply_quality_filters(df, config)
        stats["after_quality"] = df.count()
        pct_retained = 100.0 * stats["after_quality"] / max(stats["raw"], 1)
        logger.info(
            f"Step 2 - Quality filtering: {stats['after_quality']} records "
            f"({pct_retained:.1f}% retained)"
        )

        # Step 3: Apply language detection
        df = add_language_detection(df, spark, config)
        stats["after_language"] = df.count()
        pct_retained = 100.0 * stats["after_language"] / max(stats["after_quality"], 1)
        logger.info(
            f"Step 3 - Language filtering: {stats['after_language']} records "
            f"({pct_retained:.1f}% retained)"
        )

        # Step 4: Add content hash for deduplication
        df = df.withColumn("content_hash", sha2(col("text"), 256))

        # Step 5: Write to Delta Lake
        stats["written"] = write_delta(
            df,
            config.delta_cleaned_path,
            partition_columns=config.delta_partition_columns,
            mode="append",
        )
        logger.info(
            f"Step 4 - Delta write: {stats['written']} records written to "
            f"{config.delta_cleaned_path}"
        )

        # Log final summary
        overall_pct = 100.0 * stats["written"] / max(stats["raw"], 1)
        logger.info(
            f"Pipeline complete. Overall retention: "
            f"{stats['written']}/{stats['raw']} ({overall_pct:.1f}%)"
        )

        return stats

    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise

    finally:
        if spark:
            logger.info("Stopping SparkSession")
            spark.stop()
