"""
Data quality validation for LLM pre-training corpus.

This module provides lightweight data quality checks for the deduplication
pipeline output. We implement checks directly using PySpark SQL functions
rather than adopting Great Expectations (GE).

**Why not Great Expectations?**

Great Expectations is a comprehensive data validation framework, but it
introduces 200+ transitive dependencies (boto3, altair, marshmallow, sqlalchemy,
jsonschema, etc.) that frequently conflict with PySpark's Py4J bridge and
Delta Lake's version requirements. For a pipeline with just 5 validation
checks (null text, word count, HTML remnants, uniqueness, language distribution),
direct implementation via PySpark SQL is:
- Simpler (no dependency resolution hell)
- Faster (no abstraction overhead)
- More transparent (validation logic is explicit, not hidden in config YAML)

If you need 50+ checks with stakeholder-facing reports, GE is worth it.
For our use case: direct PySpark wins.

Requires: pyspark delta-spark
"""

import logging
import re

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, count, countDistinct, regexp_extract, when

logger = logging.getLogger(__name__)


def validate_dataset(df: DataFrame) -> dict:
    """
    Run data quality checks on deduplicated corpus.

    Validates 5 critical properties:
    1. no_null_text: Zero null or empty text fields
    2. word_count_range: <1% outside [50, 100,000]
    3. no_html_tags: <1% contain residual HTML tags
    4. content_uniqueness: <1% duplicate content_hash values
    5. language_distribution: >90% in target language (English)

    Each check returns {passed: bool, detail: str, ...} with metrics.

    Args:
        df: Deduplicated DataFrame with text, word_count, detected_language,
            content_hash columns.

    Returns:
        Dict with structure:
        {
            "all_passed": bool,
            "total_records": int,
            "checks": {
                "check_name": {
                    "passed": bool,
                    "detail": str,
                    "value": float,
                    "threshold": float
                },
                ...
            }
        }
    """
    total = df.count()
    logger.info(f"Validating dataset with {total} records")

    checks = {}

    # Check 1: No null text
    null_text = df.filter(col("text").isNull() | (col("text") == "")).count()
    check_1_passed = null_text == 0
    checks["no_null_text"] = {
        "passed": check_1_passed,
        "detail": f"{null_text} null/empty text fields",
        "value": null_text,
        "threshold": 0,
    }
    logger.info(
        f"{'✓' if check_1_passed else '✗'} Check 1 - No null text: "
        f"{null_text} nulls"
    )

    # Check 2: Word count range [50, 100,000]
    out_of_range = df.filter(
        (col("word_count") < 50) | (col("word_count") > 100_000)
    ).count()
    out_of_range_pct = 100.0 * out_of_range / max(total, 1)
    check_2_passed = out_of_range_pct < 1.0
    checks["word_count_range"] = {
        "passed": check_2_passed,
        "detail": f"{out_of_range_pct:.2f}% outside [50, 100K]",
        "value": out_of_range_pct,
        "threshold": 1.0,
    }
    logger.info(
        f"{'✓' if check_2_passed else '✗'} Check 2 - Word count range: "
        f"{out_of_range_pct:.2f}% out of range"
    )

    # Check 3: No HTML tags (check for common tags)
    # Regex pattern for common HTML tags
    html_pattern = r"<(div|span|script|style|p|a|img|br|hr|form|input|button|table|tr|td|th|h[1-6]|li|ul|ol|pre|code)[>\s]"
    with_html = df.filter(col("text").rlike(html_pattern)).count()
    with_html_pct = 100.0 * with_html / max(total, 1)
    check_3_passed = with_html_pct < 1.0
    checks["no_html_tags"] = {
        "passed": check_3_passed,
        "detail": f"{with_html_pct:.2f}% contain HTML tags",
        "value": with_html_pct,
        "threshold": 1.0,
    }
    logger.info(
        f"{'✓' if check_3_passed else '✗'} Check 3 - No HTML tags: "
        f"{with_html_pct:.2f}% with HTML"
    )

    # Check 4: Content uniqueness (check for duplicate content_hash)
    if "content_hash" in df.columns:
        unique_hashes = df.select("content_hash").distinct().count()
        duplicate_pct = 100.0 * (total - unique_hashes) / max(total, 1)
        check_4_passed = duplicate_pct < 1.0
        checks["content_uniqueness"] = {
            "passed": check_4_passed,
            "detail": f"{duplicate_pct:.2f}% duplicates",
            "value": duplicate_pct,
            "threshold": 1.0,
        }
        logger.info(
            f"{'✓' if check_4_passed else '✗'} Check 4 - Content uniqueness: "
            f"{duplicate_pct:.2f}% duplicates"
        )
    else:
        logger.warning("Check 4 skipped: content_hash column missing")
        checks["content_uniqueness"] = {
            "passed": False,
            "detail": "content_hash column missing",
            "value": 0.0,
            "threshold": 1.0,
        }
        check_4_passed = False

    # Check 5: Language distribution (>90% English)
    if "detected_language" in df.columns:
        en_count = df.filter(col("detected_language") == "en").count()
        en_pct = 100.0 * en_count / max(total, 1)
        check_5_passed = en_pct > 90.0
        checks["language_distribution"] = {
            "passed": check_5_passed,
            "detail": f"{en_pct:.2f}% English",
            "value": en_pct,
            "threshold": 90.0,
        }
        logger.info(
            f"{'✓' if check_5_passed else '✗'} Check 5 - Language distribution: "
            f"{en_pct:.2f}% English"
        )
    else:
        logger.warning("Check 5 skipped: detected_language column missing")
        checks["language_distribution"] = {
            "passed": False,
            "detail": "detected_language column missing",
            "value": 0.0,
            "threshold": 90.0,
        }
        check_5_passed = False

    # Overall result
    all_passed = all(check["passed"] for check in checks.values())

    result = {
        "all_passed": all_passed,
        "total_records": total,
        "checks": checks,
    }

    if all_passed:
        logger.info("✓ All validation checks passed")
    else:
        failed = [name for name, check in checks.items() if not check["passed"]]
        logger.warning(f"✗ Validation failed. Failed checks: {', '.join(failed)}")

    return result


def quarantine_bad_records(
    df: DataFrame, quarantine_path: str, partition_columns: list[str] = None
) -> DataFrame:
    """
    Separate records failing hard quality rules into a quarantine table.

    Hard rules (immediate rejection):
    - Null or empty text
    - Word count outside [50, 100,000]
    - Contains HTML tags

    Quarantined records are written to Delta Lake for inspection.
    Clean records are returned for downstream processing.

    Args:
        df: Input DataFrame.
        quarantine_path: Path to Delta Lake quarantine table.
        partition_columns: Columns to partition by (default ["crawl_date"]).

    Returns:
        Clean DataFrame with bad records removed.
    """
    if partition_columns is None:
        partition_columns = ["crawl_date"]

    logger.info("Identifying records for quarantine")

    # Define bad record conditions
    html_pattern = r"<(div|span|script|style|p|a|img|br|hr|form|input|button|table|tr|td|th|h[1-6]|li|ul|ol|pre|code)[>\s]"

    bad_records = df.filter(
        col("text").isNull()
        | (col("text") == "")
        | (col("word_count") < 50)
        | (col("word_count") > 100_000)
        | col("text").rlike(html_pattern)
    )

    bad_count = bad_records.count()
    total_count = df.count()
    bad_pct = 100.0 * bad_count / max(total_count, 1)

    logger.info(f"Quarantining {bad_count} records ({bad_pct:.2f}% of total)")

    # Write to quarantine if any bad records
    if bad_count > 0:
        bad_records.write.format("delta").mode("append").partitionBy(
            *partition_columns
        ).save(quarantine_path)
        logger.info(f"Quarantined records written to {quarantine_path}")

    # Return clean records
    clean_df = df.filter(
        col("text").isNotNull()
        & (col("text") != "")
        & (col("word_count") >= 50)
        & (col("word_count") <= 100_000)
        & ~col("text").rlike(html_pattern)
    )

    clean_count = clean_df.count()
    logger.info(f"Returning {clean_count} clean records")

    return clean_df
