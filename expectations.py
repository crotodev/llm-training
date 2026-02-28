"""
validation/expectations.py — Data quality validation for the pipeline.

Implements five core checks that every LLM training dataset must pass:
  1.  No null text fields.
  2.  Word count within expected range [50, 100 000].
  3.  No residual HTML tags  (extraction failure signal).
  4.  Content-hash uniqueness (post-dedup sanity).
  5.  Language distribution is >90 % target language.

Any check that fails is logged as a WARNING but does **not** crash the
pipeline — you get a quarantine path for bad records and a full report.

Why implement checks directly rather than Great Expectations?
  GE has a 200+ transitive dependency tree that conflicts with PySpark
  and Delta Lake jars frequently.  For five well-defined checks the
  direct approach is simpler, faster, and easier to debug.  If you
  later need 50+ checks, auto-generated docs, or Slack alerting, GE
  is worth the dependency cost.
"""
import logging
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col

logger = logging.getLogger(__name__)


def validate_dataset(df: DataFrame) -> dict[str, Any]:
    """
    Run all quality checks and return a structured results dict.

    Returns::

        {
            "all_passed": True | False,
            "checks": {
                "no_null_text":        {"passed": bool, …},
                "word_count_range":    {"passed": bool, …},
                "no_html_tags":        {"passed": bool, …},
                "content_uniqueness":  {"passed": bool, …},
                "language_distribution": {"passed": bool, …},
            }
        }
    """
    total = df.count()
    checks: dict[str, dict] = {}
    all_passed = True

    def _report(name: str, passed: bool, detail: str, extra: dict | None = None):
        nonlocal all_passed
        sym = "✓" if passed else "✗"
        logger.info("  [%s] %s: %s", sym, name, detail)
        if not passed:
            all_passed = False
        info: dict[str, Any] = {"passed": passed, "detail": detail}
        if extra:
            info.update(extra)
        checks[name] = info

    # ── 1. No null text ─────────────────────────────────────────────
    nulls = df.filter(col("text").isNull()).count()
    _report(
        "no_null_text",
        nulls == 0,
        f"{nulls} nulls / {total:,} records",
        {"null_count": nulls},
    )

    # ── 2. Word count in [50, 100 000] ──────────────────────────────
    out = df.filter((col("word_count") < 50) | (col("word_count") > 100_000)).count()
    ratio = out / max(total, 1)
    _report(
        "word_count_range",
        ratio < 0.01,
        f"{out:,} out of range ({ratio*100:.2f}%)",
        {"out_of_range": out, "ratio": ratio},
    )

    # ── 3. No residual HTML ─────────────────────────────────────────
    html_re = r"<(div|span|script|style|table|p|br)\b"
    html_ct = df.filter(col("text").rlike(html_re)).count()
    html_ratio = html_ct / max(total, 1)
    _report(
        "no_html_tags",
        html_ratio < 0.01,
        f"{html_ct:,} with HTML ({html_ratio*100:.2f}%)",
        {"html_count": html_ct},
    )

    # ── 4. Content-hash uniqueness ──────────────────────────────────
    unique = df.select("content_hash").distinct().count()
    dup_ratio = 1.0 - unique / max(total, 1)
    _report(
        "content_uniqueness",
        dup_ratio < 0.01,
        f"{unique:,} unique / {total:,} total ({dup_ratio*100:.2f}% dups)",
        {"unique_hashes": unique, "dup_ratio": dup_ratio},
    )

    # ── 5. Language distribution ────────────────────────────────────
    lang_rows = (
        df.groupBy("detected_language")
        .count()
        .orderBy(F.desc("count"))
        .limit(10)
        .collect()
    )
    en_count = sum(r["count"] for r in lang_rows if r["detected_language"] == "en")
    en_ratio = en_count / max(total, 1)
    dist = {r["detected_language"]: r["count"] for r in lang_rows}
    _report(
        "language_distribution",
        en_ratio > 0.90,
        f"{en_ratio*100:.1f}% English",
        {"english_ratio": en_ratio, "distribution": dist},
    )

    logger.info(
        "  Overall: %s",
        "ALL CHECKS PASSED ✓" if all_passed else "SOME CHECKS FAILED ✗",
    )
    return {"all_passed": all_passed, "checks": checks}


def quarantine_bad_records(
    df: DataFrame, quarantine_path: str
) -> DataFrame:
    """
    Separate records that fail hard quality rules into a quarantine table.
    Returns the "good" records DataFrame.
    """
    bad = df.filter(
        col("text").isNull()
        | (col("word_count") < 50)
        | (col("word_count") > 100_000)
        | col("text").rlike(r"<(div|span|script|style|table|p|br)\b")
    )
    bad_ct = bad.count()
    if bad_ct > 0:
        logger.info("Quarantining %s bad records → %s", f"{bad_ct:,}", quarantine_path)
        bad.write.format("delta").mode("append").save(quarantine_path)

    return df.subtract(bad)
