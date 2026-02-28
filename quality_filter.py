"""
processing/quality_filter.py — Text quality filters for the Spark pipeline.

Filter design is based on techniques from:
  • Gopher  (Rae et al., 2021)  — word count, symbol ratios, repetition
  • C4      (Raffel et al., 2020) — line-level dedup, boilerplate removal
  • FineWeb (Penedo et al., 2024) — aggressive quality scoring

Each filter is either a column expression (fast) or a ``@udf`` (for logic
that can't be expressed in Spark SQL).  We apply cheap filters *first* to
reduce data volume before running expensive UDFs.
"""
import re
import unicodedata
from collections import Counter

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.functions import col, size, split, udf
from pyspark.sql.types import BooleanType, FloatType, StringType

from config import SparkConfig


# ────────────────────────────────────────────────────────────────────
# UDFs
# ────────────────────────────────────────────────────────────────────

@udf(FloatType())
def symbol_to_word_ratio(text: str) -> float:
    """
    Fraction of non-alphabetic characters in *text*.
    High values → code dumps, base64, or garbage.  Threshold ≈ 0.30.
    """
    if not text:
        return 1.0
    alpha = sum(1 for c in text if c.isalpha())
    return 1.0 - (alpha / max(len(text), 1))


@udf(FloatType())
def repeated_line_ratio(text: str) -> float:
    """
    Fraction of lines that are exact duplicates of another line.
    Catches boilerplate, nav menus, and copy-paste content.
    """
    if not text:
        return 1.0
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return 1.0
    return 1.0 - (len(set(lines)) / len(lines))


@udf(FloatType())
def repeated_ngram_ratio(text: str) -> float:
    """
    Fraction of 10-grams that appear more than once.
    Catches repetitive text that line-level dedup misses.
    """
    if not text:
        return 1.0
    words = text.split()
    n = 10
    if len(words) < n:
        return 0.0
    ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    if not counts:
        return 0.0
    return sum(1 for c in counts.values() if c > 1) / len(counts)


@udf(StringType())
def normalize_unicode(text: str) -> str:
    """
    NFKC normalization + whitespace cleanup.

    NFKC is preferred over NFC because it collapses compatibility characters:
      ﬁ → fi   ² → 2   ½ → 1⁄2
    This reduces vocabulary fragmentation during BPE tokenization.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    # Replace exotic Unicode whitespace with plain space
    text = re.sub(r"[\u00a0\u2000-\u200b\u2028\u2029\u3000\ufeff]", " ", text)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip control characters (except newline, tab)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    return text.strip()


@udf(BooleanType())
def has_html_tags(text: str) -> bool:
    """``True`` if residual HTML tags remain (extraction failure)."""
    if not text:
        return False
    return bool(
        re.search(
            r"<(div|span|script|style|table|tr|td|p|br|img|a)\b", text, re.I
        )
    )


# ────────────────────────────────────────────────────────────────────
# Main entry point
# ────────────────────────────────────────────────────────────────────

def apply_quality_filters(df: DataFrame, config: SparkConfig) -> DataFrame:
    """
    Chain all quality filters into a single Spark transformation.

    Order of operations (cheapest first):
      1.  Unicode normalization
      2.  Recompute word count
      3.  Column-expression filters (word count bounds)
      4.  UDF-based filters (symbol ratio, repetition, HTML residue)
    """
    # 1. Normalize
    df = df.withColumn("text", normalize_unicode(col("text")))

    # 2. Recompute word_count after normalization
    df = df.withColumn("word_count", size(split(col("text"), r"\s+")))

    # 3. Cheap column-expression filters
    df = (
        df.filter(col("word_count") >= config.min_word_count)
        .filter(col("word_count") <= config.max_word_count)
    )

    # 4. UDF-based filters
    df = (
        df.withColumn("_sym_ratio", symbol_to_word_ratio(col("text")))
        .withColumn("_line_rep", repeated_line_ratio(col("text")))
        .withColumn("_has_html", has_html_tags(col("text")))
        .filter(col("_sym_ratio") <= config.max_symbol_ratio)
        .filter(col("_line_rep") <= config.max_line_repetition_ratio)
        .filter(~col("_has_html"))
        .drop("_sym_ratio", "_line_rep", "_has_html")
    )

    return df
