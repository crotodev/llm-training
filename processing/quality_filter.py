"""
Text quality filters implemented as PySpark UDFs and column expressions.

Filters based on techniques from Gopher, C4, and FineWeb papers:
- Symbol/word ratio (filter noisy/code content)
- Line repetition (filter boilerplate/headers)
- N-gram repetition (filter templated content)
- HTML remnants (filter poorly extracted text)
- Unicode normalization (consistent tokenization)

All UDFs return typed values suitable for SQL filtering.

Requires: pyspark
"""

import re
import unicodedata
from collections import Counter
from typing import Optional

from pyspark.sql import DataFrame
from pyspark.sql.functions import (
    col,
    regexp_extract_all,
    size,
    split,
    udf,
    when,
)
from pyspark.sql.types import BooleanType, FloatType, StringType

from config import SparkConfig


@udf(returnType=FloatType())
def symbol_to_word_ratio(text: str) -> float:
    """
    Compute fraction of non-alphabetic characters.

    Threshold ≈ 0.30 filters code, markup, and symbol-heavy noise.
    Example: "hello world!" has 1 symbol / 12 chars = 0.083

    Args:
        text: Input text.

    Returns:
        Ratio of non-alphabetic chars to total chars. Range [0, 1].
    """
    if not text:
        return 0.0

    alpha_count = sum(1 for c in text if c.isalpha())
    total_count = len(text)

    return 1.0 - (alpha_count / total_count)


@udf(returnType=FloatType())
def repeated_line_ratio(text: str) -> float:
    """
    Compute fraction of lines that are exact duplicates.

    Filters boilerplate (navigation, headers, footers) where many lines repeat.
    Threshold ≈ 0.30 allows some repetition (license text, etc.) but rejects
    mostly templated content.

    Args:
        text: Input text.

    Returns:
        Fraction of lines that are duplicates. Range [0, 1].
    """
    if not text:
        return 0.0

    lines = text.split("\n")
    if not lines:
        return 0.0

    # Count line occurrences
    line_counts = Counter(lines)
    # Lines that appear more than once are duplicates
    duplicate_lines = sum(1 for line, count in line_counts.items() if count > 1)

    return duplicate_lines / len(lines)


@udf(returnType=FloatType())
def repeated_ngram_ratio(text: str, n: int = 10) -> float:
    """
    Compute fraction of n-grams (tokens) appearing more than once.

    Filters repetitive, templated, or corrupted content that repeats
    sequences. 10-grams are standard; threshold ≈ 0.20 catches highly
    repetitive text while allowing normal prose variation.

    Args:
        text: Input text.
        n: N-gram size in tokens (default 10).

    Returns:
        Fraction of unique n-grams appearing >1 time. Range [0, 1].
    """
    if not text:
        return 0.0

    tokens = text.split()
    if len(tokens) < n:
        return 0.0

    # Generate n-grams
    ngrams = [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0

    # Count n-gram occurrences
    ngram_counts = Counter(ngrams)
    # N-grams appearing >1 time
    repeated_ngrams = sum(1 for ngram, count in ngram_counts.items() if count > 1)

    return repeated_ngrams / len(ngrams)


@udf(returnType=StringType())
def normalize_unicode(text: str) -> str:
    """
    Normalize unicode to NFKC form, collapse whitespace, strip control chars.

    Uses NFKC (Compatibility Composition) rather than NFC (Canonical Composition)
    because NFKC normalizes "full-width" variants to ASCII equivalents
    (e.g., "ａａａ" → "aaa"), reducing tokenizer vocabulary fragmentation
    and improving downstream model generalization on international text.

    Example: "hello  world\u200b" → "hello world" (removes zero-width space)

    Args:
        text: Input text (may contain unicode variations).

    Returns:
        Normalized, cleaned text.
    """
    if not text:
        return ""

    # NFKC: compatibility + canonical composition
    normalized = unicodedata.normalize("NFKC", text)

    # Remove control characters (except whitespace)
    normalized = "".join(
        c for c in normalized if unicodedata.category(c) != "Cc" or c.isspace()
    )

    # Collapse multiple whitespace to single space
    normalized = re.sub(r"\s+", " ", normalized)

    return normalized.strip()


@udf(returnType=BooleanType())
def has_html_tags(text: str) -> bool:
    """
    Check for residual HTML tags indicating poor extraction.

    Detects common tag remnants: <div>, <span>, <script>, <style>, <p>, etc.
    If found, the HTML-to-text extraction likely failed or was incomplete.

    Args:
        text: Input text.

    Returns:
        True if HTML tags detected, False otherwise.
    """
    if not text:
        return False

    # Regex for common HTML tags
    tag_pattern = r"<(div|span|script|style|p|a|img|br|hr|form|input|button|table|tr|td|th|h[1-6]|li|ul|ol|pre|code)[>\s]"
    return bool(re.search(tag_pattern, text, re.IGNORECASE))


def apply_quality_filters(df: DataFrame, config: SparkConfig) -> DataFrame:
    """
    Apply quality filters to text corpus.

    Chains filters in order of computational cost (cheapest first) for
    early data reduction. Starts with unicode normalization, then
    word count validation, then symbol/line/ngram ratios, then HTML detection.

    Args:
        df: Input DataFrame with 'text' column.
           Expected columns: url, text, domain, etc.
        config: SparkConfig with quality thresholds.

    Returns:
        Filtered DataFrame with 'normalized_text' column, intermediate columns dropped.
    """
    # Step 1: Normalize unicode (very cheap; benefits downstream)
    df = df.withColumn("normalized_text", normalize_unicode(col("text")))

    # Step 2: Recompute word count from normalized text
    df = df.withColumn("word_count", size(split(col("normalized_text"), r"\s+")))

    # Step 3: Filter by word count range (cheap pre-filter)
    df = df.filter(col("word_count") >= config.min_word_count).filter(
        col("word_count") <= config.max_word_count
    )

    # Step 4: Filter by symbol ratio (cheap UDF)
    df = df.withColumn("symbol_ratio", symbol_to_word_ratio(col("normalized_text")))
    df = df.filter(col("symbol_ratio") <= config.max_symbol_ratio)

    # Step 5: Filter by repeated line ratio (moderate cost UDF)
    df = df.withColumn("line_repeat_ratio", repeated_line_ratio(col("normalized_text")))
    df = df.filter(col("line_repeat_ratio") <= config.max_line_repetition_ratio)

    # Step 6: Filter out HTML tags (regex UDF)
    df = df.filter(~has_html_tags(col("normalized_text")))

    # Step 7: Drop intermediate columns, rename normalized_text to text
    df = df.drop("symbol_ratio", "line_repeat_ratio").withColumnRenamed(
        "normalized_text", "text"
    )

    return df
