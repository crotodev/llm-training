"""
Near-duplicate and exact-duplicate document detection via MinHash/LSH.

This module implements deduplication for an LLM pre-training corpus using
two complementary techniques:

1. **Exact deduplication** — SHA-256 content hashing. Two documents with
   identical text will share the same hash. This is O(n) and catches
   verbatim copies (mirrors, scraper overlap).

2. **Near-duplicate detection via MinHash + LSH** — catches paraphrases,
   boilerplate-wrapped duplicates, and minor edits.

Mathematical Background
-----------------------

**Jaccard Similarity**

For two sets A and B (e.g., sets of word n-gram shingles):

    J(A, B) = |A ∩ B| / |A ∪ B|

J = 1.0 means identical shingle sets; J = 0.0 means no overlap.

**Why MinHash Approximates Jaccard**

A MinHash function h maps a set to its minimum element under a random
permutation. The probability that two sets share the same minhash equals
their Jaccard similarity:

    P(h(A) = h(B)) = J(A, B)

By using k independent hash functions (num_perm=128), we build a
signature vector of length k.  The fraction of positions where two
signatures agree estimates J(A, B) with standard error ≈ 1/√k ≈ 0.088
for k=128.

**LSH Banding Technique**

Computing all-pairs similarity is O(n²).  Locality-Sensitive Hashing
reduces this to near-linear by only comparing documents that hash to the
same bucket in at least one band.

The signature of length k is divided into b bands of r rows each
(k = b × r).  Two documents become candidates if they agree on ALL r
rows in ANY band.  The probability of becoming a candidate given true
Jaccard similarity s is:

    P(candidate) = 1 - (1 - s^r)^b

This creates an S-curve that acts as a threshold filter:

    ┌────────────────────────────────────────────────────────────────┐
    │  b (bands) │ r (rows) │ Approx threshold │ P(0.5) │ P(0.8)  │
    │────────────│──────────│──────────────────│────────│─────────│
    │     16     │    8     │      0.80        │ 0.0002 │  0.48   │
    │     32     │    4     │      0.63        │ 0.013  │  0.85   │
    │     64     │    2     │      0.50        │ 0.14   │  0.99   │
    │      8     │   16     │      0.91        │ ~0     │  0.06   │
    │     25     │    5     │      0.71        │ 0.002  │  0.73   │
    │     20     │    6     │      0.76        │ 0.0003 │  0.56   │
    └────────────────────────────────────────────────────────────────┘

For our pipeline (b=16, r=8, k=128): threshold ≈ 0.80 Jaccard.
Documents with J ≥ 0.80 have ~48% chance of being caught per-band,
and ~99.97% chance across all 16 bands.  Documents with J < 0.5 are
virtually never flagged.

**Known Limitation**

The LSH banding step (step c) collects candidate groups to the driver
node.  For corpora exceeding ~100M documents, this may OOM the driver.
For larger scale, use a join-based approach (self-join on band hashes)
or the ``text-dedup`` library which implements distributed LSH.

Requires: pip install datasketch pyspark delta-spark
"""

import logging
from typing import Optional

import pandas as pd
from datasketch import MinHash
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    array,
    col,
    collect_list,
    concat_ws,
    monotonically_increasing_id,
    pandas_udf,
    sha2,
    size,
    slice,
    udf,
)
from pyspark.sql.types import ArrayType, IntegerType, LongType, StringType

from config import SparkConfig
from processing.delta_writer import write_delta
from processing.spark_session import create_spark_session

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exact deduplication
# ---------------------------------------------------------------------------


def exact_dedup(df: DataFrame) -> DataFrame:
    """
    Remove exact-duplicate documents by SHA-256 content hash.

    Adds a content_hash column (if not present), deduplicates by
    dropDuplicates on the hash, then drops the helper column.

    Args:
        df: Input DataFrame with a 'text' column.

    Returns:
        DataFrame with exact duplicates removed.
    """
    if "content_hash" not in df.columns:
        df = df.withColumn("content_hash", sha2(col("text"), 256))

    deduped = df.dropDuplicates(["content_hash"])
    return deduped


# ---------------------------------------------------------------------------
# MinHash signature computation (pandas_udf for vectorised execution)
# ---------------------------------------------------------------------------


def make_minhash_udf(num_perm: int = 128, shingle_size: int = 5):
    """
    Create a pandas_udf that computes MinHash signatures.

    The UDF is vectorised: it processes a batch of texts via Arrow for
    zero-copy transfer between JVM and Python.  The datasketch MinHash
    objects are created per-row (they are lightweight).

    Args:
        num_perm: Number of hash permutations (signature length).
        shingle_size: Word n-gram size for shingling.

    Returns:
        A pandas_udf accepting a string Series and returning Array[Int].
    """

    @pandas_udf(ArrayType(IntegerType()))
    def compute_minhash_signature(texts: pd.Series) -> pd.Series:
        """
        Compute MinHash signature for each text document.

        Tokenises text into word shingles, hashes each shingle into a
        MinHash object, and returns the signature as a list of ints.

        Args:
            texts: Pandas Series of document texts.

        Returns:
            Series of integer arrays (length = num_perm).
        """
        results = []
        for text in texts:
            if not text or len(text.strip()) == 0:
                # Empty → zero signature (will not match anything useful)
                results.append([0] * num_perm)
                continue

            # Tokenise into word shingles
            tokens = text.split()
            shingles = set()
            for i in range(len(tokens) - shingle_size + 1):
                shingles.add(" ".join(tokens[i : i + shingle_size]))

            if not shingles:
                results.append([0] * num_perm)
                continue

            # Build MinHash from shingles
            mh = MinHash(num_perm=num_perm)
            for s in shingles:
                mh.update(s.encode("utf-8"))

            # Convert numpy int64 → python int for Spark compatibility
            results.append([int(v) for v in mh.hashvalues])

        return pd.Series(results)

    return compute_minhash_signature


# ---------------------------------------------------------------------------
# Near-duplicate detection via MinHash + LSH banding
# ---------------------------------------------------------------------------


def near_dedup_minhash(
    df: DataFrame,
    spark: SparkSession,
    num_perm: int = 128,
    shingle_size: int = 5,
    num_bands: int = 16,
    rows_per_band: int = 8,
) -> DataFrame:
    """
    Remove near-duplicate documents using MinHash + LSH banding.

    Algorithm:
        a) Assign unique _doc_id to each row.
        b) Compute MinHash signature (Array[Int], length=num_perm).
        c) For each band i (0..num_bands-1):
           - Extract rows [i*r .. (i+1)*r-1] from signature array.
           - Hash the band slice with SHA-256 → band_hash.
           - Group by band_hash, collect doc_ids per group.
           - In groups with >1 doc, keep first ID, mark rest as duplicates.
        d) Broadcast duplicate IDs, filter them out.

    Known limitation: Step (c) collects candidate groups to the driver.
    For corpora exceeding ~100M documents, consider a self-join approach
    or the ``text-dedup`` library for fully distributed LSH.

    Args:
        df: Input DataFrame with 'text' column.
        spark: SparkSession (for broadcast).
        num_perm: MinHash permutation count (default 128).
        shingle_size: Word n-gram size (default 5).
        num_bands: Number of LSH bands (default 16).
        rows_per_band: Rows per band (default 8). Must satisfy
                      num_bands * rows_per_band == num_perm.

    Returns:
        DataFrame with near-duplicates removed.
    """
    assert num_bands * rows_per_band == num_perm, (
        f"num_bands({num_bands}) * rows_per_band({rows_per_band}) "
        f"must equal num_perm({num_perm})"
    )

    logger.info(
        f"Starting MinHash near-dedup: num_perm={num_perm}, "
        f"bands={num_bands}, rows={rows_per_band}"
    )

    # (a) Assign unique doc IDs
    df = df.withColumn("_doc_id", monotonically_increasing_id())

    # (b) Compute MinHash signatures
    minhash_udf = make_minhash_udf(num_perm=num_perm, shingle_size=shingle_size)
    df = df.withColumn("_minhash_sig", minhash_udf(col("text")))

    # Cache since we iterate over bands
    df.cache()
    total_docs = df.count()
    logger.info(f"Computing LSH bands for {total_docs} documents")

    # (c) LSH banding: find duplicate candidates
    duplicate_ids = set()

    for band_idx in range(num_bands):
        start = band_idx * rows_per_band + 1  # Spark slice is 1-indexed
        band_length = rows_per_band

        # Extract band slice and hash it
        band_df = df.select(
            col("_doc_id"),
            sha2(
                concat_ws(
                    "|",
                    *[
                        col("_minhash_sig")[band_idx * rows_per_band + j]
                        for j in range(rows_per_band)
                    ],
                ),
                256,
            ).alias("_band_hash"),
        )

        # Group by band hash, collect doc IDs
        groups = (
            band_df.groupBy("_band_hash")
            .agg(collect_list("_doc_id").alias("doc_ids"))
            .filter(size(col("doc_ids")) > 1)
            .select("doc_ids")
            .collect()
        )

        # Mark all but first in each group as duplicates
        for row in groups:
            doc_ids = sorted(row["doc_ids"])
            # Keep the first (smallest ID), mark rest as duplicates
            for dup_id in doc_ids[1:]:
                duplicate_ids.add(dup_id)

    logger.info(
        f"LSH found {len(duplicate_ids)} duplicate documents "
        f"({100.0 * len(duplicate_ids) / max(total_docs, 1):.1f}%)"
    )

    # (d) Broadcast duplicate IDs and filter
    dup_broadcast = spark.sparkContext.broadcast(duplicate_ids)

    @udf(returnType=LongType())
    def is_not_duplicate(doc_id: int) -> Optional[int]:
        """Return doc_id if not a duplicate, else None."""
        if doc_id in dup_broadcast.value:
            return None
        return doc_id

    # (e) Filter out duplicates
    result_df = df.filter(
        ~col("_doc_id").isin(*duplicate_ids)
        if len(duplicate_ids) > 0
        else col("_doc_id").isNotNull()
    )

    # (f) Drop temporary columns
    result_df = result_df.drop("_doc_id", "_minhash_sig")

    # Unpersist cached DataFrame
    df.unpersist()

    return result_df


# ---------------------------------------------------------------------------
# Full deduplication pipeline
# ---------------------------------------------------------------------------


def run_deduplication(spark: SparkSession, config: SparkConfig) -> dict:
    """
    Run full deduplication pipeline: exact dedup → near dedup → Delta write.

    Reads from delta_cleaned_path, applies exact and near-duplicate removal,
    writes to delta_deduped_path.

    Args:
        spark: SparkSession.
        config: SparkConfig with dedup and path settings.

    Returns:
        Dict with counts: {input, after_exact, after_near, written}.
    """
    stats = {
        "input": 0,
        "after_exact": 0,
        "after_near": 0,
        "written": 0,
    }

    # Read cleaned data from Delta
    logger.info(f"Reading cleaned data from {config.delta_cleaned_path}")
    df = spark.read.format("delta").load(config.delta_cleaned_path)
    stats["input"] = df.count()
    logger.info(f"Input documents: {stats['input']}")

    # Step 1: Exact deduplication
    df = exact_dedup(df)
    stats["after_exact"] = df.count()
    pct = 100.0 * stats["after_exact"] / max(stats["input"], 1)
    logger.info(
        f"After exact dedup: {stats['after_exact']} documents " f"({pct:.1f}% retained)"
    )

    # Step 2: Near-duplicate detection via MinHash + LSH
    df = near_dedup_minhash(
        df,
        spark,
        num_perm=config.minhash_num_perm,
        shingle_size=config.minhash_shingle_size,
        num_bands=config.lsh_num_bands,
        rows_per_band=config.minhash_num_perm // config.lsh_num_bands,
    )
    stats["after_near"] = df.count()
    pct = 100.0 * stats["after_near"] / max(stats["after_exact"], 1)
    logger.info(
        f"After near dedup: {stats['after_near']} documents " f"({pct:.1f}% retained)"
    )

    # Step 3: Write to Delta Lake
    stats["written"] = write_delta(
        df,
        config.delta_deduped_path,
        partition_columns=config.delta_partition_columns,
        mode="overwrite",
    )
    logger.info(
        f"Wrote {stats['written']} deduplicated documents to "
        f"{config.delta_deduped_path}"
    )

    # Log overall summary
    overall_pct = 100.0 * stats["written"] / max(stats["input"], 1)
    logger.info(
        f"Deduplication complete. Overall retention: "
        f"{stats['written']}/{stats['input']} ({overall_pct:.1f}%)"
    )

    return stats
