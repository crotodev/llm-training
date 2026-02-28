"""
processing/dedup.py — Three-level deduplication for LLM training data.

Level 1  URL-level   — Bloom filter in the crawler  (Stage 1)
Level 2  Exact       — SHA-256 hash comparison in Spark
Level 3  Near-dup    — MinHash + LSH via datasketch, parallelised across Spark

──────────────────────────────────────────────────────────────────────
MATHEMATICAL BACKGROUND — why MinHash works
──────────────────────────────────────────────────────────────────────

Jaccard similarity between two sets A, B:

    J(A, B) = |A ∩ B| / |A ∪ B|

For text we build sets of word 5-grams ("shingles").  Two documents
with J > 0.8 are "near-duplicates" (slight edits, different headers).

Computing all pairwise Jaccard values is O(n²) — impossible at 1B docs.

MinHash creates a compact *signature* of k integers for each document
such that:

    P(MinHash_i(A) == MinHash_i(B)) = J(A, B)

This is exact — not an approximation.  With k=128 hash functions, you
get a 128-dimensional fingerprint whose element-wise equality rate
*is* the Jaccard similarity.

LSH (Locality-Sensitive Hashing) groups documents with similar
signatures into the same "bucket" via *banding*:

  • Split 128-value signature into  b  bands of  r  rows  (b × r = 128)
  • Two docs become candidates if they match in ALL rows of ANY band.
  • Detection probability:  P = 1 − (1 − s^r)^b   where s = true Jaccard

Tuning guide (all assume 128 permutations):

    bands (b)  rows (r)  ~threshold   character
    ─────────  ────────  ──────────   ──────────────────────────
    16          8         0.80        Balanced (standard for LLM data)
    20          6         0.72        Aggressive — catches more near-dupes
    10         12         0.89        Conservative — fewer false positives

FineWeb and The Pile both use b=16, r=8 (~0.80 threshold).
"""
import logging

import pandas as pd
from datasketch import MinHash
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col, pandas_udf, udf
from pyspark.sql.types import ArrayType, BooleanType, IntegerType

from config import SparkConfig

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────
# Level 2 — Exact deduplication (SHA-256)
# ────────────────────────────────────────────────────────────────────

def exact_dedup(df: DataFrame) -> DataFrame:
    """
    Drop rows whose ``content_hash`` (SHA-256 of full text) is identical.

    Uses Spark's ``dropDuplicates`` which partitions by the hash column
    internally — efficient and distributed.

    Why SHA-256 over MD5/CRC: zero practical collision risk (2^128
    security level), and throughput is not the bottleneck here.
    """
    before = df.count()
    df_deduped = df.orderBy("crawl_timestamp").dropDuplicates(["content_hash"])
    after = df_deduped.count()
    removed = before - after
    pct = (removed / max(before, 1)) * 100
    logger.info(
        "Exact dedup: %s → %s  (removed %s exact duplicates, %.1f%%)",
        f"{before:,}", f"{after:,}", f"{removed:,}", pct,
    )
    return df_deduped


# ────────────────────────────────────────────────────────────────────
# Level 3 — Near-duplicate detection (MinHash + LSH)
# ────────────────────────────────────────────────────────────────────

@pandas_udf(ArrayType(IntegerType()))
def compute_minhash_signature(texts: pd.Series) -> pd.Series:
    """
    Vectorised MinHash computation via ``datasketch``.

    For each document:
      1.  Lowercase and split into words.
      2.  Build set of word 5-grams (shingles).
      3.  Feed shingles into a MinHash with 128 permutations.
      4.  Return the 128-element signature as a list[int].
    """
    num_perm = 128
    results: list[list[int]] = []

    for text in texts:
        if not text:
            results.append([0] * num_perm)
            continue

        mh = MinHash(num_perm=num_perm)
        words = text.lower().split()

        # 5-word shingles
        for i in range(max(len(words) - 4, 1)):
            shingle = " ".join(words[i : i + 5])
            mh.update(shingle.encode("utf-8"))

        results.append(mh.hashvalues.astype(int).tolist())

    return pd.Series(results)


def near_dedup_minhash(
    df: DataFrame,
    spark: SparkSession,
    num_bands: int = 16,
    rows_per_band: int = 8,
) -> DataFrame:
    """
    Near-duplicate removal using MinHash + LSH banding.

    Algorithm:
      1.  Compute MinHash signature for every document (pandas_udf).
      2.  For each of the ``num_bands`` bands, compute a hash from the
          band's ``rows_per_band`` values.
      3.  Group by band hash — documents sharing a bucket in *any*
          band are candidate duplicates.
      4.  Within each candidate group, keep the first document and
          mark the rest as duplicates.

    Steps 2–3 are standard Spark groupBy operations, so they scale
    to any data size.

    Limitation of this implementation:
      Candidate group IDs are collected to the driver.  For datasets
      beyond ~100 M documents, use a join-based approach instead
      (or the ``text-dedup`` library which has optimised Spark impls).
    """
    num_perm = num_bands * rows_per_band
    logger.info(
        "Computing MinHash signatures (%d permutations) …", num_perm,
    )
    df = df.withColumn("_mh_sig", compute_minhash_signature(col("text")))
    df = df.withColumn("_doc_id", F.monotonically_increasing_id())

    logger.info("Running LSH — %d bands × %d rows …", num_bands, rows_per_band)
    duplicate_ids: set[int] = set()

    for band in range(num_bands):
        start = band * rows_per_band
        end = start + rows_per_band

        # Build a single string from this band's hash values, then SHA-256 it
        band_elements = [
            F.element_at(col("_mh_sig"), i + 1).cast("string")
            for i in range(start, end)
        ]
        df_band = df.withColumn(
            "_band_hash",
            F.sha2(F.concat_ws("-", *band_elements), 256),
        )

        # Find groups where >1 doc shares the same band hash
        groups = (
            df_band.groupBy("_band_hash")
            .agg(
                F.collect_list("_doc_id").alias("_ids"),
                F.count("*").alias("_n"),
            )
            .filter(col("_n") > 1)
            .select("_ids")
            .collect()
        )

        for row in groups:
            ids = sorted(row["_ids"])
            for dup in ids[1:]:             # keep first, mark rest
                duplicate_ids.add(dup)

    logger.info("Found %s near-duplicate documents", f"{len(duplicate_ids):,}")

    # Remove duplicates
    if duplicate_ids:
        bc_dups = spark.sparkContext.broadcast(duplicate_ids)

        @udf(BooleanType())
        def _is_dup(doc_id: int) -> bool:
            return doc_id in bc_dups.value

        df = df.filter(~_is_dup(col("_doc_id")))

    df = df.drop("_mh_sig", "_doc_id")
    return df


# ────────────────────────────────────────────────────────────────────
# Pipeline entry point
# ────────────────────────────────────────────────────────────────────

def run_deduplication(spark: SparkSession, config: SparkConfig) -> None:
    """Execute exact + near-duplicate removal end to end."""
    logger.info("Reading cleaned data from %s …", config.delta_cleaned_path)
    df = spark.read.format("delta").load(config.delta_cleaned_path)
    initial = df.count()
    logger.info("Input records: %s", f"{initial:,}")

    # Exact
    df = exact_dedup(df)

    # Near-duplicate
    bands = config.lsh_num_bands
    rows = config.minhash_num_perm // bands
    df = near_dedup_minhash(df, spark, num_bands=bands, rows_per_band=rows)

    final = df.count()
    logger.info(
        "Writing %s deduplicated records to %s …",
        f"{final:,}", config.delta_deduped_path,
    )
    (
        df.write.format("delta")
        .mode("overwrite")
        .partitionBy(*config.delta_partition_columns)
        .save(config.delta_deduped_path)
    )

    logger.info(
        "Dedup complete — %s → %s (removed %s, retained %.1f%%)",
        f"{initial:,}",
        f"{final:,}",
        f"{initial - final:,}",
        final / max(initial, 1) * 100,
    )
