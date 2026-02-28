"""
processing/delta_writer.py — Delta Lake I/O utilities.

Delta Lake vs plain Parquet — why it matters for this pipeline:

  1. ACID transactions   — If a Spark job fails mid-write, the table is
     not corrupted.  Plain Parquet can leave orphan / partial files.
  2. Time travel         — Every write creates a version.  You can query
     any historical snapshot for debugging or regression testing:
       spark.read.format("delta").option("versionAsOf", 5).load(path)
  3. Schema enforcement  — Delta rejects writes that violate the schema
     unless you explicitly opt into evolution.
  4. MERGE (upserts)     — Atomic insert-or-update for incremental crawls
     so re-crawled URLs update rather than duplicate.
  5. OPTIMIZE / VACUUM   — Compact small files and clean up old versions
     without external tooling.
"""
from pyspark.sql import DataFrame, SparkSession
from delta.tables import DeltaTable


def write_delta(
    df: DataFrame,
    path: str,
    mode: str = "append",
    partition_cols: list[str] | None = None,
) -> None:
    """Write *df* to a Delta table at *path*."""
    writer = df.write.format("delta").mode(mode)
    if partition_cols:
        writer = writer.partitionBy(*partition_cols)
    writer.option("overwriteSchema", "true").save(path)


def merge_new_crawl(
    spark: SparkSession,
    new_data: DataFrame,
    delta_path: str,
) -> None:
    """
    Merge fresh crawl data into an existing Delta table.

    Semantics:
      • INSERT URLs that don't exist yet.
      • UPDATE existing URLs only if the new crawl is more recent.

    This is the correct pattern for incremental crawling — you never
    get duplicate rows for the same URL.
    """
    if DeltaTable.isDeltaTable(spark, delta_path):
        delta = DeltaTable.forPath(spark, delta_path)
        (
            delta.alias("old")
            .merge(new_data.alias("new"), "old.url = new.url")
            .whenMatchedUpdateAll(
                condition="new.crawl_timestamp > old.crawl_timestamp"
            )
            .whenNotMatchedInsertAll()
            .execute()
        )
    else:
        write_delta(new_data, delta_path, mode="overwrite", partition_cols=["crawl_date"])


def optimize_table(spark: SparkSession, delta_path: str) -> None:
    """Compact small files and Z-order by domain for query speed."""
    dt = DeltaTable.forPath(spark, delta_path)
    dt.optimize().executeCompaction()
    dt.optimize().executeZOrderBy("domain")
    dt.vacuum(retentionHours=24 * 30)        # keep 30 days of history


def read_version(
    spark: SparkSession,
    delta_path: str,
    *,
    version: int | None = None,
    timestamp: str | None = None,
) -> DataFrame:
    """
    Read a historical snapshot of a Delta table.

    Examples::

        df = read_version(spark, path, version=5)
        df = read_version(spark, path, timestamp="2025-01-15")
    """
    reader = spark.read.format("delta")
    if version is not None:
        reader = reader.option("versionAsOf", version)
    elif timestamp is not None:
        reader = reader.option("timestampAsOf", timestamp)
    return reader.load(delta_path)
