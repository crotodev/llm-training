"""
Delta Lake writer for persisting processed data with ACID guarantees.

Handles partitioned writes to Delta Lake with deduplication support.

Requires: pyspark, delta-spark
"""

from pyspark.sql import DataFrame


def write_delta(
    df: DataFrame,
    delta_path: str,
    partition_columns: list[str],
    mode: str = "append",
) -> int:
    """
    Write DataFrame to Delta Lake with partitioning and mode control.

    Args:
        df: DataFrame to write.
        delta_path: Path to Delta Lake table.
        partition_columns: Columns to partition by (e.g., ["crawl_date"]).
        mode: Write mode (default "append"). Use "overwrite" to replace.

    Returns:
        Count of rows written.
    """
    row_count = df.count()

    df.write.format("delta").mode(mode).partitionBy(*partition_columns).save(delta_path)

    return row_count
