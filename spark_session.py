"""
processing/spark_session.py — SparkSession factory with Delta Lake support.

Creates a properly configured SparkSession with:
  • Delta Lake SQL extensions and catalog
  • Adaptive Query Execution (AQE) for runtime optimizations
  • Arrow-backed pandas UDFs for fast Python ↔ JVM data transfer
  • Kryo serializer for smaller shuffle payloads
"""
from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip

from config import SparkConfig


def create_spark_session(config: SparkConfig) -> SparkSession:
    """Build a SparkSession tuned for the data pipeline."""
    builder = (
        SparkSession.builder
        .appName(config.app_name)
        .master(config.master)
        .config("spark.driver.memory", config.driver_memory)
        .config("spark.executor.memory", config.executor_memory)
        # Delta Lake
        .config(
            "spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension",
        )
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        # AQE — runtime query re-optimization
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.shuffle.partitions", "200")
        # Serialization
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        # Arrow for pandas_udf
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    )

    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
