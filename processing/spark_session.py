"""
Factory function for creating Delta Lake-enabled PySpark SparkSession.

Configures SparkSession with:
- Delta Lake extensions and catalog
- Adaptive Query Execution (AQE)
- Kryo serialization
- Arrow for pandas UDFs
- Optimized shuffle/coalesce settings

Requires: pip install pyspark delta-spark
"""

from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip

from config import SparkConfig


def create_spark_session(config: SparkConfig) -> SparkSession:
    """
    Create a PySpark SparkSession with Delta Lake support.

    Configures session with optimizations for batch processing:
    - Delta Lake ACID transactions
    - Adaptive Query Execution (AQE) for dynamic optimization
    - Kryo serialization for efficiency
    - Arrow for fast pandas interop

    Args:
        config: SparkConfig with app_name, master, memory settings.

    Returns:
        Configured SparkSession ready for use.
    """
    builder = (
        SparkSession.builder.appName(config.app_name)
        .master(config.master)
        .config("spark.driver.memory", config.driver_memory)
        .config("spark.executor.memory", config.executor_memory)
        # Delta Lake extensions
        .config(
            "spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension",
        )
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        # Adaptive Query Execution
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        # Shuffle and serialization
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        # Arrow for pandas UDFs
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        # Logging
        .config("spark.sql.session.timeZone", "UTC")
    )

    # Inject Delta Lake JARs via configure_spark_with_delta_pip
    builder = configure_spark_with_delta_pip(builder)

    session = builder.getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    return session
