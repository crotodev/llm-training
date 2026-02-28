"""
Shared test fixtures for the LLM pre-training pipeline tests.

Provides a session-scoped SparkSession for Spark-based tests.
"""

import os
import sys

import pytest

# Add project root to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="session")
def spark():
    """
    Session-scoped SparkSession fixture.

    Creates a lightweight local SparkSession for testing.
    Shared across all tests in the session to avoid repeated JVM startup.
    Stopped automatically after all tests complete.
    """
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.appName("test-pipeline")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )

    session.sparkContext.setLogLevel("ERROR")

    yield session

    session.stop()
