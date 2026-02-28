"""
Language detection using fastText wrapped in PySpark pandas_udf.

Detects document language and filters to target language with confidence threshold.

Key design: Uses pandas_udf for vectorized execution (10-100x faster than @udf)
with per-worker model caching and file path broadcasting.

Requires: pip install fasttext-wheel
"""

import os
import urllib.request
import warnings
from typing import Iterator

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, pandas_udf
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from config import SparkConfig


def ensure_fasttext_model(model_path: str) -> str:
    """
    Ensure fastText language ID model exists locally.

    Downloads lid.176.ftz from Facebook CDN if not present.

    Args:
        model_path: Local path where model should be stored.

    Returns:
        Path to model file (verified to exist).

    Raises:
        RuntimeError: If download fails.
    """
    if os.path.exists(model_path):
        return model_path

    # Create directory if needed
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)

    # Download from Facebook's CDN
    model_url = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
    try:
        print(f"Downloading fastText model to {model_path}...")
        urllib.request.urlretrieve(model_url, model_path)
        print(
            f"Download complete. Model size: {os.path.getsize(model_path) / 1e6:.1f} MB"
        )
        return model_path
    except Exception as e:
        raise RuntimeError(f"Failed to download fastText model: {e}")


def make_language_detector(
    model_path_broadcast,
):
    """
    Create a pandas_udf for language detection.

    Uses closure over broadcast model path. Model is loaded once per worker
    and cached on function object.

    Args:
        model_path_broadcast: Broadcast variable containing model path.

    Returns:
        Pandas UDF function.
    """

    @pandas_udf(
        StructType(
            [
                StructField("language", StringType()),
                StructField("confidence", DoubleType()),
            ]
        )
    )
    def detect_language(texts: pd.Series) -> pd.DataFrame:
        """
        Detect language for a batch of texts (vectorized).

        Args:
            texts: Pandas Series of strings.

        Returns:
            DataFrame with columns: language, confidence.
        """
        # Load model once per worker (cached on function object)
        if not hasattr(detect_language, "_model"):
            import fasttext

            # Suppress fasttext deprecation warnings
            warnings.filterwarnings("ignore", category=UserWarning)
            warnings.filterwarnings("ignore", category=DeprecationWarning)

            model_path = model_path_broadcast.value
            detect_language._model = fasttext.load_model(model_path)

        model = detect_language._model

        results = []
        for text in texts:
            # Skip very short texts (insufficient signal)
            if not text or len(text) < 20:
                results.append({"language": "unknown", "confidence": 0.0})
                continue

            # Use only first 500 chars for speed
            text_sample = text[:500]

            # Replace newlines with spaces for fasttext
            text_sample = text_sample.replace("\n", " ")

            try:
                # Predict returns ((label,), (confidence,))
                predictions = model.predict(text_sample, k=1)
                label = predictions[0][0]  # e.g., "__label__en"
                confidence = float(predictions[1][0])  # e.g., 0.95

                # Extract language code from label (remove __label__ prefix)
                language = label.replace("__label__", "")

                results.append({"language": language, "confidence": confidence})
            except Exception as e:
                # Fallback on prediction error
                results.append({"language": "unknown", "confidence": 0.0})

        return pd.DataFrame(results)

    return detect_language


def add_language_detection(
    df: DataFrame, spark: SparkSession, config: SparkConfig
) -> DataFrame:
    """
    Add language detection and filter to target language.

    Applies pandas_udf for language detection, extracts language and confidence
    into columns, and filters to target language with confidence threshold.

    Args:
        df: Input DataFrame with 'text' column.
        spark: SparkSession for broadcast.
        config: SparkConfig with language settings.

    Returns:
        Filtered DataFrame with detected_language and language_confidence columns.
    """
    # Ensure model exists locally
    model_path = ensure_fasttext_model(config.fasttext_model_path)

    # Broadcast model path to all workers
    model_path_broadcast = spark.sparkContext.broadcast(model_path)

    # Create language detector pandas_udf
    detect_language_udf = make_language_detector(model_path_broadcast)

    # Apply language detection
    df = (
        df.withColumn("lang_detection", detect_language_udf(col("text")))
        .select(
            "*",
            col("lang_detection.language").alias("detected_language"),
            col("lang_detection.confidence").alias("language_confidence"),
        )
        .drop("lang_detection")
    )

    # Filter to target language with confidence threshold
    df = df.filter(
        (col("detected_language") == config.target_language)
        & (col("language_confidence") >= config.language_confidence_threshold)
    )

    return df
