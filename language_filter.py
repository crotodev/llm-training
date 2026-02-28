"""
processing/language_filter.py — Language detection via fasttext in Spark.

Why fasttext over alternatives:
  • 0.3 ms / document  (langdetect is 10–50× slower)
  • 99 %+ accuracy on docs > 50 words
  • 176 languages, 917 KB compressed model

Architecture note:
  The model is loaded **once per Python worker process** by caching it
  on the ``pandas_udf`` function object.  This avoids re-loading the
  917 KB model for every partition (let alone every row).

  We broadcast the model *path* (not the model itself) so every
  executor knows where to find the file on the local filesystem.
  In a cluster deployment, pre-distribute ``lid.176.ftz`` via
  ``spark.sparkContext.addFile()`` or bake it into the container image.
"""
import os
import urllib.request

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, pandas_udf

from config import SparkConfig

FASTTEXT_MODEL_URL = (
    "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
)


def ensure_fasttext_model(model_path: str) -> None:
    """Download the fasttext language-ID model if it is not already present."""
    if not os.path.exists(model_path):
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        print(f"Downloading fasttext LID model → {model_path} …")
        urllib.request.urlretrieve(FASTTEXT_MODEL_URL, model_path)
        print("Download complete.")


def add_language_detection(
    df: DataFrame,
    spark: SparkSession,
    config: SparkConfig,
) -> DataFrame:
    """
    Add ``detected_language`` and ``language_confidence`` columns,
    then filter to the target language above the confidence threshold.

    Uses a ``pandas_udf`` for vectorised (batch) execution, which is
    dramatically faster than a row-level ``@udf`` because:
      1. One Python ↔ JVM serialisation per batch (not per row).
      2. Apache Arrow zero-copy data transfer.
      3. The fasttext model is loaded once per worker, not per row.
    """
    model_path = config.fasttext_model_path
    ensure_fasttext_model(model_path)
    bc_path = spark.sparkContext.broadcast(model_path)

    @pandas_udf("struct<lang:string, confidence:float>")
    def detect_language_batch(texts: pd.Series) -> pd.DataFrame:
        import fasttext  # imported inside the UDF — executors may not have it at module level

        # Per-worker model cache
        if not hasattr(detect_language_batch, "_model"):
            fasttext.FastText.eprint = lambda x: None  # suppress deprecation warning
            detect_language_batch._model = fasttext.load_model(bc_path.value)
        model = detect_language_batch._model

        results: list[dict] = []
        for text in texts:
            if not text or len(text.strip()) < 20:
                results.append({"lang": "unknown", "confidence": 0.0})
                continue
            cleaned = text.replace("\n", " ")[:500]  # first 500 chars is enough
            try:
                preds = model.predict(cleaned, k=1)
                lang = preds[0][0].replace("__label__", "")
                conf = float(preds[1][0])
                results.append({"lang": lang, "confidence": conf})
            except Exception:
                results.append({"lang": "unknown", "confidence": 0.0})
        return pd.DataFrame(results)

    # Apply the UDF
    df = df.withColumn("_lr", detect_language_batch(col("text")))
    df = (
        df.withColumn("detected_language", col("_lr.lang"))
        .withColumn("language_confidence", col("_lr.confidence"))
        .drop("_lr")
    )

    # Filter
    filtered = df.filter(
        (col("detected_language") == config.target_language)
        & (col("language_confidence") >= config.language_confidence_threshold)
    )
    return filtered
