"""
packaging/hf_dataset.py — Convert the deduplicated Delta table to
a Hugging Face ``DatasetDict`` with train / validation splits.

This is the last mile:
  1. Read from Delta Lake.
  2. Select only training-relevant columns (drop internal metadata).
  3. Write as Parquet (which HF datasets reads natively).
  4. Load with ``datasets.Dataset.from_parquet()`` for validation.
  5. Create train / validation split.
  6. Optionally push to the Hugging Face Hub.
"""
import logging

from datasets import Dataset, DatasetDict
from pyspark.sql import SparkSession

from config import SparkConfig

logger = logging.getLogger(__name__)


def package_dataset(
    spark: SparkSession,
    config: SparkConfig,
    push_to_hub: bool = False,
    hub_repo: str | None = None,
) -> DatasetDict:
    """Build the final HF dataset from the deduplicated Delta table."""

    delta_path = config.delta_deduped_path
    output_path = config.final_output_path

    logger.info("Reading deduplicated data from %s …", delta_path)
    df = spark.read.format("delta").load(delta_path)

    # Select training-relevant columns only
    df_train = df.select(
        "text",
        "url",
        "domain",
        "title",
        "crawl_date",
        "word_count",
        "detected_language",
        "content_hash",
    )

    total = df_train.count()
    logger.info("Records: %s", f"{total:,}")

    # ── Write as Parquet ────────────────────────────────────────────
    parquet_path = f"{output_path}/parquet"
    logger.info("Writing Parquet → %s …", parquet_path)
    df_train.repartition(max(total // 500_000, 1)).write.mode("overwrite").parquet(
        parquet_path
    )

    # ── Load with HF datasets ──────────────────────────────────────
    logger.info("Loading with Hugging Face datasets …")
    hf = Dataset.from_parquet(f"{parquet_path}/*.parquet")
    logger.info("HF Dataset: %s", hf)

    total_words = sum(hf["word_count"])
    est_tokens = int(total_words * 1.3)       # rough BPE ratio for English
    logger.info("Total words: %s  |  Estimated tokens: %s", f"{total_words:,}", f"{est_tokens:,}")

    # ── Train / validation split ────────────────────────────────────
    split = hf.train_test_split(test_size=0.01, seed=42)
    ds = DatasetDict({"train": split["train"], "validation": split["test"]})

    hf_path = f"{output_path}/hf_dataset"
    logger.info("Saving DatasetDict → %s …", hf_path)
    ds.save_to_disk(hf_path)

    if push_to_hub and hub_repo:
        logger.info("Pushing to Hub: %s …", hub_repo)
        ds.push_to_hub(hub_repo, private=True)

    logger.info(
        "Packaging complete — train: %s  val: %s",
        f"{ds['train'].num_rows:,}",
        f"{ds['validation'].num_rows:,}",
    )
    return ds
