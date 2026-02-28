"""
Convert final Delta Lake table to Hugging Face DatasetDict.

Packages the deduplicated, quality-filtered corpus into Hugging Face
datasets format for easy distribution and training. Supports push to
Hugging Face Hub for sharing.

Requires: pip install datasets huggingface-hub pyspark delta-spark
"""

import logging
import os
from typing import Optional

from datasets import Dataset, DatasetDict, load_dataset
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum

from config import SparkConfig

logger = logging.getLogger(__name__)


def package_dataset(
    spark: SparkSession,
    config: SparkConfig,
    push_to_hub: bool = False,
    hub_repo: Optional[str] = None,
) -> DatasetDict:
    """
    Package final deduplicated corpus as Hugging Face DatasetDict.

    Reads from Delta Lake, selects relevant columns, repartitions for
    efficient storage, converts to Parquet, loads as datasets.Dataset,
    computes statistics, creates train/validation split, and optionally
    pushes to Hugging Face Hub.

    Args:
        spark: SparkSession instance.
        config: SparkConfig with delta_deduped_path and final_output_path.
        push_to_hub: If True, push to Hugging Face Hub (requires HF auth).
        hub_repo: Hub repository name (e.g., "username/dataset-name").
                 Required if push_to_hub=True. Creates private repo.

    Returns:
        DatasetDict with 'train' and 'validation' splits.
    """
    logger.info("Starting dataset packaging")

    # Step 1: Read deduplicated Delta table
    logger.info(f"Reading deduplicated data from {config.delta_deduped_path}")
    df = spark.read.format("delta").load(config.delta_deduped_path)

    initial_count = df.count()
    logger.info(f"Loaded {initial_count} deduplicated documents")

    # Step 2: Select relevant columns for final dataset
    selected_columns = [
        "text",
        "url",
        "domain",
        "title",
        "crawl_date",
        "word_count",
        "detected_language",
        "content_hash",
    ]

    # Only select columns that exist in DataFrame
    available_columns = [c for c in selected_columns if c in df.columns]
    if len(available_columns) < len(selected_columns):
        missing = set(selected_columns) - set(available_columns)
        logger.warning(
            f"Missing columns: {missing}. Using available: {available_columns}"
        )

    df = df.select(*available_columns)

    # Step 3: Repartition to reasonable file count (aim for ~256MB per file)
    # Estimate: 1 partition per 50K documents
    num_partitions = max(1, initial_count // 50_000)
    df = df.repartition(num_partitions)

    logger.info(f"Repartitioned to {num_partitions} partitions")

    # Create output directory
    parquet_path = os.path.join(config.final_output_path, "parquet")
    os.makedirs(parquet_path, exist_ok=True)

    # Write as Parquet
    logger.info(f"Writing Parquet files to {parquet_path}")
    df.write.mode("overwrite").parquet(parquet_path)

    # Compute statistics before closing Spark
    total_words = df.agg(spark_sum("word_count").alias("total_words")).collect()[0][
        "total_words"
    ]
    logger.info(f"Total words in corpus: {total_words:,}")

    # Estimate tokens (English BPE typically: 1 word ≈ 1.3 tokens)
    estimated_tokens = int(total_words * 1.3)
    logger.info(f"Estimated tokens (words × 1.3): {estimated_tokens:,}")

    # Step 4: Load with datasets library
    logger.info("Loading Parquet files into datasets.Dataset")
    dataset = load_dataset(
        "parquet", data_files=f"{parquet_path}/*.parquet", split="train"
    )

    logger.info(f"Dataset loaded: {len(dataset)} examples")

    # Step 5: Train/validation split (1% validation, seed=42)
    logger.info("Creating train/validation split (99% train, 1% validation)")
    dataset_dict = dataset.train_test_split(test_size=0.01, seed=42)

    # Rename 'test' to 'validation'
    dataset_dict = DatasetDict(
        {
            "train": dataset_dict["train"],
            "validation": dataset_dict["test"],
        }
    )

    logger.info(
        f"Split sizes - Train: {len(dataset_dict['train']):,}, "
        f"Validation: {len(dataset_dict['validation']):,}"
    )

    # Step 6: Save to disk
    output_dir = os.path.join(config.final_output_path, "hf_dataset")
    logger.info(f"Saving DatasetDict to {output_dir}")
    dataset_dict.save_to_disk(output_dir)

    # Step 7: Optionally push to Hugging Face Hub
    if push_to_hub:
        if not hub_repo:
            raise ValueError("hub_repo must be provided when push_to_hub=True")

        logger.info(f"Pushing dataset to Hugging Face Hub: {hub_repo} (private)")
        try:
            dataset_dict.push_to_hub(
                hub_repo,
                private=True,
                commit_message="Upload LLM pre-training corpus",
            )
            logger.info(f"Successfully pushed to {hub_repo}")
        except Exception as e:
            logger.error(f"Failed to push to Hub: {e}", exc_info=True)
            raise

    # Log final summary
    logger.info(
        f"Dataset packaging complete:\n"
        f"  Total documents: {len(dataset):,}\n"
        f"  Train split: {len(dataset_dict['train']):,}\n"
        f"  Validation split: {len(dataset_dict['validation']):,}\n"
        f"  Total words: {total_words:,}\n"
        f"  Estimated tokens: {estimated_tokens:,}\n"
        f"  Output directory: {output_dir}"
    )

    return dataset_dict
