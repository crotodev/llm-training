#!/usr/bin/env python3
"""
run_pipeline.py — CLI entry point for the full LLM data pipeline.

Usage examples:

    # Full pipeline from scratch
    python run_pipeline.py --seed-urls-file seeds.txt --max-pages 50000

    # Skip crawl, just reprocess existing JSONL
    python run_pipeline.py --skip-crawl

    # Only dedup + validate + package (after prior stages completed)
    python run_pipeline.py --skip-crawl --skip-processing

    # Only validate + package
    python run_pipeline.py --skip-crawl --skip-processing --skip-dedup

Each stage writes to disk (JSONL / Delta Lake), so stages can be re-run
independently after a failure without repeating earlier work.
"""
import argparse
import asyncio
import logging
import time
from datetime import datetime

from config import PipelineConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


# ────────────────────────────────────────────────────────────────────
# W&B helper
# ────────────────────────────────────────────────────────────────────

def _wandb_log(stage: str, metrics: dict, config: PipelineConfig) -> None:
    if not config.wandb_enabled:
        return
    try:
        import wandb

        if wandb.run is None:
            wandb.init(
                project=config.wandb_project,
                name=f"pipeline-{datetime.now():%Y%m%d-%H%M%S}",
                config={
                    "min_word_count": config.spark.min_word_count,
                    "target_language": config.spark.target_language,
                    "minhash_num_perm": config.spark.minhash_num_perm,
                    "lsh_threshold": config.spark.lsh_threshold,
                },
            )
        wandb.log({f"{stage}/{k}": v for k, v in metrics.items()})
    except ImportError:
        logger.warning("wandb not installed — skipping tracking")


# ────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────

def run(
    seed_urls: list[str],
    config: PipelineConfig | None = None,
    max_pages: int = 10_000,
    skip_crawl: bool = False,
    skip_processing: bool = False,
    skip_dedup: bool = False,
) -> None:
    config = config or PipelineConfig()
    t0 = time.time()

    logger.info("╔══════════════════════════════════════════════════════════╗")
    logger.info("║        LLM DATA PIPELINE — FULL EXECUTION              ║")
    logger.info("╚══════════════════════════════════════════════════════════╝")

    # ── Stage 1: Crawl ──────────────────────────────────────────────
    if not skip_crawl:
        logger.info("━" * 60)
        logger.info("STAGE 1 / 5 — Web Crawling")
        logger.info("━" * 60)
        from crawler.runner import run_crawler

        stats = asyncio.run(run_crawler(config.crawler, seed_urls, max_pages=max_pages))
        _wandb_log("crawl", stats, config)
    else:
        logger.info("[skip] Stage 1: Crawl")

    # ── Stage 2: PySpark Processing ─────────────────────────────────
    if not skip_processing:
        logger.info("━" * 60)
        logger.info("STAGE 2 / 5 — PySpark Processing")
        logger.info("━" * 60)
        from processing.spark_pipeline import run_processing

        counts = run_processing(config.spark)
        _wandb_log("processing", counts, config)
    else:
        logger.info("[skip] Stage 2: Processing")

    # ── Stage 3: Deduplication ──────────────────────────────────────
    if not skip_dedup:
        logger.info("━" * 60)
        logger.info("STAGE 3 / 5 — Deduplication")
        logger.info("━" * 60)
        from processing.dedup import run_deduplication
        from processing.spark_session import create_spark_session

        spark = create_spark_session(config.spark)
        try:
            run_deduplication(spark, config.spark)
        finally:
            spark.stop()
    else:
        logger.info("[skip] Stage 3: Deduplication")

    # ── Stage 4: Validation ─────────────────────────────────────────
    logger.info("━" * 60)
    logger.info("STAGE 4 / 5 — Data Quality Validation")
    logger.info("━" * 60)
    from processing.spark_session import create_spark_session
    from validation.expectations import validate_dataset

    spark = create_spark_session(config.spark)
    try:
        df = spark.read.format("delta").load(config.spark.delta_deduped_path)
        results = validate_dataset(df)
        flat = {
            k: (v.get("passed") if isinstance(v, dict) else v)
            for k, v in results.get("checks", {}).items()
        }
        flat["all_passed"] = results["all_passed"]
        _wandb_log("validation", flat, config)

        if not results["all_passed"]:
            logger.warning("Some validation checks FAILED — review the report above")
    finally:
        spark.stop()

    # ── Stage 5: Packaging ──────────────────────────────────────────
    logger.info("━" * 60)
    logger.info("STAGE 5 / 5 — Dataset Packaging")
    logger.info("━" * 60)
    from packaging.hf_dataset import package_dataset

    spark = create_spark_session(config.spark)
    try:
        package_dataset(spark, config.spark)
    finally:
        spark.stop()

    # ── Summary ─────────────────────────────────────────────────────
    elapsed = time.time() - t0
    logger.info("═" * 60)
    logger.info("PIPELINE COMPLETE  —  %.1f min", elapsed / 60)
    logger.info("  Output: %s/hf_dataset/", config.spark.final_output_path)
    logger.info("═" * 60)


# ────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="LLM Data Pipeline")
    p.add_argument("--seed-urls-file", type=str, help="One URL per line")
    p.add_argument("--max-pages", type=int, default=10_000)
    p.add_argument("--skip-crawl", action="store_true")
    p.add_argument("--skip-processing", action="store_true")
    p.add_argument("--skip-dedup", action="store_true")
    args = p.parse_args()

    if args.seed_urls_file:
        with open(args.seed_urls_file) as f:
            seed_urls = [ln.strip() for ln in f if ln.strip()]
    else:
        seed_urls = [
            "https://en.wikipedia.org/wiki/Artificial_intelligence",
            "https://en.wikipedia.org/wiki/Machine_learning",
            "https://en.wikipedia.org/wiki/Natural_language_processing",
        ]

    run(
        seed_urls=seed_urls,
        max_pages=args.max_pages,
        skip_crawl=args.skip_crawl,
        skip_processing=args.skip_processing,
        skip_dedup=args.skip_dedup,
    )


if __name__ == "__main__":
    main()
