"""
Process Common Crawl WARC files for LLM pre-training data.

Common Crawl is the standard starting point for LLM pre-training datasets:
- FREE: Funded by internet archive and tech companies
- COMPREHENSIVE: Crawls 4+ billion web pages per year
- PRE-CRAWLED: No need to run your own expensive crawlers
- NORMALIZED: Deduplicated, documented, and validated

Most major LLM datasets start with Common Crawl (C4, The Pile, ROOTS, etc.)
simply download WARC files, extract text, and apply filters.

WARC (Web ARChive) format stores HTTP requests, responses, and metadata
in a standardized way. Each WARC file is ~1GB and contains ~10-20K pages.

Common Crawl publishes monthly crawls on S3 with an index of WARC file paths.
To use:
  1. Visit: https://commoncrawl.org/get-started/downloading-cc-data/
  2. Get crawl-id from the latest crawl (e.g., "CC-MAIN-2024-10")
  3. Call process_common_crawl(crawl_id, output_dir)

Requires: pip install warcio boto3 trafilatura
"""

import gzip
import io
import json
import logging
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import Optional
from urllib.parse import urljoin, urlparse

import boto3
import requests
from botocore.config import Config
from warcio.archiveiterator import ArchiveIterator

from crawler.extractor import extract_text

logger = logging.getLogger(__name__)


def process_warc_file(warc_path: str, output_path: str) -> int:
    """
    Extract text from a Common Crawl WARC file and write to JSONL.

    Iterates over WARC records, filters to HTTP 200 responses with text/html
    content-type, extracts text via trafilatura, and writes successful
    extractions to JSONL with schema matching the crawler output.

    Args:
        warc_path: Path to local .warc.gz file.
        output_path: Path to output JSONL file.

    Returns:
        Count of successfully extracted documents.
    """
    extracted_count = 0

    try:
        with open(warc_path, "rb") as warc_file:
            for record in ArchiveIterator(warc_file):
                # Only process HTTP response records
                if record.rec_type != "response":
                    continue

                # Get HTTP headers
                http_code = record.http_headers.get_statuscode()
                content_type = record.http_headers.get("Content-Type", "")

                # Filter to successful HTML responses
                if http_code != 200 or not content_type.startswith("text/html"):
                    continue

                # Get URL and date from WARC headers
                url = record.rec_headers.get("WARC-Target-URI")
                warc_date = record.rec_headers.get("WARC-Date")

                if not url or not warc_date:
                    continue

                # Try to extract the URL domain
                try:
                    domain = urlparse(url).netloc.split(":")[0]
                except Exception:
                    continue

                # Extract HTML body
                try:
                    html_bytes = record.content_stream().read()
                    html = html_bytes.decode("utf-8", errors="ignore")
                except Exception:
                    continue

                # Extract text and metadata
                extracted = extract_text(url, html, min_text_length=200)

                if not extracted.extraction_success:
                    continue

                # Parse WARC date (ISO format: 2024-10-01T12:34:56Z)
                crawl_date = warc_date.split("T")[0] if warc_date else ""

                # Write JSONL record
                record_dict = {
                    "url": url,
                    "domain": domain,
                    "crawl_date": crawl_date,
                    "crawl_timestamp": warc_date,
                    "text": extracted.text,
                    "title": extracted.title,
                    "author": extracted.author,
                    "date": extracted.date,
                    "language": extracted.language,
                    "word_count": extracted.word_count,
                    "fetch_status": 200,
                    "fetch_time_ms": 0.0,
                    "content_type": content_type,
                }

                with open(output_path, "a") as f:
                    f.write(json.dumps(record_dict) + "\n")

                extracted_count += 1

    except Exception as e:
        logger.error(f"Error processing {warc_path}: {e}", exc_info=True)

    return extracted_count


def download_warc_paths(crawl_id: str = "CC-MAIN-2024-10") -> list[str]:
    """
    Download list of WARC file paths for a Common Crawl crawl.

    Fetches the warc.paths.gz file from Common Crawl's index, decompresses,
    and returns a list of S3 paths for all WARC files in the crawl.

    Args:
        crawl_id: Common Crawl crawl identifier (e.g., "CC-MAIN-2024-10").
                 Full list: https://commoncrawl.org/get-started/downloading-cc-data/

    Returns:
        List of S3 paths (format: "s3:// path/to/file.warc.gz").

    Raises:
        RuntimeError: If download fails.
    """
    url = f"https://data.commoncrawl.org/crawl-data/{crawl_id}/warc.paths.gz"

    logger.info(f"Downloading WARC paths list from {url}")

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        # Decompress gzip
        warc_paths = (
            gzip.decompress(response.content).decode("utf-8").strip().split("\n")
        )
        warc_paths = [p for p in warc_paths if p]  # Remove empty lines

        logger.info(f"Found {len(warc_paths)} WARC files in {crawl_id}")
        return warc_paths

    except Exception as e:
        raise RuntimeError(f"Failed to download WARC paths from {url}: {e}")


def _download_and_process_warc(
    s3_path: str, output_dir: str, crawl_id: str
) -> tuple[str, int]:
    """
    Download WARC file from S3 and process it (worker function).

    This function is designed to run in a ProcessPoolExecutor.

    Args:
        s3_path: S3 path (format: "crawl-data/...warc.gz")
        output_dir: Output directory for JSONL files.
        crawl_id: Crawl ID for S3 bucket access.

    Returns:
        Tuple of (s3_path, extracted_count).
    """
    # Use temporary directory for WARC file
    temp_dir = tempfile.mkdtemp()

    try:
        # Download from S3
        warc_filename = s3_path.split("/")[-1]
        local_warc_path = os.path.join(temp_dir, warc_filename)

        logger.info(f"Downloading {s3_path}")
        s3_url = f"https://data.commoncrawl.org/{s3_path}"

        # Use wget or boto3 to download
        try:
            # Try wget first (faster, no auth needed)
            subprocess.run(
                ["wget", "-q", "-O", local_warc_path, s3_url],
                check=True,
                timeout=300,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            # Fallback to boto3
            logger.info("Using boto3 to download from S3")
            s3_client = boto3.client(
                "s3",
                config=Config(signature_version="s3v4", retries={"max_attempts": 3}),
            )
            bucket, key = "commoncrawl", s3_path
            s3_client.download_file(bucket, key, local_warc_path)

        # Process WARC file
        jsonl_filename = warc_filename.replace(".warc.gz", ".jsonl")
        jsonl_path = os.path.join(output_dir, jsonl_filename)

        extracted_count = process_warc_file(local_warc_path, jsonl_path)
        logger.info(f"Extracted {extracted_count} documents from {s3_path}")

        return s3_path, extracted_count

    except Exception as e:
        logger.error(f"Failed to process {s3_path}: {e}", exc_info=True)
        return s3_path, 0

    finally:
        # Clean up temporary WARC file
        shutil.rmtree(temp_dir, ignore_errors=True)


def process_common_crawl(
    crawl_id: str = "CC-MAIN-2024-10",
    output_dir: str = "data/common_crawl",
    max_files: int = 10,
    num_workers: int = 4,
) -> dict:
    """
    Download and process Common Crawl WARC files (main entry point).

    Orchestrates downloading WARC file paths, downloading files from S3,
    processing them for text extraction, and writing to JSONL.

    Uses ProcessPoolExecutor for parallel processing across multiple workers.
    Each worker downloads and processes one WARC file at a time, then
    deletes it (WARC files are 1GB+).

    Args:
        crawl_id: Common Crawl crawl ID (default "CC-MAIN-2024-10").
        output_dir: Directory to save JSONL files.
        max_files: Max number of WARC files to process (default 10).
        num_workers: Number of parallel workers (default 4).

    Returns:
        Dict with summary: {files_processed, total_documents, total_words}.
    """
    logger.info(
        f"Starting Common Crawl processing: {crawl_id}, "
        f"max_files={max_files}, workers={num_workers}"
    )

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Download WARC paths
    warc_paths = download_warc_paths(crawl_id)
    warc_paths = warc_paths[:max_files]

    logger.info(f"Processing {len(warc_paths)} WARC files")

    total_documents = 0
    files_processed = 0

    # Process WARC files in parallel
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(
                _download_and_process_warc, path, output_dir, crawl_id
            ): path
            for path in warc_paths
        }

        for future in as_completed(futures):
            try:
                s3_path, extracted_count = future.result(timeout=600)
                total_documents += extracted_count
                files_processed += 1
                logger.info(
                    f"Progress: {files_processed}/{len(warc_paths)} files, "
                    f"{total_documents} documents"
                )
            except Exception as e:
                logger.error(f"Worker error: {e}", exc_info=True)

    # Compute word count from JSONL files
    total_words = 0
    for jsonl_file in os.listdir(output_dir):
        if not jsonl_file.endswith(".jsonl"):
            continue

        jsonl_path = os.path.join(output_dir, jsonl_file)
        try:
            with open(jsonl_path) as f:
                for line in f:
                    record = json.loads(line)
                    total_words += record.get("word_count", 0)
        except Exception as e:
            logger.warning(f"Error counting words in {jsonl_file}: {e}")

    # Log summary
    logger.info(
        f"Common Crawl processing complete:\n"
        f"  Files processed: {files_processed}\n"
        f"  Documents extracted: {total_documents}\n"
        f"  Total words: {total_words:,}"
    )

    return {
        "files_processed": files_processed,
        "total_documents": total_documents,
        "total_words": total_words,
    }


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    stats = process_common_crawl(
        crawl_id="CC-MAIN-2024-10",
        output_dir="data/common_crawl",
        max_files=2,
        num_workers=2,
    )
    print(json.dumps(stats, indent=2))
