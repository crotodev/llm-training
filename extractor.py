"""
crawler/extractor.py — Extract clean text from raw HTML via trafilatura.

trafilatura is the best-in-class library for main-content extraction:
  1.  Strips boilerplate (nav, ads, footers) with high precision.
  2.  Handles diverse HTML layouts (news, blogs, forums, docs).
  3.  Extracts metadata (title, author, date) alongside text.
  4.  Handles encoding edge cases gracefully.
  5.  Actively maintained; benchmarked against newspaper3k, readability, etc.

trafilatura is what Hugging Face used internally for FineWeb.
"""
from dataclasses import dataclass
from typing import Optional

import trafilatura


@dataclass
class ExtractedContent:
    """Structured result of a text-extraction attempt."""
    url: str
    text: Optional[str]
    title: Optional[str] = None
    author: Optional[str] = None
    date: Optional[str] = None
    language: Optional[str] = None
    word_count: int = 0
    extraction_success: bool = False


def extract_text(
    url: str,
    html: str,
    min_text_length: int = 200,
) -> ExtractedContent:
    """
    Extract the main body text from *html*.

    trafilatura settings tuned for LLM pre-training data:
      • ``include_comments=False`` — user comments are noisy.
      • ``include_tables=True``    — tables often hold useful facts.
      • ``favor_recall=True``      — we want *more* text; quality
        filtering happens later in the Spark pipeline.
      • ``no_fallback=False``      — fall back to readability-lxml
        when the primary extractor fails.
    """
    try:
        extracted = trafilatura.bare_extraction(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            include_links=False,
            include_images=False,
            no_fallback=False,
            favor_recall=True,
            with_metadata=True,
        )

        if extracted is None:
            return ExtractedContent(url=url, text=None)

        text = extracted.get("text", "")
        if not text or len(text) < min_text_length:
            return ExtractedContent(url=url, text=None)

        return ExtractedContent(
            url=url,
            text=text,
            title=extracted.get("title"),
            author=extracted.get("author"),
            date=extracted.get("date"),
            language=extracted.get("language"),
            word_count=len(text.split()),
            extraction_success=True,
        )

    except Exception:
        return ExtractedContent(url=url, text=None)
