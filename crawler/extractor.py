"""
Extract clean text from raw HTML using trafilatura.

ExtractedContent wraps trafilatura's bare_extraction() to provide
metadata-rich content extraction tuned for LLM pre-training:
- Aggressive text extraction (favor_recall=True)
- Metadata preservation (title, author, date, language)
- Robust error handling (never crashes on malformed HTML)

Requires: pip install trafilatura
"""

from dataclasses import dataclass
from typing import Optional

import trafilatura


@dataclass
class ExtractedContent:
    """Result of text extraction from HTML."""

    url: str  # Original URL
    text: Optional[str]  # Extracted plain text
    title: Optional[str]  # Page title
    author: Optional[str]  # Author/byline
    date: Optional[str]  # Publication date (ISO format)
    language: Optional[str]  # Detected language code (e.g., 'en')
    word_count: int  # Number of words in extracted text
    extraction_success: bool  # True if text extracted and >= min_text_length


def extract_text(url: str, html: str, min_text_length: int = 200) -> ExtractedContent:
    """
    Extract clean text and metadata from raw HTML.

    Uses trafilatura's bare_extraction() with settings optimized for
    LLM pre-training data: favor recall, include tables, skip comments/images/links.

    Args:
        url: Original URL (for reference).
        html: Raw HTML content.
        min_text_length: Minimum text length in characters for success.
                        Default 200 (skip fragments and boilerplate).

    Returns:
        ExtractedContent with extracted text, metadata, and success flag.
    """
    try:
        # Use bare_extraction() to get dict with text + metadata
        result = trafilatura.bare_extraction(
            html,
            include_comments=False,  # Comments are noisy
            include_tables=True,  # Tables contain data
            include_links=False,  # Skip link text (reduces noise)
            include_images=False,  # Skip image captions
            no_fallback=False,  # Use readability-lxml as fallback
            favor_recall=True,  # More text better; quality filter later
            with_metadata=True,  # Extract metadata
        )

        # Handle extraction failure
        if result is None:
            return ExtractedContent(
                url=url,
                text=None,
                title=None,
                author=None,
                date=None,
                language=None,
                word_count=0,
                extraction_success=False,
            )

        # Unpack extraction dict
        text = result.get("text")
        title = result.get("title")
        author = result.get("author")
        date = result.get("date")
        language = result.get("language")

        # Validate text length
        word_count = len(text.split()) if text else 0
        extraction_success = text is not None and len(text) >= min_text_length

        return ExtractedContent(
            url=url,
            text=text,
            title=title,
            author=author,
            date=date,
            language=language,
            word_count=word_count,
            extraction_success=extraction_success,
        )

    except Exception as e:
        # Graceful error handling: never crash on malformed HTML
        return ExtractedContent(
            url=url,
            text=None,
            title=None,
            author=None,
            date=None,
            language=None,
            word_count=0,
            extraction_success=False,
        )
