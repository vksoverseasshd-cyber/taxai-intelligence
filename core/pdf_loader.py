"""PDF loading and per-page text extraction using pypdf."""
from __future__ import annotations

from pathlib import Path
from typing import List

from utils.logger import logger


class PDFLoadError(Exception):
    """Raised when a PDF cannot be read or yields no extractable text."""


def extract_pages(file_obj) -> List[str]:
    """Return a list of cleaned per-page text strings from a PDF.

    ``file_obj`` may be a filesystem path or any binary file-like object
    (e.g. a Streamlit ``UploadedFile``).
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise PDFLoadError(
            "pypdf is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    try:
        reader = PdfReader(file_obj)
        pages: List[str] = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception as exc:  # noqa: BLE001 - per-page isolation
                logger.warning("Failed to extract a page: %s", exc)
                pages.append("")
    except Exception as exc:  # noqa: BLE001
        raise PDFLoadError(f"Could not read PDF: {exc}") from exc

    if not any(p.strip() for p in pages):
        raise PDFLoadError(
            "No extractable text found. The PDF may be scanned/image-only."
        )
    return pages


def extract_pages_from_path(path: str | Path) -> List[str]:
    """Convenience wrapper to extract pages from a PDF file path."""
    with open(path, "rb") as fh:
        return extract_pages(fh)


def pdf_name(file_obj, fallback: str = "document.pdf") -> str:
    """Best-effort source filename for metadata."""
    name = getattr(file_obj, "name", None)
    if name:
        return Path(name).name
    if isinstance(file_obj, (str, Path)):
        return Path(file_obj).name
    return fallback
