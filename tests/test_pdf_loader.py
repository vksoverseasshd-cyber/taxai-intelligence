"""Tests for the PDF loader and sample-PDF generation."""
import pytest

from core.pdf_loader import (
    PDFLoadError,
    extract_pages,
    extract_pages_from_path,
    pdf_name,
)


def test_sample_pdf_extracts_two_pages(sample_pdf_path):
    pages = extract_pages_from_path(sample_pdf_path)
    assert len(pages) == 2
    assert "Section 80C" in pages[0]
    assert "115BAC" in pages[1]


def test_pdf_name_from_path(sample_pdf_path):
    assert pdf_name(sample_pdf_path) == "sample_income_tax.pdf"


def test_pdf_name_from_file_like():
    class FakeUpload:
        name = "uploaded.pdf"

    assert pdf_name(FakeUpload()) == "uploaded.pdf"


def test_pdf_name_fallback_for_bytes():
    assert pdf_name(object(), fallback="x.pdf") == "x.pdf"


def test_extract_from_file_object(sample_pdf_path):
    with open(sample_pdf_path, "rb") as fh:
        pages = extract_pages(fh)
    assert len(pages) == 2


def test_invalid_pdf_raises(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf at all")
    with pytest.raises(PDFLoadError):
        extract_pages_from_path(bad)


def test_empty_text_pdf_raises(tmp_path):
    # A minimal PDF with no text content should raise PDFLoadError.
    from scripts.make_sample_pdf import build_pdf

    # build a valid pdf then strip? Instead craft a headers-only file.
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"%PDF-1.4\n%%EOF\n")
    with pytest.raises(PDFLoadError):
        extract_pages_from_path(empty)
