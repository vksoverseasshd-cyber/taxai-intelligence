"""Shared pytest fixtures and import-path setup."""
import sys
from pathlib import Path

import pytest

# Ensure the project root is importable.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def sample_pdf_path(tmp_path_factory) -> Path:
    """Build the sample PDF once per test session."""
    from scripts.make_sample_pdf import build_pdf

    out = tmp_path_factory.mktemp("data") / "sample_income_tax.pdf"
    return build_pdf(out)


@pytest.fixture()
def temp_store(tmp_path):
    """A fresh, isolated Chroma vector store per test."""
    from core.vector_store import VectorStore

    return VectorStore(
        persist_path=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )
