"""CLI document ingestion for TAXAI INTELLIGENCE.

Usage:
    python -m scripts.ingest_cli path/to/doc1.pdf path/to/doc2.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.rag_pipeline import get_pipeline
from utils.logger import logger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest PDFs into TAXAI KB")
    parser.add_argument("pdfs", nargs="+", help="Paths to PDF files")
    parser.add_argument(
        "--clear", action="store_true", help="Reset KB before ingesting"
    )
    args = parser.parse_args(argv)

    pipeline = get_pipeline()
    if args.clear:
        pipeline.store.reset()
        print("Knowledge base reset.")

    failures = 0
    for pdf in args.pdfs:
        path = Path(pdf)
        if not path.exists():
            print(f"[SKIP] {pdf} does not exist")
            failures += 1
            continue
        try:
            res = pipeline.ingest_pdf(str(path))
            replaced = (
                f", replaced {res.replaced} old chunks" if res.replaced else ""
            )
            print(
                f"[OK] {res.source}: {res.pages} pages, "
                f"{res.chunks} chunks (store total {res.vector_count}{replaced})"
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Ingest failed for %s", pdf)
            print(f"[FAIL] {pdf}: {exc}")
            failures += 1

    print(f"\nDone. {len(args.pdfs) - failures} succeeded, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
