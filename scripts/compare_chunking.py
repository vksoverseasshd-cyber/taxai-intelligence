"""Compare chunk_size/overlap configs on real PDFs, end to end.

Builds throwaway Chroma collections (one per config), ingests the same PDFs
into each, and runs the same questions through retrieval + the LLM for every
config. Reports chunk counts, token usage, and a short answer preview so you
can compare cost AND output quality side by side.

Your live ``tax_documents`` collection is never touched. Throwaway collections
are deleted at the end (pass --keep to retain them).

Usage:
    python -m scripts.compare_chunking --pdfs data/*.pdf
    python -m scripts.compare_chunking --pdfs data/*.pdf --configs 800:150 400:100
    python -m scripts.compare_chunking --pdfs data/*.pdf --retrieval-only
    python -m scripts.compare_chunking --pdfs data/*.pdf --top-k 3 --keep
"""
from __future__ import annotations

import argparse
import glob
import statistics
import tempfile
from pathlib import Path

from core.embeddings import get_embedder
from core.pdf_loader import extract_pages_from_path, pdf_name
from core.text_utils import build_chunks
from core.vector_store import VectorStore

DEFAULT_QUESTIONS = [
    "What is the deduction limit under Section 80C?",
    "Explain the validation rules for ITR 1.",
    "What documents are required for e-filing?",
    "What is the deduction available under Section 80D?",
    "How is the presumptive taxation scheme described?",
]


def _expand(pdf_args: list[str]) -> list[Path]:
    paths: list[Path] = []
    for a in pdf_args:
        matches = glob.glob(a)
        if matches:
            paths.extend(Path(m).expanduser() for m in matches)
        else:
            paths.append(Path(a).expanduser())
    # de-dupe, keep order
    seen = set()
    out = []
    for p in paths:
        rp = str(p.resolve())
        if rp not in seen and p.exists():
            seen.add(rp)
            out.append(p)
    return out


def _ingest(paths: list[Path], size: int, overlap: int, tag: str, top_k: int):
    """Ingest PDFs into a fresh temp store; return (store, total_chunks, topk_ctx_chars)."""
    tmp = tempfile.mkdtemp(prefix=f"chunkexp_{tag}_")
    store = VectorStore(persist_path=tmp, collection_name=f"exp_{tag}")
    embedder = get_embedder()

    total = 0
    chunk_lens: list[int] = []
    for p in paths:
        pages = extract_pages_from_path(p)
        chunks = build_chunks(
            pages, source=pdf_name(str(p)), chunk_size=size, overlap=overlap
        )
        if chunks:
            total += store.add_chunks(chunks, embedder)
            chunk_lens.extend(len(c.text) for c in chunks)

    # Upper bound of context chars reaching the prompt for top_k chunks.
    avg_len = statistics.mean(chunk_lens) if chunk_lens else 0
    return store, total, avg_len, top_k * avg_len


def _ask(store, questions: list[str], top_k: int, use_llm: bool):
    """Run questions against a store; return per-question token/char stats."""
    embedder = get_embedder()
    rows = []
    for q in questions:
        qe = embedder.embed_query(q)
        hits = store.query(qe, top_k=top_k)
        ctx_chars = sum(len(h.text) for h in hits)

        pt = ct = 0
        answer = ""
        if use_llm and hits:
            from core.context_builder import build_context
            from core.llm_client import get_llm_client

            built = build_context(hits)
            try:
                res = get_llm_client().generate(q, built.text, None)
                pt = res.prompt_tokens or 0
                ct = res.completion_tokens or 0
                answer = (res.answer or "").strip().replace("\n", " ")
            except Exception as exc:  # noqa: BLE001
                answer = f"(LLM error: {exc})"
        rows.append(
            {
                "q": q,
                "hits": len(hits),
                "ctx_chars": ctx_chars,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "answer": answer,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare chunk configurations")
    parser.add_argument("--pdfs", nargs="+", required=True, help="PDF paths/globs")
    parser.add_argument(
        "--configs", nargs="+", default=["800:150", "400:100"],
        help="size:overlap configs (default: 800:150 400:100)",
    )
    parser.add_argument("--top-k", type=int, default=3, help="TOP_K (default 3)")
    parser.add_argument(
        "--retrieval-only", action="store_true",
        help="Skip the LLM (no API cost); compare chunk/ctx sizes only",
    )
    parser.add_argument(
        "--questions", nargs="+", default=None, help="Custom questions",
    )
    parser.add_argument("--keep", action="store_true", help="Keep temp collections")
    args = parser.parse_args(argv)

    pdfs = _expand(args.pdfs)
    if not pdfs:
        print("[ERROR] No PDFs found for:", args.pdfs)
        return 1
    questions = args.questions or DEFAULT_QUESTIONS
    use_llm = not args.retrieval_only

    print(f"PDFs  : {len(pdfs)}")
    for p in pdfs:
        print(f"        - {p.name}")
    print(f"TOP_K : {args.top_k}   LLM: {use_llm}\n")

    summaries = []
    for cfg in args.configs:
        size, overlap = (int(x) for x in cfg.split(":"))
        tag = f"{size}_{overlap}"
        print(f"--- Ingesting with chunk_size={size}, overlap={overlap} ---")
        store, total, avg_len, topk_ctx = _ingest(pdfs, size, overlap, tag, args.top_k)
        print(f"    total chunks: {total}   avg chunk len: {avg_len:.0f} chars   "
              f"~ctx/query: {topk_ctx:.0f} chars (~{topk_ctx/4:.0f} tok)")

        rows = _ask(store, questions, args.top_k, use_llm)
        pt = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
        ct = [r["completion_tokens"] for r in rows if r["completion_tokens"]]
        summaries.append(
            {
                "cfg": tag,
                "size": size,
                "overlap": overlap,
                "chunks": total,
                "avg_len": avg_len,
                "avg_ctx_chars": statistics.mean(r["ctx_chars"] for r in rows),
                "avg_prompt": statistics.mean(pt) if pt else 0,
                "avg_completion": statistics.mean(ct) if ct else 0,
                "rows": rows,
            }
        )
        if not args.keep:
            store.reset()
        print()

    # ---- summary table ----
    print("=" * 78)
    print(f"{'config':>10} | {'chunks':>7} | {'avg_len':>7} | "
          f"{'avg_ctx_ch':>10} | {'avg_prompt':>10} | {'avg_compl':>9}")
    print("-" * 78)
    base = summaries[0]
    for s in summaries:
        d = ""
        if s is not base and base["avg_prompt"]:
            pct = (s["avg_prompt"] - base["avg_prompt"]) / base["avg_prompt"] * 100
            d = f" ({pct:+.0f}% prompt)"
        print(
            f"{s['cfg']:>10} | {s['chunks']:>7} | {s['avg_len']:>7.0f} | "
            f"{s['avg_ctx_chars']:>10.0f} | {s['avg_prompt']:>10.0f} | "
            f"{s['avg_completion']:>9.0f}{d}"
        )

    if use_llm:
        print("\nSample answer comparison (question 1):")
        for s in summaries:
            a = s["rows"][0]["answer"][:220]
            print(f"\n  [{s['cfg']}] {a}...")

    print("\n(Done. Live 'tax_documents' collection untouched.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
