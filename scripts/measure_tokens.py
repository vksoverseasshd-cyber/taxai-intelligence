"""Measure real token usage and cost for TAXAI INTELLIGENCE.

Runs a set of sample questions through the *actual* pipeline (real retrieval +
real DeepSeek call) and reports measured ``prompt_tokens`` / ``completion_tokens``
plus an estimated cost at DeepSeek peak and off-peak rates.

This replaces guesswork with numbers taken from the API's own ``usage`` field.

Usage:
    python -m scripts.measure_tokens
    python -m scripts.measure_tokens --questions "What is the 80C limit?" "Explain ITR-1 rules"
    python -m scripts.measure_tokens --runs 3

Notes:
    * Requires DEEPSEEK_API_KEY to be set (else answers fall back to extractive
      mode and there are no LLM tokens to measure).
    * Pricing below is a snapshot; verify against your DeepSeek dashboard.
      Cache-miss input / output, off-peak and peak (USD per 1M tokens).
"""
from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass

from config import settings

# --- Price snapshot (USD per 1,000,000 tokens) ---------------------------- #
# DeepSeek "flash"-class rates from the public pricing page.
# Off-peak = half of peak. Verify current prices in your dashboard.
INPUT_USD_PER_1M_OFFPEAK = 0.15
INPUT_USD_PER_1M_PEAK = 0.30
OUTPUT_USD_PER_1M_OFFPEAK = 0.60
OUTPUT_USD_PER_1M_PEAK = 1.20

DEFAULT_QUESTIONS = [
    "What is the deduction limit under Section 80C?",
    "Explain the validation rules for ITR 1.",
    "What documents are required for e-filing?",
    "What is the deduction available under Section 80D?",
    "How is the presumptive taxation scheme described?",
]


@dataclass
class Measurement:
    question: str
    mode: str
    prompt_tokens: int
    completion_tokens: int
    sources: int


def _cost(prompt_tokens: int, completion_tokens: int) -> tuple[float, float]:
    """Return (offpeak_cost, peak_cost) in USD for one query."""
    off = (
        prompt_tokens / 1_000_000 * INPUT_USD_PER_1M_OFFPEAK
        + completion_tokens / 1_000_000 * OUTPUT_USD_PER_1M_OFFPEAK
    )
    peak = (
        prompt_tokens / 1_000_000 * INPUT_USD_PER_1M_PEAK
        + completion_tokens / 1_000_000 * OUTPUT_USD_PER_1M_PEAK
    )
    return off, peak


def run(questions: list[str], show_answers: bool) -> list[Measurement]:
    from core.rag_pipeline import get_pipeline

    if not settings.llm_is_configured():
        print(
            "[WARN] DEEPSEEK_API_KEY is not set. Answers will be extractive "
            "(no LLM tokens to measure).\n"
        )

    pipeline = get_pipeline()
    if pipeline.store.count() == 0:
        print("[ERROR] Knowledge base is empty. Ingest documents first.")
        return []

    results: list[Measurement] = []
    for i, q in enumerate(questions, start=1):
        print(f"\n[{i}/{len(questions)}] {q}")
        res = pipeline.answer_question(q)
        usage = res.usage or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        m = Measurement(
            question=q,
            mode=res.mode,
            prompt_tokens=pt,
            completion_tokens=ct,
            sources=len(res.sources),
        )
        results.append(m)

        if res.mode != "llm":
            print(f"    mode={res.mode} (no LLM tokens counted)")
        else:
            print(
                f"    prompt_tokens={pt}  completion_tokens={ct}  "
                f"sources={m.sources}"
            )
        if show_answers:
            preview = (res.answer or "").strip().replace("\n", " ")
            print(f"    answer: {preview[:160]}...")
    return results


def report(results: list[Measurement], runs: int) -> None:
    llm = [r for r in results if r.mode == "llm" and r.prompt_tokens > 0]
    print("\n" + "=" * 64)
    print(f"QUESTIONS: {len(results)}   LLM-answered: {len(llm)}   runs/qs: {runs}")
    print("=" * 64)
    if not llm:
        print("No LLM token usage captured (all extractive/blocked). "
              "Set DEEPSEEK_API_KEY to measure real cost.")
        return

    pt_list = [r.prompt_tokens for r in llm]
    ct_list = [r.completion_tokens for r in llm]
    avg_pt = statistics.mean(pt_list)
    avg_ct = statistics.mean(ct_list)

    total_off = total_peak = 0.0
    for r in llm:
        off, peak = _cost(r.prompt_tokens, r.completion_tokens)
        total_off += off
        total_peak += peak

    print("\nPer-query averages (LLM answers only):")
    print(f"  avg prompt_tokens     : {avg_pt:,.1f}")
    print(f"  avg completion_tokens : {avg_ct:,.1f}")
    print(f"  min/max prompt_tokens : {min(pt_list):,} / {max(pt_list):,}")
    print(f"  min/max completion    : {min(ct_list):,} / {max(ct_list):,}")

    print(f"\nMeasured cost for {len(llm)} queries:")
    print(f"  off-peak : ${total_off:.6f}   (avg ${total_off/len(llm):.6f}/query)")
    print(f"  peak     : ${total_peak:.6f}   (avg ${total_peak/len(llm):.6f}/query)")

    # Extrapolated cost at 1,000 and 10,000 queries.
    for n in (1000, 10000):
        print(
            f"\n  projected @ {n:,} queries: "
            f"off-peak ${total_off/len(llm)*n:.4f}  |  "
            f"peak ${total_peak/len(llm)*n:.4f}"
        )

    print(
        "\nConfig in effect:"
        f"  TOP_K={settings.TOP_K}"
        f"  MAX_CONTEXT_CHARS={settings.MAX_CONTEXT_CHARS}"
        f"  LLM_MAX_TOKENS={settings.LLM_MAX_TOKENS}"
    )
    print(
        "\nNote: prices are a snapshot; confirm against your DeepSeek dashboard."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure real token usage & cost")
    parser.add_argument(
        "--questions", nargs="+", default=None,
        help="Questions to run (default: a built-in tax sample set)",
    )
    parser.add_argument(
        "--runs", type=int, default=1,
        help="Repeat the question set N times (default: 1)",
    )
    parser.add_argument(
        "--show-answers", action="store_true",
        help="Print a short preview of each answer",
    )
    args = parser.parse_args(argv)

    questions = args.questions or DEFAULT_QUESTIONS
    all_results: list[Measurement] = []
    for _ in range(max(1, args.runs)):
        all_results.extend(run(questions, args.show_answers))

    report(all_results, args.runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
