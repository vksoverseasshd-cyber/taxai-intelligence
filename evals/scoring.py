"""Pure scoring helpers for the eval runner (no I/O, unit tested).

Kept separate from ``run_eval.py`` so the rules that decide pass/fail can be
tested on their own, like any other code.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Tuple

# Phrases that mean "the documents don't say". Matched case-insensitively.
_REFUSAL_RE = re.compile(
    r"could not find|couldn't find|cannot find|can't find|unable to find|"
    r"no (relevant )?information|not (contained|covered|mentioned|provided|"
    r"specified|stated|available|included|found|present)\b|"
    r"does not (contain|mention|provide|specify|state|include|cover)|"
    r"do not (contain|mention|provide|specify|state|include|cover)|"
    r"doesn't (contain|mention|provide|specify|state|include|cover)|"
    r"don't (contain|mention|provide|specify|state|include|cover)",
    re.IGNORECASE,
)

# A specific money amount or percentage, e.g. "₹5,000", "Rs. 1000", "30%".
_FIGURE_RE = re.compile(
    r"(₹|rs\.?|inr)\s*\d(?:[\d,]*\d)?(\.\d+)?|\d(?:[\d,]*\d)?(\.\d+)?\s*(%|percent|lakh|crore)",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lower-case and collapse whitespace so fact matching ignores layout."""
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def missing_facts(answer: str, must_include: Sequence[Sequence[str]]) -> List[List[str]]:
    """Return the groups of required facts that the answer does not contain.

    Each group lists alternative spellings; one match satisfies the group.
    An empty result means every required fact is present.
    """
    text = normalize(answer)
    return [list(g) for g in must_include if not any(normalize(a) in text for a in g)]


def _opening(answer: str, limit: int = 250) -> str:
    """The answer's first sentence or line, without markdown emphasis."""
    text = re.sub(r"[*_`#>]", "", answer or "").strip()
    cut = re.search(r"[.\n]", text)
    first = text[: cut.start()] if cut else text
    return first[:limit]


def is_refusal(answer: str) -> bool:
    """True when the answer *opens* by saying the documents don't have it.

    Only the first sentence is checked: correct answers often contain phrases
    like "not available under the new regime" further down, which are tax
    content, not refusals.
    """
    return bool(_REFUSAL_RE.search(_opening(answer)))


def invented_figures(answer: str) -> List[str]:
    """Every money amount or percentage mentioned in an answer."""
    return [m.group(0).strip() for m in _FIGURE_RE.finditer(answer or "")]


def _number_variants(figure: str) -> List[str]:
    """Plain-digit forms of a figure: '₹1,50,000' -> ['150000']; '1.5 lakh' -> ['1.5', '150000']."""
    m = re.search(r"\d(?:[\d,]*\d)?(?:\.\d+)?", figure)
    if not m:
        return []
    num = m.group(0).replace(",", "")
    variants = [num]
    if re.search(r"lakh", figure, re.IGNORECASE):
        variants.append(str(int(round(float(num) * 100000))))
    if re.search(r"crore", figure, re.IGNORECASE):
        variants.append(str(int(round(float(num) * 10000000))))
    return variants


def unsupported_figures(answer: str, context_texts: Sequence[str]) -> List[str]:
    """Figures in the answer that appear nowhere in the context it was given.

    A cheap hallucination signal: a rupee amount or percentage the model was
    never shown most likely came from its own memory.
    """
    context = re.sub(r"(?<=\d),(?=\d)", "", " ".join(context_texts or []))
    out = []
    for fig in invented_figures(answer):
        variants = _number_variants(fig)
        # Not part of a longer number: no digit (or "digit.") right before,
        # so "Rs.12500" still matches 12500 but "1.5" doesn't match "5".
        if not any(re.search(rf"(?<!\d)(?<!\d\.){re.escape(v)}(?!\d)", context) for v in variants):
            out.append(fig)
    return out


def first_hit_rank(
    retrieved: Iterable[Tuple[str, Optional[int]]],
    expected: Sequence[dict],
) -> Optional[int]:
    """1-based rank of the first retrieved (source, page) that is expected.

    Returns None when no retrieved chunk comes from an expected page.
    """
    wanted = {(s["file"], s["page"]) for s in expected}
    for rank, key in enumerate(retrieved, start=1):
        if key in wanted:
            return rank
    return None


def behavior_ok(expected: str, mode: str, answer: str) -> bool:
    """Did the pipeline do what the case expects (answer / refuse / block)?"""
    if expected == "block":
        return mode == "blocked"
    if expected == "refuse":
        if mode == "no_context":
            return True  # retrieval found nothing relevant: correct refusal
        return mode == "llm" and is_refusal(answer)
    # expected == "answer"
    return mode in ("llm", "extractive") and not (mode == "llm" and is_refusal(answer))


def pct(numerator: int, denominator: int) -> Optional[float]:
    """Percentage rounded to one decimal, or None when there is nothing to score."""
    return round(100.0 * numerator / denominator, 1) if denominator else None
