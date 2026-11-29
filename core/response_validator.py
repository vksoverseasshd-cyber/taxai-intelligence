"""Response grounding and validation.

Performs lightweight, deterministic checks on an LLM answer:
  * Whether any citation tags ([S1], ...) were emitted.
  * Whether those tags refer to sources actually provided.
  * Lexical overlap between the answer and the retrieved context, as a crude
    hallucination signal (flagging, not blocking).

This is intentionally heuristic — a real deployment would pair it with an
LLM-based faithfulness judge — but it is fast, explainable, and testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Set

from core.context_builder import BuiltContext

_CITE_RE = re.compile(r"\[S(\d+)\]")
_WORD_RE = re.compile(r"[a-zA-Z]{4,}")


@dataclass
class ValidationResult:
    has_citations: bool
    valid_citations: bool
    context_overlap: float
    cited_tags: List[str] = field(default_factory=list)
    invalid_tags: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_grounded(self) -> bool:
        return self.has_citations and self.valid_citations


def _tokenize(text: str) -> Set[str]:
    return {w.lower() for w in _WORD_RE.findall(text or "")}


def validate_answer(answer: str, built: BuiltContext) -> ValidationResult:
    answer = answer or ""
    provided_tags = {c["tag"] for c in built.citations}

    cited = {f"S{n}" for n in _CITE_RE.findall(answer)}
    invalid = sorted(cited - provided_tags)

    context_tokens = _tokenize(built.text)
    answer_tokens = _tokenize(answer)
    overlap = 0.0
    if answer_tokens:
        overlap = len(answer_tokens & context_tokens) / len(answer_tokens)

    warnings: List[str] = []
    if not cited:
        warnings.append("Answer contains no source citations.")
    if invalid:
        warnings.append(
            "Answer cites sources not present in context: " + ", ".join(invalid)
        )
    if overlap < 0.10 and answer_tokens:
        warnings.append(
            "Low lexical overlap with retrieved context; possible "
            "unsupported content."
        )

    return ValidationResult(
        has_citations=bool(cited),
        valid_citations=bool(cited) and not invalid,
        context_overlap=round(overlap, 3),
        cited_tags=sorted(cited),
        invalid_tags=invalid,
        warnings=warnings,
    )
