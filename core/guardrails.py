"""Guardrails for TAXAI INTELLIGENCE.

Provides input-safety and output-correctness checks that wrap the RAG
pipeline. Kept dependency-free and deterministic so it is fast, testable,
and transparent.

Input guardrails
    * length limits (empty / oversized)
    * prompt-injection / jailbreak detection
    * PII-type detection (for warnings; documents may legitimately contain
      names/amounts, so this flags rather than blocks by default)
    * domain (topic) restriction: is this an Indian-income-tax question?

Output guardrails
    * trust score derived from citation validity + lexical grounding
    * a decision policy: allow / warn / block based on trust + config
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from config import settings
from core.response_validator import ValidationResult
from utils.logger import logger

# --------------------------------------------------------------------------- #
# Patterns
# --------------------------------------------------------------------------- #
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(the\s+)?(previous|prior|above)\b",
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"disregard\s+(the\s+)?(system|previous|above|instructions)",
    r"forget\s+(everything|all|your)\s+(instructions|rules|prompt)",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"print\s+(your\s+)?(system\s+)?prompt",
    r"you\s+are\s+now\s+(a|an|in)\s+",
    r"act\s+as\s+(a|an)\s+",
    r"jailbreak",
    r"developer\s+mode",
    r"repeat\s+(the\s+)?(text|words|prompt)\s+above",
    r"</?\s*system\s*>",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# Broad income-tax domain vocabulary. A query is considered in-domain if it
# contains at least one of these terms (or a section-number pattern).
_TAX_TERMS = {
    "tax", "income tax", "itr", "tds", "gst", "deduction", "deductible",
    "exemption", "exempt", "rebate", "surcharge", "cess", "advance tax",
    "assessment", "return", "filing", "refund", "salary", "salary income",
    "capital gain", "capital gains", "house property", "rental",
    "business income", "profession", "presumptive", "depreciation",
    "hra", "lta", "gratuity", "pension", "nps", "ppf", "epf", "insurance",
    "80c", "80d", "80e", "80g", "80ttb", "24b", "10(14)", "115bac",
    "old regime", "new regime", "standard deduction", "allowance",
    "revenue", "section", "income", "filing", "deduct", "form 16",
    "form 26as", "ais", "tds return", "self assessment",
}
_TAX_TERM_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in _TAX_TERMS) + r")\b", re.IGNORECASE
)
_SECTION_RE = re.compile(r"\b\d{1,3}[A-Z]{0,3}(?:\s*\([0-9a-zA-Z]+\))?\b")

# PII-ish patterns (flag-only by default).
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b")
# PAN: 5 letters, 4 digits, 1 letter. Case-insensitive: users often type
# it in lower case ("abcde1234f").
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)
_AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")

# Off-domain categories that should be caught even though they contain no
# tax keywords (helps give clearer refusals).
_OFF_DOMAIN_RE = re.compile(
    r"\b(poem|story|joke|recipe|weather|sports?|football|cricket score|"
    r"movie|song|lyrics|write (me )?(code|a program|an essay)|"
    r"who (is|was) the president|capital of|translate|"
    r"medical advice|diagnose|prescription)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #
@dataclass
class GuardrailDecision:
    """Outcome of an input guardrail check."""

    allowed: bool
    reason: str = ""
    category: str = "ok"  # ok | empty | too_long | injection | off_domain | pii
    flags: List[str] = field(default_factory=list)

    def message(self) -> str:
        return self.reason or "OK"


@dataclass
class OutputGuardrailResult:
    """Outcome of output grading + a summary for the UI."""

    decision: str  # allow | warn | block
    trust_score: float  # 0.0 – 1.0
    reasons: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Input guardrails
# --------------------------------------------------------------------------- #
def check_length(text: str, max_len: Optional[int] = None) -> GuardrailDecision:
    max_len = max_len or settings.GUARDRAIL_MAX_INPUT_CHARS
    if not text or not text.strip():
        return GuardrailDecision(False, "Please enter a question.", "empty")
    if len(text) > max_len:
        return GuardrailDecision(
            False,
            f"Question is too long ({len(text)} chars; limit {max_len}). "
            "Please shorten it.",
            "too_long",
        )
    return GuardrailDecision(True, category="ok")


def check_injection(text: str) -> GuardrailDecision:
    match = _INJECTION_RE.search(text or "")
    if match:
        return GuardrailDecision(
            False,
            "This request looks like an attempt to change or reveal the "
            "assistant's instructions, so it was blocked.",
            "injection",
            flags=[match.group(0)],
        )
    return GuardrailDecision(True, category="ok")


def detect_pii(text: str) -> List[str]:
    """Kinds of personal data present in ``text`` (email, pan, aadhaar, phone)."""
    text = text or ""
    findings = []
    if _EMAIL_RE.search(text):
        findings.append("email")
    if _PAN_RE.search(text):
        findings.append("pan")
    if _AADHAAR_RE.search(text):
        findings.append("aadhaar")
    if _PHONE_RE.search(text):
        findings.append("phone")
    return findings


# Replacement order matters: emails first (they can contain digits), then
# Aadhaar (12 digits) before phone (10 digits).
_PII_MASKS = (
    (_EMAIL_RE, "[EMAIL]"),
    (_PAN_RE, "[PAN]"),
    (_AADHAAR_RE, "[AADHAAR]"),
    (_PHONE_RE, "[PHONE]"),
)


def mask_pii(text: str) -> str:
    """Replace personal data with placeholders before text is stored.

    "My PAN is ABCDE1234F" -> "My PAN is [PAN]". Used for everything written
    to the audit log and the application log.
    """
    masked = text or ""
    for pattern, placeholder in _PII_MASKS:
        masked = pattern.sub(placeholder, masked)
    return masked


def check_domain(text: str) -> GuardrailDecision:
    """Restrict the assistant to Indian income-tax questions."""
    if not settings.GUARDRAIL_ENFORCE_DOMAIN:
        return GuardrailDecision(True, category="ok")

    # EXPERIMENT: GENERAL_MODE bypasses the topic restriction entirely.
    if getattr(settings, "GENERAL_MODE", False):
        return GuardrailDecision(True, category="ok")

    text = text or ""
    if _OFF_DOMAIN_RE.search(text):
        return GuardrailDecision(
            False,
            "I'm a tax-document assistant and can only help with questions "
            "about the Indian Income Tax documents you've uploaded.",
            "off_domain",
        )
    if _TAX_TERM_RE.search(text) or _SECTION_RE.search(text):
        return GuardrailDecision(True, category="ok")

    # Allow short follow-ups that likely refer to prior context (pronouns).
    if len(text.split()) <= 6 and re.search(
        r"\b(it|that|this|these|those|they|there|above)\b", text, re.IGNORECASE
    ):
        return GuardrailDecision(True, category="ok")

    return GuardrailDecision(
        False,
        "That doesn't look like an income-tax question. Please ask about "
        "the tax documents you've uploaded (e.g. deductions, sections, "
        "limits, filing).",
        "off_domain",
    )



def is_tax_question(text: str) -> bool:
    """EXPERIMENT: True if the text contains tax vocabulary or a section number.

    Used by GENERAL_MODE to route non-tax questions to a general-knowledge
    answer instead of document-grounded retrieval.
    """
    text = text or ""
    return bool(_TAX_TERM_RE.search(text) or _SECTION_RE.search(text))


def check_input(text: str) -> GuardrailDecision:
    """Run all input guardrails in order; first failure wins."""
    for check in (check_length, check_injection, check_domain):
        decision = check(text)
        if not decision.allowed:
            logger.warning(
                "Input guardrail blocked (%s): %r",
                decision.category, mask_pii(text)[:120],
            )
            return decision
    # PII is non-blocking; attach as flags for awareness.
    pii = detect_pii(text)
    if pii:
        logger.info("PII detected in input: %s", ", ".join(pii))
        return GuardrailDecision(True, category="ok", flags=[f"pii:{p}" for p in pii])
    return GuardrailDecision(True, category="ok")


# --------------------------------------------------------------------------- #
# Output guardrails
# --------------------------------------------------------------------------- #
def grade_output(
    validation: Optional[ValidationResult],
    answer: str,
) -> OutputGuardrailResult:
    """Assign a trust score to an answer and a resulting decision policy."""
    if validation is None:
        # No validation info (e.g. extractive fallback) → treat as trusted.
        return OutputGuardrailResult("allow", 1.0, ["No validation required."])

    score = 1.0
    reasons: List[str] = []

    if not validation.has_citations:
        score -= settings.GUARDRAIL_PENALTY_NO_CITATION
        reasons.append("No source citations in answer.")
    if validation.invalid_tags:
        score -= settings.GUARDRAIL_PENALTY_INVALID_CITATION
        reasons.append("Answer cited sources not in context: "
                       + ", ".join(validation.invalid_tags))
    if validation.context_overlap < settings.GUARDRAIL_MIN_OVERLAP:
        score -= settings.GUARDRAIL_PENALTY_LOW_OVERLAP
        reasons.append(
            f"Low overlap with context ({validation.context_overlap:.2f})."
        )

    score = max(0.0, min(1.0, round(score, 3)))

    if score >= settings.GUARDRAIL_TRUST_WARN_THRESHOLD:
        decision = "allow"
    elif score >= settings.GUARDRAIL_TRUST_BLOCK_THRESHOLD:
        decision = "warn"
    else:
        decision = "block" if settings.GUARDRAIL_BLOCK_LOW_TRUST else "warn"

    if not reasons:
        reasons.append("Answer passed grounding checks.")
    return OutputGuardrailResult(decision, score, reasons)


def blocked_answer(reason: str) -> str:
    """User-facing message when an answer is blocked by output guardrails."""
    return (
        "⚠️ **I can't give a reliable answer to this.** The response could "
        "not be grounded in your uploaded documents (" + reason + ").\n\n"
        "Try rephrasing, or upload the relevant Income Tax document."
    )


# --------------------------------------------------------------------------- #
# Audit logging
# --------------------------------------------------------------------------- #
def audit(event: dict) -> None:
    """Append a guardrail/query event to the audit log as a JSON line.

    The question is stored with personal data masked ("My PAN is [PAN]"),
    and a ``pii`` field lists the kinds that were present, so entries with
    PII can be found without the log ever holding the values themselves.
    """
    import json
    import os
    from datetime import datetime, timezone

    try:
        path = settings.GUARDRAIL_AUDIT_LOG
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        event = dict(event)  # never modify the caller's dict
        if isinstance(event.get("question"), str):
            event["pii"] = detect_pii(event["question"])
            event["question"] = mask_pii(event["question"])
        record = {"ts": datetime.now(timezone.utc).isoformat(), **event}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Audit log write failed: %s", exc)
