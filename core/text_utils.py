"""Text cleaning and chunking utilities (pure functions, no heavy deps).

These helpers are intentionally dependency-free so they can be unit tested
without loading embedding models or vector databases.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

# One section id: "80C", "115BAC", "24(b)", "10(14)", "80CCD (1)".
_SECTION_ID = r"[0-9]{1,3}(?![0-9])[A-Z]{0,4}(?:\s*\([0-9a-zA-Z]+\))?(?![A-Za-z0-9])"
# A further id in a list must carry letters or a bracket ("80CCC", "10(14)"),
# so "Section 80C and 2 children" doesn't tag a section "2".
_SECTION_ID_MORE = (
    r"[0-9]{1,3}(?![0-9])(?:[A-Z]{1,4}(?:\s*\([0-9a-zA-Z]+\))?|\s*\([0-9a-zA-Z]+\))"
    r"(?![A-Za-z0-9])"
)
# A keyword followed by one id or a list of ids, e.g. "Section 80C",
# "Sec. 24(b)", "u/s 10(14)", "Sections 80C, 80DDB, 80TTA",
# "u/s 80C, 80CCC & 80CCD (1)".
_SECTION_RE = re.compile(
    rf"(?:\bsections?|\bsecs?\.?|\bu/s\.?)\s*"
    rf"({_SECTION_ID}(?:\s*(?:,|&|/|\band\b|\bor\b)\s*{_SECTION_ID_MORE})*)",
    re.IGNORECASE,
)
_SECTION_ID_RE = re.compile(_SECTION_ID, re.IGNORECASE)

# A bare section reference with no keyword, e.g. "80C", "80ttb", "10(14)".
# It must carry letters or a bracketed clause, so plain numbers ("50 lakh",
# "ITR 1", "AY 2026-27") never match. Only used for user questions.
_BARE_SECTION_RE = re.compile(
    r"(?<![\w(/-])([0-9]{1,3}(?:[A-Z]{1,4})?(?:\s*\([0-9A-Z]+\))?)(?![\w(])",
    re.IGNORECASE,
)
# Number suffixes that are not tax sections (ordinals, times, amounts).
_NOT_SECTION_SUFFIXES = {
    "st", "nd", "rd", "th", "am", "pm", "k", "l", "cr", "rs", "yr", "yrs",
    "lac", "lakh", "kg", "km", "gb", "mb",
}

_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")  # rejoin words split across lines


@dataclass
class Chunk:
    """A single retrievable unit of text plus provenance metadata."""

    text: str
    index: int
    source: str
    page: int | None = None
    section: str | None = None  # first section mentioned (kept for display)
    sections: List[str] = field(default_factory=list)  # every section mentioned

    def metadata(self) -> dict:
        """Flatten to a Chroma-friendly metadata dict (scalars only).

        Chroma metadata values must be scalars, so each section a chunk
        mentions becomes its own boolean flag, e.g. ``{"sec:80D": True}``.
        A filter on ``sec:80D`` then finds every chunk that mentions 80D,
        not only chunks where 80D happens to be the first section.
        """
        meta = {
            "source": self.source,
            "chunk_index": self.index,
        }
        if self.page is not None:
            meta["page"] = self.page
        if self.section:
            meta["section"] = self.section
        for sec in self.sections:
            meta[section_flag(sec)] = True
        return meta


def section_flag(section: str) -> str:
    """Metadata key that marks a chunk as mentioning ``section``."""
    return f"sec:{normalize_section(section)}"


def clean_text(raw: str) -> str:
    """Normalise extracted PDF text into clean, searchable prose."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    # Trim trailing spaces on each line.
    text = "\n".join(line.strip() for line in text.split("\n"))
    return text.strip()


def normalize_section(section: str) -> str:
    """Canonical form for section ids: upper case, no spaces ("24 (b)" -> "24(B)").

    Applied both when tagging chunks and when reading questions, so
    "section 80c" in a question matches "Section 80C" in a document.
    """
    return re.sub(r"\s+", "", section).upper()


def _bare_section(text: str) -> str | None:
    for match in _BARE_SECTION_RE.finditer(text):
        token = match.group(1)
        letters = re.sub(r"[^A-Za-z]", "", token.split("(")[0])
        if not letters and "(" not in token:
            continue  # plain number, not a section
        if letters.lower() in _NOT_SECTION_SUFFIXES:
            continue  # "1st", "10am", "50L", ...
        if re.search(r"\bform\s*$", text[: match.start()], re.IGNORECASE):
            continue  # "Form 26AS", "Form 16A" are forms, not sections
        return normalize_section(token)
    return None


def detect_sections(text: str) -> List[str]:
    """Every section referenced with a keyword, in order, without duplicates."""
    found: List[str] = []
    for match in _SECTION_RE.finditer(text or ""):
        for sid in _SECTION_ID_RE.finditer(match.group(1)):
            sec = normalize_section(sid.group(0))
            if sec not in found:
                found.append(sec)
    return found


def detect_section(text: str, allow_bare: bool = False) -> str | None:
    """Return the first tax section reference found in ``text`` (if any).

    By default a keyword is required ("Section 80C", "Sec. 24(b)",
    "u/s 10(14)"); this is used to tag document chunks, where bare numbers
    are too ambiguous. With ``allow_bare=True`` (used for user questions) a
    bare id such as "80C" or "10(14)" also counts.
    """
    text = text or ""
    sections = detect_sections(text)
    if sections:
        return sections[0]
    return _bare_section(text) if allow_bare else None


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
) -> List[str]:
    """Split ``text`` into overlapping character chunks on word boundaries.

    Guarantees:
      * No chunk exceeds ``chunk_size`` characters (except a single
        indivisible word longer than ``chunk_size``).
      * Consecutive chunks overlap by roughly ``overlap`` characters.
      * Empty/whitespace-only input yields an empty list.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    text = clean_text(text)
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        # Break on a word boundary *without* exceeding chunk_size: if the cut
        # lands mid-word, back up to the last space before ``end``.
        if end < length and text[end] != " ":
            last_space = text.rfind(" ", start, end)
            # Only back up if it doesn't collapse the chunk to near-nothing.
            if last_space > start:
                end = last_space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(
    pages: List[str],
    source: str,
    chunk_size: int = 800,
    overlap: int = 150,
) -> List[Chunk]:
    """Chunk a list of per-page texts, preserving page + section metadata."""
    result: List[Chunk] = []
    idx = 0
    for page_no, page_text in enumerate(pages, start=1):
        for piece in chunk_text(page_text, chunk_size, overlap):
            sections = detect_sections(piece)
            result.append(
                Chunk(
                    text=piece,
                    index=idx,
                    source=source,
                    page=page_no,
                    section=sections[0] if sections else None,
                    sections=sections,
                )
            )
            idx += 1
    return result

