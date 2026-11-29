"""Context builder: turn retrieved chunks into a bounded, cited prompt block.

Each retrieved chunk is labelled with a citation tag like ``[S1]`` that the
LLM is instructed to reuse, enabling source transparency in answers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from config import settings
from core.vector_store import RetrievedChunk


@dataclass
class BuiltContext:
    text: str
    citations: List[dict]  # index-aligned with [S1], [S2], ...
    used_chunks: List[RetrievedChunk]

    @property
    def is_empty(self) -> bool:
        return not self.used_chunks


def build_context(
    chunks: List[RetrievedChunk],
    max_chars: int | None = None,
) -> BuiltContext:
    """Assemble a citation-labelled context string within a char budget."""
    max_chars = max_chars or settings.MAX_CONTEXT_CHARS
    blocks: List[str] = []
    citations: List[dict] = []
    used: List[RetrievedChunk] = []
    budget = max_chars

    for chunk in chunks:
        loc = []
        if chunk.page is not None:
            loc.append(f"p.{chunk.page}")
        if chunk.section:
            loc.append(f"Sec {chunk.section}")
        header_bits = [f"Source: {chunk.source}"]
        if loc:
            header_bits.append(", ".join(loc))
        header = " | ".join(header_bits)

        n = len(citations) + 1
        block = f"[S{n}] ({header})\n{chunk.text.strip()}"

        if len(block) > budget:
            if not used:  # always include at least a truncated first block
                block = block[:budget]
            else:
                break
        blocks.append(block)
        budget -= len(block)
        used.append(chunk)
        citations.append(
            {
                "tag": f"S{n}",
                "source": chunk.source,
                "page": chunk.page,
                "section": chunk.section,
                "score": round(chunk.score, 4),
            }
        )
        if budget <= 0:
            break

    return BuiltContext(
        text="\n\n".join(blocks),
        citations=citations,
        used_chunks=used,
    )
