"""Retrieval engine: semantic search with optional section-aware filtering.

Implements the retrieval strategy described in architecture.md:
  * Broad semantic search for general queries.
  * Section-aware metadata filtering when the user references tax sections.
  * Precision-first: broaden to unfiltered semantic search if filtering
    yields too few results.
"""
from __future__ import annotations

from typing import List, Optional

from config import settings
from core.embeddings import get_embedder
from core.text_utils import detect_section, section_flag
from core.vector_store import RetrievedChunk, VectorStore, get_vector_store
from utils.logger import logger


def section_filter(section: str) -> dict:
    """Chroma filter for chunks that mention ``section`` anywhere.

    Matches the per-section flag (``sec:80D``) and, for chunks ingested
    before flags existed, the single first-section field.
    """
    return {"$or": [{"section": section}, {section_flag(section): True}]}


class Retriever:
    def __init__(self, store: Optional[VectorStore] = None) -> None:
        self._store = store or get_vector_store()
        self._embedder = get_embedder()

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        use_section_filter: bool = True,
    ) -> List[RetrievedChunk]:
        query = (query or "").strip()
        if not query:
            return []

        top_k = top_k or settings.TOP_K
        query_embedding = self._embedder.embed_query(query)

        hits: List[RetrievedChunk] = []
        strong: List[RetrievedChunk] = []
        section = (
            detect_section(query, allow_bare=True) if use_section_filter else None
        )

        if section:
            logger.info("Section-aware retrieval for section %s", section)
            try:
                hits = self._store.query(
                    query_embedding, top_k=top_k, where=section_filter(section)
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Section filter query failed: %s", exc)
                hits = []
            strong = self._above_floor(hits)

        # Fall back to broad semantic search if filtering gave nothing useful.
        if not strong:
            hits = self._store.query(query_embedding, top_k=top_k)
            strong = self._above_floor(hits)

        strong.sort(key=lambda h: h.score, reverse=True)
        logger.info(
            "Retrieved %d/%d hits above %.2f (top raw score %.3f)",
            len(strong),
            len(hits),
            settings.MIN_RELEVANCE_SCORE,
            max((h.score for h in hits), default=0.0),
        )
        return strong

    @staticmethod
    def _above_floor(hits: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """Keep only hits at or above the relevance floor.

        Returning nothing is intentional: an empty result lets the pipeline
        say "not found in your documents" instead of grounding an answer on
        unrelated text.
        """
        return [h for h in hits if h.score >= settings.MIN_RELEVANCE_SCORE]
