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
from core.text_utils import detect_section
from core.vector_store import RetrievedChunk, VectorStore, get_vector_store
from utils.logger import logger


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
        section = detect_section(query) if use_section_filter else None

        if section:
            logger.info("Section-aware retrieval for section %s", section)
            try:
                hits = self._store.query(
                    query_embedding, top_k=top_k, where={"section": section}
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Section filter query failed: %s", exc)
                hits = []

        # Fall back to broad semantic search if filtering gave nothing useful.
        if not hits:
            hits = self._store.query(query_embedding, top_k=top_k)

        # Drop hits below the relevance floor; keep the best if all are low
        # so the caller can still show *something* and decide.
        strong = [h for h in hits if h.score >= settings.MIN_RELEVANCE_SCORE]
        if not strong and hits:
            strong = hits[:1]

        strong.sort(key=lambda h: h.score, reverse=True)
        logger.info(
            "Retrieved %d/%d hits (top score %.3f)",
            len(strong),
            len(hits),
            strong[0].score if strong else 0.0,
        )
        return strong
