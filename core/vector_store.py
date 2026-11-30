"""ChromaDB-backed vector store wrapper.

Responsible for persisting chunk embeddings, upserting metadata, retrieving
by semantic similarity, and exposing lightweight collection statistics.

All direct Chroma API usage is confined to this module so the rest of the
application depends only on this small interface.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from config import settings
from utils.logger import logger


@dataclass
class RetrievedChunk:
    """A retrieval hit: text, metadata, and a normalised similarity score."""

    text: str
    metadata: Dict[str, Any]
    score: float

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", "unknown"))

    @property
    def page(self) -> Optional[int]:
        page = self.metadata.get("page")
        return int(page) if page is not None else None

    @property
    def section(self) -> Optional[str]:
        section = self.metadata.get("section")
        return str(section) if section else None


def _distance_to_similarity(distance: Optional[float]) -> float:
    """Convert a Chroma cosine distance to cosine similarity, clamped to [0, 1].

    Chroma's cosine distance is ``1 - cosine_similarity``, so the similarity
    is simply ``1 - distance``. Negative similarities (opposite meaning) are
    clamped to 0. Note: the earlier ``1 - distance / 2`` mapping scored
    completely unrelated text (cosine 0) as 0.5, which made any relevance
    threshold below 0.5 ineffective.
    """
    if distance is None:
        return 0.0
    sim = 1.0 - float(distance)
    return max(0.0, min(1.0, sim))


class EmbeddingModelMismatch(ValueError):
    """Raised when new vectors come from a different model than stored ones."""


def _chunk_id(source: str, chunk_index: int) -> str:
    raw = f"{source}::{chunk_index}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


class VectorStore:
    """Thin, testable wrapper around a persistent Chroma collection."""

    def __init__(
        self,
        persist_path: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.persist_path = persist_path or settings.VECTOR_DB_PATH
        self.collection_name = collection_name or settings.COLLECTION_NAME
        self._client = None
        self._collection = None

    # -- lazy chroma initialisation ----------------------------------------
    def _ensure(self):
        if self._collection is not None:
            return
        import chromadb

        self._client = chromadb.PersistentClient(path=self.persist_path)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore ready (collection=%s, path=%s)",
            self.collection_name,
            self.persist_path,
        )

    # -- write path ---------------------------------------------------------
    def add(
        self,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        """Upsert a batch of chunks. Idempotent: same id overwrites."""
        if not ids:
            return
        if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
            raise ValueError("ids/embeddings/documents/metadatas length mismatch")
        self._ensure()
        self._collection.upsert(
            ids=list(ids),
            embeddings=[list(e) for e in embeddings],
            documents=list(documents),
            metadatas=list(metadatas),
        )

    def add_chunks(self, chunks, embedder) -> int:
        """Convenience: embed ``Chunk`` objects and store them.

        Returns the number of chunks written.
        """
        if not chunks:
            return 0

        # Never mix vectors from different embedding models in one collection.
        model_id = getattr(embedder, "model_id", None)
        if model_id:
            stored = self.stored_embedding_model()
            if stored and stored != model_id:
                raise EmbeddingModelMismatch(
                    f"Knowledge base was built with embedding model '{stored}' "
                    f"but the current model is '{model_id}'. Vectors from "
                    "different models can't be compared. Fix the embedding "
                    "model, or reset the knowledge base and re-ingest."
                )

        seen: Dict[str, int] = {}
        ids: List[str] = []
        for chunk in chunks:
            base = _chunk_id(chunk.source, chunk.index)
            # Guard against duplicate ids inside a single batch.
            if base in seen:
                seen[base] += 1
                base = f"{base}-{seen[base]}"
            else:
                seen[base] = 0
            ids.append(base)
        embeddings = embedder.embed_documents([c.text for c in chunks])
        metadatas = [c.metadata() for c in chunks]
        if model_id:
            for meta in metadatas:
                meta["embedding_model"] = model_id
        documents = [c.text for c in chunks]

        # A source is replaced as a whole: drop its old chunks first so a
        # shorter new version leaves no stale chunks behind. This runs only
        # after the checks and embedding above have succeeded, so a failed
        # ingest never loses the previous version.
        for source in sorted({c.source for c in chunks}):
            removed = self.delete_source(source)
            if removed:
                logger.info("Replacing %s: removed %d old chunks", source, removed)

        self.add(ids, embeddings, documents, metadatas)
        logger.info("Stored %d chunks into vector store", len(ids))
        return len(ids)

    # -- read path ----------------------------------------------------------
    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int | None = None,
        where: Dict[str, Any] | None = None,
    ) -> List[RetrievedChunk]:
        self._ensure()
        n = top_k or settings.TOP_K
        result = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=n,
            where=where or None,
            include=["documents", "metadatas", "distances"],
        )

        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        hits: List[RetrievedChunk] = []
        for doc, meta, dist in zip(docs, metas, dists):
            hits.append(
                RetrievedChunk(
                    text=doc or "",
                    metadata=meta or {},
                    score=_distance_to_similarity(dist),
                )
            )
        return hits

    # -- admin / stats ------------------------------------------------------
    def count(self) -> int:
        self._ensure()
        return int(self._collection.count())

    def source_count(self, source: str) -> int:
        """Number of chunks currently stored for one source document."""
        self._ensure()
        data = self._collection.get(where={"source": source}, include=[])
        return len(data.get("ids") or [])

    def delete_source(self, source: str) -> int:
        """Remove every chunk of one source document; returns how many."""
        n = self.source_count(source)
        if n:
            self._collection.delete(where={"source": source})
        return n

    def stored_embedding_model(self) -> Optional[str]:
        """Embedding model recorded on existing chunks, if any.

        Returns None for an empty collection or for chunks ingested before
        the model was recorded (those can't be checked).
        """
        self._ensure()
        data = self._collection.get(limit=1, include=["metadatas"])
        metas = data.get("metadatas") or []
        if metas and metas[0]:
            model = metas[0].get("embedding_model")
            return str(model) if model else None
        return None

    def list_sources(self) -> List[str]:
        """Return the distinct document source names currently indexed."""
        self._ensure()
        data = self._collection.get(include=["metadatas"])
        metas = data.get("metadatas") or []
        return sorted({str(m.get("source")) for m in metas if m and m.get("source")})

    def reset(self) -> None:
        """Delete and recreate the collection (used by the UI 'clear' button)."""
        self._ensure()
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Vector store collection reset: %s", self.collection_name)


_default_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    """Process-wide default store (matches configured persist path)."""
    global _default_store
    if _default_store is None:
        _default_store = VectorStore()
    return _default_store
