"""Embedding generation.

Primary engine: sentence-transformers (all-MiniLM-L6-v2, 384-dim).
A deterministic hashing fallback is provided so the pipeline and tests can
run in constrained environments without downloading model weights. The
fallback is *only* used when the primary model cannot be loaded, and this
is logged loudly, because retrieval quality depends on real embeddings.
"""
from __future__ import annotations

import hashlib
from typing import List, Sequence

import numpy as np

from config import settings
from utils.logger import logger


HASHING_MODEL_ID = "hashing-fallback"


class _HashingEmbedder:
    """Deterministic bag-of-words hashing embedder (fallback only)."""

    dim = 384

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = text.lower().split()
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def encode(self, texts, batch_size: int = 32,
               convert_to_numpy: bool = True, normalize_embeddings: bool = True,
               show_progress_bar: bool = False):
        if isinstance(texts, str):
            return self._embed_one(texts)
        return np.vstack([self._embed_one(t) for t in texts])


class Embedder:
    """Lazy, process-cached embedding model wrapper."""

    _instance: "Embedder | None" = None
    _model = None
    _is_fallback = False

    def __new__(cls, *args, **kwargs):  # process-wide singleton
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
            self._model = SentenceTransformer(settings.EMBEDDING_MODEL)
            self._is_fallback = False
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to load sentence-transformers (%s). "
                "Falling back to hashing embedder. Retrieval quality "
                "will be degraded.",
                exc,
            )
            self._model = _HashingEmbedder()
            self._is_fallback = True

    @property
    def using_fallback(self) -> bool:
        return self._is_fallback

    @property
    def model_id(self) -> str:
        """Identifier of the model that actually produces the vectors.

        Stored with every chunk so vectors from different models are never
        mixed in one collection (they share a dimension, so Chroma would not
        notice on its own).
        """
        self._load()
        return HASHING_MODEL_ID if self._is_fallback else settings.EMBEDDING_MODEL

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        self._load()
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in np.asarray(vectors)]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


def get_embedder() -> Embedder:
    return Embedder()
