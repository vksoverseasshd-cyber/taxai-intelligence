"""Tests for embeddings (including the hashing fallback)."""
import numpy as np

from core.embeddings import Embedder, _HashingEmbedder, get_embedder


def test_hashing_embedder_deterministic_and_normalised():
    emb = _HashingEmbedder()
    v1 = emb.encode("Section 80C deduction limit")
    v2 = emb.encode("Section 80C deduction limit")
    assert np.allclose(v1, v2)
    assert abs(np.linalg.norm(v1) - 1.0) < 1e-5
    assert v1.shape == (384,)


def test_hashing_embedder_batch_shape():
    emb = _HashingEmbedder()
    out = emb.encode(["a b c", "d e f"])
    assert out.shape == (2, 384)


def test_embedder_is_singleton():
    assert Embedder() is Embedder()
    assert get_embedder() is get_embedder()


def test_embed_documents_empty():
    emb = get_embedder()
    assert emb.embed_documents([]) == []


def test_embed_query_returns_vector():
    emb = get_embedder()
    vec = emb.embed_query("What is section 80C?")
    assert isinstance(vec, list)
    assert len(vec) > 0
    assert all(isinstance(x, float) for x in vec[:5])


def test_embed_documents_matches_query_dim():
    emb = get_embedder()
    docs = emb.embed_documents(["one", "two"])
    query = emb.embed_query("one")
    assert len(docs[0]) == len(query)
