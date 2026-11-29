"""Tests for the ChromaDB vector store wrapper."""
import pytest

from core.text_utils import Chunk


def _chunks(n=3, source="d.pdf"):
    return [
        Chunk(
            text=f"Section 80C chunk number {i} about deductions and limits.",
            index=i,
            source=source,
            page=i + 1,
            section="80C",
        )
        for i in range(n)
    ]


@pytest.fixture()
def embedder():
    # Use the hashing fallback for speed/determinism in unit tests.
    from core.embeddings import _HashingEmbedder

    class _Wrap:
        using_fallback = True

        def embed_documents(self, texts):
            return _HashingEmbedder().encode(texts).tolist()

        def embed_query(self, text):
            return _HashingEmbedder().encode(text).tolist()

    return _Wrap()


class TestVectorStore:
    def test_empty_on_init(self, temp_store):
        assert temp_store.count() == 0

    def test_add_chunks_and_count(self, temp_store, embedder):
        written = temp_store.add_chunks(_chunks(3), embedder)
        assert written == 3
        assert temp_store.count() == 3

    def test_query_returns_hits_with_scores(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(3), embedder)
        hits = temp_store.query(embedder.embed_query("Section 80C"), top_k=2)
        assert len(hits) == 2
        assert all(0.0 <= h.score <= 1.0 for h in hits)
        assert all(h.source == "d.pdf" for h in hits)

    def test_query_with_metadata_filter(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(2), embedder)
        hits = temp_store.query(
            embedder.embed_query("deduction"), top_k=5, where={"section": "80C"}
        )
        assert hits
        assert all(h.metadata.get("section") == "80C" for h in hits)

    def test_list_sources(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(2, "a.pdf"), embedder)
        temp_store.add_chunks(_chunks(2, "b.pdf"), embedder)
        assert temp_store.list_sources() == ["a.pdf", "b.pdf"]

    def test_upsert_is_idempotent(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(2), embedder)
        # Re-adding identical chunks should not double the count.
        temp_store.add_chunks(_chunks(2), embedder)
        assert temp_store.count() == 2

    def test_reset_clears(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(2), embedder)
        temp_store.reset()
        assert temp_store.count() == 0

    def test_add_length_mismatch_raises(self, temp_store):
        with pytest.raises(ValueError):
            temp_store.add(["id1"], [[0.0]], ["doc"], [])

    def test_empty_add_is_noop(self, temp_store):
        temp_store.add([], [], [], [])
        assert temp_store.count() == 0
