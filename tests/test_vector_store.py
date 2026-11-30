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


class TestSimilarity:
    def test_cosine_distance_maps_to_cosine_similarity(self):
        from core.vector_store import _distance_to_similarity

        assert _distance_to_similarity(0.0) == 1.0   # identical
        assert _distance_to_similarity(1.0) == 0.0   # unrelated (orthogonal)
        assert _distance_to_similarity(0.3) == pytest.approx(0.7)
        assert _distance_to_similarity(1.6) == 0.0   # opposite, clamped
        assert _distance_to_similarity(None) == 0.0


class TestEmbeddingModelGuard:
    def _with_id(self, embedder, model_id):
        embedder.model_id = model_id
        return embedder

    def test_model_recorded_on_chunks(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(2), self._with_id(embedder, "model-a"))
        assert temp_store.stored_embedding_model() == "model-a"

    def test_mismatched_model_refused(self, temp_store, embedder):
        from core.vector_store import EmbeddingModelMismatch

        temp_store.add_chunks(_chunks(2), self._with_id(embedder, "model-a"))
        with pytest.raises(EmbeddingModelMismatch):
            temp_store.add_chunks(
                _chunks(1, source="e.pdf"), self._with_id(embedder, "model-b")
            )
        assert temp_store.count() == 2  # nothing written

    def test_same_model_allowed(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(2), self._with_id(embedder, "model-a"))
        temp_store.add_chunks(
            _chunks(1, source="e.pdf"), self._with_id(embedder, "model-a")
        )
        assert temp_store.count() == 3

    def test_empty_store_has_no_model(self, temp_store):
        assert temp_store.stored_embedding_model() is None


class TestReplaceSource:
    def test_reingest_shorter_version_leaves_no_stale_chunks(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(5, "a.pdf"), embedder)
        temp_store.add_chunks(_chunks(2, "a.pdf"), embedder)
        assert temp_store.source_count("a.pdf") == 2
        assert temp_store.count() == 2

    def test_other_sources_untouched(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(3, "a.pdf"), embedder)
        temp_store.add_chunks(_chunks(2, "b.pdf"), embedder)
        temp_store.add_chunks(_chunks(1, "a.pdf"), embedder)
        assert temp_store.source_count("a.pdf") == 1
        assert temp_store.source_count("b.pdf") == 2

    def test_failed_ingest_keeps_previous_version(self, temp_store, embedder):
        from core.vector_store import EmbeddingModelMismatch

        embedder.model_id = "model-a"
        temp_store.add_chunks(_chunks(3, "a.pdf"), embedder)
        embedder.model_id = "model-b"
        with pytest.raises(EmbeddingModelMismatch):
            temp_store.add_chunks(_chunks(1, "a.pdf"), embedder)
        assert temp_store.source_count("a.pdf") == 3

    def test_delete_source(self, temp_store, embedder):
        temp_store.add_chunks(_chunks(3, "a.pdf"), embedder)
        assert temp_store.delete_source("a.pdf") == 3
        assert temp_store.delete_source("missing.pdf") == 0
        assert temp_store.count() == 0


def test_section_filter_finds_non_first_section(temp_store, embedder):
    from core.retriever import section_filter
    from core.text_utils import build_chunks

    chunks = build_chunks(
        ["Section 80C allows 1,50,000. Section 80D allows 25,000 for insurance."],
        source="s.pdf",
    )
    temp_store.add_chunks(chunks, embedder)
    hits = temp_store.query(embedder.embed_query("health insurance"), top_k=3,
                            where=section_filter("80D"))
    assert len(hits) == 1  # 80D is the chunk's second section


def test_section_filter_still_matches_legacy_chunks(temp_store, embedder):
    from core.retriever import section_filter

    temp_store.add_chunks(_chunks(2), embedder)  # old style: section field only
    hits = temp_store.query(embedder.embed_query("deduction"), top_k=5,
                            where=section_filter("80C"))
    assert len(hits) == 2
