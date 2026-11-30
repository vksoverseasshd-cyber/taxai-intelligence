"""Tests for retriever, context builder, and response validator."""
from core.context_builder import build_context
from core.response_validator import validate_answer
from core.retriever import Retriever
from core.vector_store import RetrievedChunk


def _hit(text="Section 80C allows a deduction.", page=1, section="80C", score=0.8):
    meta = {"source": "doc.pdf"}
    if page is not None:
        meta["page"] = page
    if section is not None:
        meta["section"] = section
    return RetrievedChunk(text=text, metadata=meta, score=score)


class TestRetriever:
    def test_empty_query_returns_empty(self, temp_store):
        r = Retriever(store=temp_store)
        assert r.retrieve("") == []

    def test_no_documents_returns_empty(self, temp_store):
        r = Retriever(store=temp_store)
        assert r.retrieve("what is section 80C") == []


class TestContextBuilder:
    def test_empty_chunks(self):
        built = build_context([])
        assert built.is_empty
        assert built.citations == []

    def test_citations_labelled_sequentially(self):
        built = build_context([_hit(), _hit(page=2), _hit(page=3)])
        assert [c["tag"] for c in built.citations] == ["S1", "S2", "S3"]
        assert "[S1]" in built.text
        assert "doc.pdf" in built.text

    def test_char_budget_respected(self):
        big = _hit(text="x" * 5000)
        built = build_context([big], max_chars=100)
        assert len(built.text) <= 200  # first block truncated to budget
        assert len(built.used_chunks) == 1

    def test_stops_when_budget_exhausted(self):
        hits = [_hit(text="word " * 200) for _ in range(10)]
        built = build_context(hits, max_chars=800)
        assert len(built.used_chunks) < 10


class TestValidator:
    def test_valid_citation_and_overlap(self):
        built = build_context([_hit(text="Section 80C allows a deduction of one lakh fifty thousand.")])
        answer = "Under Section 80C the deduction is one lakh fifty thousand [S1]."
        result = validate_answer(answer, built)
        assert result.has_citations
        assert result.valid_citations
        assert result.is_grounded
        assert result.warnings == []

    def test_missing_citation_warns(self):
        built = build_context([_hit()])
        result = validate_answer("Some answer without citations.", built)
        assert not result.has_citations
        assert any("no source citations" in w.lower() for w in result.warnings)

    def test_invalid_citation_detected(self):
        built = build_context([_hit()])
        result = validate_answer("Answer [S9].", built)
        assert "S9" in result.invalid_tags
        assert not result.valid_citations

    def test_low_overlap_flagged(self):
        built = build_context([_hit(text="completely unrelated context words here")])
        result = validate_answer("Zebra quantum xylophone [S1].", built)
        assert any("overlap" in w.lower() for w in result.warnings)


class _StubStore:
    """Returns canned hits; records the filters it was queried with."""

    def __init__(self, filtered, broad):
        self._filtered, self._broad, self.calls = filtered, broad, []

    def query(self, embedding, top_k=None, where=None):
        self.calls.append(where)
        return list(self._filtered if where else self._broad)


class TestRelevanceFloor:
    def test_weak_hits_are_dropped(self, monkeypatch):
        from core import retriever as rmod

        monkeypatch.setattr(rmod.settings, "MIN_RELEVANCE_SCORE", 0.35)
        store = _StubStore([], [_hit(score=0.10), _hit(score=0.20)])
        assert Retriever(store=store).retrieve("capital of France") == []

    def test_strong_hits_kept_sorted(self, monkeypatch):
        from core import retriever as rmod

        monkeypatch.setattr(rmod.settings, "MIN_RELEVANCE_SCORE", 0.35)
        store = _StubStore([], [_hit(score=0.5), _hit(score=0.2), _hit(score=0.7)])
        hits = Retriever(store=store).retrieve("deduction limit")
        assert [h.score for h in hits] == [0.7, 0.5]

    def test_weak_section_hits_fall_back_to_broad(self, monkeypatch):
        from core import retriever as rmod

        monkeypatch.setattr(rmod.settings, "MIN_RELEVANCE_SCORE", 0.35)
        store = _StubStore([_hit(score=0.1)], [_hit(score=0.6)])
        hits = Retriever(store=store).retrieve("Section 80C limit")
        assert [h.score for h in hits] == [0.6]
        from core.retriever import section_filter

        assert store.calls == [section_filter("80C"), None]
