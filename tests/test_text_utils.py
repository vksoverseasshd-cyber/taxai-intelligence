"""Unit tests for text cleaning, section detection, and chunking."""
import pytest

from core.text_utils import (
    Chunk,
    build_chunks,
    chunk_text,
    clean_text,
    detect_section,
)


class TestCleanText:
    def test_normalises_crlf_and_whitespace(self):
        raw = "Line one\r\nLine  two\t with   spaces\r\n\r\n\r\n\r\nEnd"
        cleaned = clean_text(raw)
        assert "\r" not in cleaned
        assert "  " not in cleaned
        assert "\n\n\n" not in cleaned

    def test_rejoins_hyphenated_linebreaks(self):
        assert clean_text("inter-\nnational") == "international"

    def test_empty(self):
        assert clean_text("") == ""
        assert clean_text("   ") == ""


class TestDetectSection:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("deduction under Section 80C applies", "80C"),
            ("as per Sec. 24(b) interest", "24(B)"),  # normalised to upper case
            ("deduction u/s 80d", "80D"),
            ("covered by section 10(14)", "10(14)"),
            ("relates to 115BAC regime", None),  # no 'section' keyword
            ("no section mentioned here", None),
        ],
    )
    def test_detect(self, text, expected):
        assert detect_section(text) == expected

    def test_first_match_wins(self):
        assert detect_section("Section 80C and Section 80D") == "80C"

    @pytest.mark.parametrize(
        "question,expected",
        [
            ("What is the 80c limit?", "80C"),
            ("80TTB for senior citizens", "80TTB"),
            ("exemption under 10(14)", "10(14)"),
            ("24(b) interest on home loan", "24(B)"),
            ("ITR 1 rules", None),
            ("income above 50 lakh", None),
            ("from 1st April", None),
            ("AY 2026-27 filing", None),
            ("Form 26AS mismatch", None),
        ],
    )
    def test_bare_sections_in_questions(self, question, expected):
        assert detect_section(question, allow_bare=True) == expected

    def test_question_and_document_forms_match(self):
        # The case of the question must not matter for the section filter.
        assert detect_section("section 80c", allow_bare=True) == detect_section(
            "Section 80C applies"
        )


class TestChunkText:
    def test_empty_returns_empty_list(self):
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_respects_chunk_size(self):
        text = "word " * 500
        chunks = chunk_text(text, chunk_size=200, overlap=50)
        assert chunks
        assert all(len(c) <= 200 for c in chunks)

    def test_overlap_creates_more_chunks_than_no_overlap(self):
        text = "The quick brown fox jumps over the lazy dog. " * 20
        with_overlap = chunk_text(text, chunk_size=120, overlap=40)
        no_overlap = chunk_text(text, chunk_size=120, overlap=0)
        assert len(with_overlap) >= len(no_overlap)

    def test_invalid_params_raise(self):
        with pytest.raises(ValueError):
            chunk_text("abc", chunk_size=0)
        with pytest.raises(ValueError):
            chunk_text("abc", chunk_size=100, overlap=100)

    def test_long_single_word_not_dropped(self):
        text = "a" * 50
        chunks = chunk_text(text, chunk_size=10, overlap=2)
        assert "".join(chunks).replace(" ", "").startswith("a")


class TestBuildChunks:
    def test_preserves_page_and_section_metadata(self):
        pages = [
            "Section 80C deduction for investments up to one lakh fifty thousand.",
            "Section 80D health insurance premium deduction for self and family.",
        ]
        chunks = build_chunks(pages, source="doc.pdf", chunk_size=200, overlap=20)
        assert len(chunks) >= 2
        assert chunks[0].page == 1
        assert chunks[0].section == "80C"
        assert chunks[-1].page == 2
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_indices_are_sequential(self):
        chunks = build_chunks(["one two three " * 50], "d.pdf", 100, 10)
        assert [c.index for c in chunks] == list(range(len(chunks)))

    def test_metadata_dict_has_scalars(self):
        chunks = build_chunks(["Section 80C text here"], "d.pdf", 100, 10)
        meta = chunks[0].metadata()
        assert meta["source"] == "d.pdf"
        assert isinstance(meta["chunk_index"], int)


class TestDetectSections:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Section 80C - Deductions. Section 80D - Health Insurance", ["80C", "80D"]),
            ("deductions (Sections 80C, 80DDB, 80TTA) apply", ["80C", "80DDB", "80TTA"]),
            ("claimed u/s 80C, 80CCC & 80CCD (1) cannot exceed", ["80C", "80CCC", "80CCD(1)"]),
            ("Section 80C and 2 children", ["80C"]),  # plain number is not a section
            ("Section 80C, 2026 rules", ["80C"]),
            ("Section 80C again and Section 80C", ["80C"]),  # no duplicates
            ("relates to 115BAC regime", []),  # no keyword
        ],
    )
    def test_detect_sections(self, text, expected):
        from core.text_utils import detect_sections

        assert detect_sections(text) == expected


def test_chunk_metadata_flags_every_section():
    from core.text_utils import build_chunks

    chunks = build_chunks(
        ["Section 80C allows 1,50,000. Section 80D allows 25,000 for health insurance."],
        source="s.pdf",
    )
    meta = chunks[0].metadata()
    assert meta["section"] == "80C"
    assert meta["sec:80C"] is True and meta["sec:80D"] is True
