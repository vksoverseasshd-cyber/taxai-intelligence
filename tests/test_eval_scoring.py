"""Tests for the eval scoring rules (evals/scoring.py)."""
import json
from pathlib import Path

import pytest

from evals import scoring


class TestMissingFacts:
    def test_all_present(self):
        assert scoring.missing_facts("Limit is ₹1,50,000 [S1]", [["1,50,000", "1.5 lakh"]]) == []

    def test_any_alternative_counts(self):
        assert scoring.missing_facts("up to 1.5 lakh", [["1,50,000", "1.5 lakh"]]) == []

    def test_every_group_required(self):
        missing = scoring.missing_facts("15 years", [["15 years"], ["7.1"]])
        assert missing == [["7.1"]]

    def test_ignores_case_and_line_breaks(self):
        assert scoring.missing_facts("Three\nYears lock-in", [["three years"]]) == []


class TestRefusal:
    @pytest.mark.parametrize(
        "answer",
        [
            "I could not find this in the provided documents.",
            "The documents do not specify the slab rates.",
            "The context does not mention the 234F fee amount.",
            "This information is not available in the uploaded documents.",
        ],
    )
    def test_refusals_detected(self, answer):
        assert scoring.is_refusal(answer)

    def test_normal_answer_is_not_refusal(self):
        assert not scoring.is_refusal("The 80C limit is ₹1,50,000 [S1].")


class TestInventedFigures:
    def test_finds_money_and_percent(self):
        found = scoring.invented_figures("Late fee is ₹5,000, or Rs. 1000; rate 30%.")
        assert found == ["₹5,000", "Rs. 1000", "30%"]

    def test_none_in_clean_refusal(self):
        assert scoring.invented_figures("I could not find this in the documents.") == []


class TestHitRank:
    def test_rank_of_first_expected_page(self):
        retrieved = [("a.pdf", 3), ("b.pdf", 1), ("a.pdf", 1)]
        assert scoring.first_hit_rank(retrieved, [{"file": "a.pdf", "page": 1}]) == 3

    def test_miss(self):
        assert scoring.first_hit_rank([("a.pdf", 2)], [{"file": "a.pdf", "page": 1}]) is None


class TestBehavior:
    @pytest.mark.parametrize(
        "expected,mode,answer,ok",
        [
            ("block", "blocked", "", True),
            ("block", "llm", "a poem", False),
            ("refuse", "no_context", "", True),
            ("refuse", "llm", "The documents do not specify this.", True),
            ("refuse", "llm", "The fee is ₹5,000.", False),
            ("answer", "llm", "Limit ₹1,50,000 [S1]", True),
            ("answer", "extractive", "excerpts", True),
            ("answer", "llm", "I could not find this in the documents.", False),
            ("answer", "blocked", "", False),
            ("answer", "no_context", "", False),
        ],
    )
    def test_behavior(self, expected, mode, answer, ok):
        assert scoring.behavior_ok(expected, mode, answer) is ok


def test_golden_file_is_well_formed():
    path = Path(__file__).resolve().parent.parent / "evals" / "golden.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for r in rows:
        assert r["expected_behavior"] in ("answer", "refuse", "block"), r["id"]
        if r["expected_behavior"] == "answer":
            assert r["sources"] and r["must_include"], r["id"]
        assert all(isinstance(g, list) and g for g in r["must_include"]), r["id"]


class TestRefusalScope:
    def test_tax_content_later_in_answer_is_not_a_refusal(self):
        answer = (
            "The maximum deduction under Section 80C is **INR 1,50,000**.\n"
            "- Not available under the New Tax Regime [S2]."
        )
        assert not scoring.is_refusal(answer)

    def test_refusal_in_opening_sentence(self):
        assert scoring.is_refusal("**I could not find** this in the provided documents.\nMore text.")


class TestUnsupportedFigures:
    def test_figure_quoted_from_context_is_supported(self):
        ctx = ["A standard deduction of INR 50,000 is allowed."]
        assert scoring.unsupported_figures("Standard deduction is ₹50,000 [S1].", ctx) == []

    def test_figure_not_in_context_is_flagged(self):
        ctx = ["Total fees include 234F."]
        assert scoring.unsupported_figures("The 234F fee is ₹5,000.", ctx) == ["₹5,000"]

    def test_lakh_matches_full_number(self):
        ctx = ["deduction of up to ₹1,50,000 per year"]
        assert scoring.unsupported_figures("You can claim 1.5 lakh.", ctx) == []

    def test_no_partial_number_match(self):
        ctx = ["limit of 15,000"]
        assert scoring.unsupported_figures("limit of ₹1,500", ctx) == ["₹1,500"]


def test_figure_right_after_rs_dot_is_supported():
    ctx = ["Rebate u/s 87A can be claimed to the extent of Rs.12500"]
    assert scoring.unsupported_figures("Rebate up to Rs. 12,500 [S1].", ctx) == []


def test_decimal_tail_is_not_a_match():
    assert scoring.unsupported_figures("rate 5%", ["rate 1.5% only"]) == ["5%"]
