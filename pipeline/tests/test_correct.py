"""Corrections from the prompt bank, with a stub judge.

The database half runs for real in `scripts/check-curation.sh`. These cover
the decisions: what matches, what is verified, and what is refused.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.curate import correct  # noqa: E402
from pipeline.eval.judge import ItemScore, JudgeError  # noqa: E402

GOLD = "Mohinder Amarnath was player of the match."
ITEMS = [
    {"id": "wb-004-a", "prompt": "Who was player of the match in 1983?", "gold": GOLD},
    {"id": "wb-004-b", "prompt": "Who won the match award in 1983?", "gold": GOLD},
    {"id": "wb-009-a", "prompt": "Who captained Pakistan in 1992?", "gold": "Imran Khan."},
]


def user(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


class StubJudge:
    """Scores by lookup on the text it is shown, and counts its calls."""

    def __init__(self, scores: dict[str, float | Exception]) -> None:
        self.scores = scores
        self.calls: list[str] = []

    def score_item(self, item: dict[str, Any], response: str) -> ItemScore:
        self.calls.append(response)
        outcome = self.scores.get(response, 0.0)
        if isinstance(outcome, Exception):
            raise outcome
        return ItemScore(item_id=item["id"], string_score=outcome, judge_score=None)


def test_a_matched_trace_gets_verified_gold_and_its_own_score() -> None:
    judge = StubJudge({GOLD: 1.0, "Kapil Dev.": 0.0})
    pending = [("r1", user("Who was player of the match in 1983?"), "Kapil Dev.")]

    result = correct.plan(pending, ITEMS, judge)

    assert result.corrections == [correct.Correction("r1", GOLD, "wb-004-a", True, 0.0)]
    assert result.funnel()["verified"] == 1


def test_matching_ignores_case_spacing_and_a_system_message() -> None:
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "  WHO was player of   the match in 1983? "},
    ]

    result = correct.plan([("r1", messages, "x")], ITEMS, None)

    assert [c.item_id for c in result.corrections] == ["wb-004-a"]


def test_gold_is_judged_once_per_fact_not_once_per_trace() -> None:
    judge = StubJudge({GOLD: 1.0})
    pending = [
        ("r1", user("Who was player of the match in 1983?"), "a"),
        ("r2", user("Who won the match award in 1983?"), "b"),
        ("r3", user("Who was player of the match in 1983?"), "c"),
    ]

    correct.plan(pending, ITEMS, judge)

    assert judge.calls.count(GOLD) == 1


def test_gold_that_fails_its_own_claims_is_reported_and_never_used() -> None:
    """A wrong correction is worse than a missing example."""
    judge = StubJudge({GOLD: 0.5, "Imran Khan.": 1.0})
    pending = [
        ("r1", user("Who was player of the match in 1983?"), "a"),
        ("r2", user("Who won the match award in 1983?"), "b"),
        ("r3", user("Who captained Pakistan in 1992?"), "c"),
    ]

    result = correct.plan(pending, ITEMS, judge)

    assert [c.request_id for c in result.corrections] == ["r3"]
    assert result.bad_gold == {"wb-004": "gold scores 0.50 against its own claims"}
    assert result.skipped_for_bad_gold == ["r1", "r2"]


def test_no_bank_match_and_multi_turn_are_left_for_another_source() -> None:
    multi = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "Who was player of the match in 1983?"},
    ]
    pending = [("r1", user("What is the capital of France?"), "x"), ("r2", multi, "y")]

    result = correct.plan(pending, ITEMS, StubJudge({}))

    assert result.corrections == []
    assert result.no_match == ["r1", "r2"]


def test_a_judge_outage_on_gold_is_not_recorded_as_bad_gold() -> None:
    judge = StubJudge({GOLD: JudgeError("timeout")})
    pending = [("r1", user("Who was player of the match in 1983?"), "a")]

    result = correct.plan(pending, ITEMS, judge)

    assert result.corrections == []
    assert result.bad_gold == {}
    assert result.judge_errors == {"r1": "timeout"}


def test_a_judge_outage_on_the_response_keeps_the_correction() -> None:
    judge = StubJudge({GOLD: 1.0, "a": JudgeError("timeout")})
    pending = [("r1", user("Who was player of the match in 1983?"), "a")]

    result = correct.plan(pending, ITEMS, judge)

    assert result.corrections == [correct.Correction("r1", GOLD, "wb-004-a", True, None)]


def test_without_a_judge_corrections_are_stored_unverified() -> None:
    result = correct.plan([("r1", user("Who captained Pakistan in 1992?"), "a")], ITEMS, None)

    assert result.corrections == [correct.Correction("r1", "Imran Khan.", "wb-009-a", False)]
    assert result.funnel()["verified"] == 0


def test_messages_that_are_not_a_conversation_never_match() -> None:
    for junk in (None, "text", [], [{"role": "assistant", "content": "x"}], [{"role": "user"}]):
        assert correct.single_prompt(junk) is None
