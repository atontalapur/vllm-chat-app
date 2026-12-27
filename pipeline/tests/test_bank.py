"""The prompt bank loads, validates, and keeps its distance from the eval set."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.bank import bank  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BANKS = sorted((ROOT / "pipeline/bank").glob("worldcup-bank-v*.jsonl"))
EVAL_SET = ROOT / "pipeline/eval/worldcup-v1.jsonl"


def fact(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "wb-001",
        "prompts": ["Who won the 1979 final?", "Which side took the 1979 title?"],
        "must_include": ["West Indies"],
        "must_not_include": [],
        "judge": {"must_state": ["West Indies won"], "must_not_claim": []},
        "gold": "West Indies won the 1979 final.",
        "notes": "test",
    }
    return {**base, **overrides}


def write(tmp_path: Path, *facts: dict[str, Any]) -> Path:
    path = tmp_path / "bank.jsonl"
    path.write_text("".join(json.dumps(f) + "\n" for f in facts))
    return path


@pytest.mark.parametrize("path", BANKS, ids=lambda p: p.stem)
def test_the_checked_in_bank_is_valid_and_clear_of_the_eval_set(path: Path) -> None:
    assert bank.validate(path, EVAL_SET) == []


def test_v2_keeps_every_v1_fact_and_changes_only_the_two_corrected_ones() -> None:
    """A fact id must keep its meaning: run history is joined on it."""
    v1, v2 = (
        {f["id"]: f for f in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        for path in BANKS[:2]
    )

    assert set(v1) < set(v2)
    assert {i for i in v1 if v1[i] != v2[i]} == {"wb-003", "wb-005"}


def test_v3_only_adds_wordings_to_the_v2_facts() -> None:
    """Old prompts keep their letter, so `wb-004-b` means the same in every run."""
    v2, v3 = (
        {f["id"]: f for f in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        for path in BANKS[1:3]
    )

    assert set(v2) < set(v3)
    for key, old in v2.items():
        assert v3[key]["prompts"][: len(old["prompts"])] == old["prompts"]
        assert {**v3[key], "prompts": old["prompts"], "gold": old["gold"]} == old
    # Reworded because the rubric-v2 judge does not accept the old sentence.
    assert {k for k in v2 if v3[k]["gold"] != v2[k]["gold"]} == {"wb-005", "wb-157"}
    assert {len(f["prompts"]) for f in v3.values()} == {5}


def test_each_prompt_becomes_an_eval_schema_item() -> None:
    items = bank.expand(fact())

    assert [i["id"] for i in items] == ["wb-001-a", "wb-001-b"]
    assert items[1]["prompt"] == "Which side took the 1979 title?"
    assert items[0]["gold"] == items[1]["gold"]
    assert bank.fact_id("wb-001-b") == "wb-001"


def test_load_refuses_a_bank_with_errors(tmp_path: Path) -> None:
    """A bank that half loads would quietly shrink the training set."""
    path = write(tmp_path, fact(gold="Australia won."))

    with pytest.raises(bank.BankError, match="must_include"):
        bank.load(path)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"prompts": ["only one"]}, "prompts must be"),
        ({"prompts": ["Who won the 1979 final?", "who won the 1979 final"]}, "repeats"),
        ({"extra": 1}, "fields must be exactly"),
    ],
)
def test_validate_rejects(tmp_path: Path, overrides: dict[str, Any], expected: str) -> None:
    errors = bank.validate(write(tmp_path, fact(**overrides)))

    assert any(expected in e for e in errors), errors


def test_duplicate_fact_ids_are_rejected(tmp_path: Path) -> None:
    second = fact(prompts=["Name the 1979 champions.", "Champions in 1979?"])

    assert any("duplicate id" in e for e in bank.validate(write(tmp_path, fact(), second)))


def test_a_prompt_copied_from_the_eval_set_is_refused(tmp_path: Path) -> None:
    """The planted copy: the eval prompt with a word changed."""
    eval_set = tmp_path / "eval.jsonl"
    eval_set.write_text(
        json.dumps({"id": "wc-001", "prompt": "Who won the 1979 final, and by what margin?"}) + "\n"
    )
    copied = fact(prompts=["Who won the 1979 final, and by which margin?", "Champions in 1979?"])

    errors = bank.validate(write(tmp_path, copied), eval_set)

    assert any("wb-001-a overlaps eval item wc-001" in e for e in errors), errors


def test_the_same_question_about_another_year_is_a_different_question() -> None:
    """Otherwise every "who won the <year> final" in the bank would count as a
    copy of every one in the eval set."""
    a = "Who won the 2005 Women's World Cup final, and by what margin?"
    b = "Who won the 2017 Women's World Cup final, and by what margin?"

    assert bank.overlap(a, b) == 0.0
    assert bank.overlap(a, a) == 1.0
