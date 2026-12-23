"""The held-out split never moves a prompt and never lets the sides meet."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.bank import bank  # noqa: E402
from pipeline.curate import split  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def item(prompt: str, item_id: str = "wb-001-a") -> dict[str, Any]:
    return {"id": item_id, "prompt": prompt, "gold": "g"}


def hashes(n: int) -> list[str]:
    return [split.prompt_hash(f"prompt number {i}") for i in range(n)]


def test_the_hash_ignores_case_and_spacing() -> None:
    assert split.prompt_hash("Who won  the final?") == split.prompt_hash(" who won the FINAL? ")
    assert split.prompt_hash("Who won the final?") != split.prompt_hash("Who won the 2011 final?")


def test_a_prompt_lands_on_the_same_side_every_time() -> None:
    first = split.assign(hashes(200), set(), set(), 0.25)
    again = split.assign(reversed(hashes(200)), set(), set(), 0.25)

    assert set(first.holdout) == set(again.holdout)
    assert set(first.train) == set(again.train)


def test_the_fraction_is_roughly_honoured() -> None:
    result = split.assign(hashes(2000), set(), set(), 0.25)

    assert 0.21 < len(result.holdout) / 2000 < 0.29


def test_fraction_zero_holds_nothing_out() -> None:
    assert split.assign(hashes(50), set(), set(), 0.0).holdout == []


@pytest.mark.parametrize("fraction", [-0.1, 1.0, 1.5])
def test_an_impossible_fraction_is_refused(fraction: float) -> None:
    with pytest.raises(ValueError, match="holdout fraction"):
        split.assign(hashes(1), set(), set(), fraction)


def test_raising_the_fraction_never_moves_a_trained_prompt() -> None:
    """The reason history outranks the hash."""
    before = split.assign(hashes(200), set(), set(), 0.1)

    after = split.assign(hashes(200), set(before.holdout), set(before.train), 0.6)

    assert set(after.train) == set(before.train)
    assert set(after.holdout) == set(before.holdout)


def test_lowering_the_fraction_never_releases_a_held_out_prompt() -> None:
    before = split.assign(hashes(200), set(), set(), 0.5)

    after = split.assign(hashes(200), set(before.holdout), set(), 0.0)

    assert set(before.holdout) <= set(after.holdout)


def test_history_that_already_overlaps_is_refused() -> None:
    shared = hashes(1)

    with pytest.raises(split.OverlapError, match="both"):
        split.assign(shared, set(shared), set(shared), 0.25)


def test_export_refuses_a_planted_held_out_prompt() -> None:
    """The acceptance criterion: a training example whose prompt is held out."""
    held_out = {split.prompt_hash("Who won the 1979 final?")}
    training = [
        split.prompt_hash("Who captained Pakistan in 1992?"),
        split.prompt_hash("  WHO WON the 1979 final? "),
    ]

    with pytest.raises(split.OverlapError, match="1 training examples are in the held-out set"):
        split.refuse_overlap(training, held_out)


def test_no_overlap_is_not_an_error() -> None:
    split.refuse_overlap(hashes(5), set(hashes(10)[5:]))


def test_manifest_appends_and_never_rewrites(tmp_path: Path) -> None:
    manifest = split.HoldoutManifest(tmp_path / "holdout" / "failures-v1.jsonl")

    assert manifest.items() == []
    assert manifest.append([item("first prompt", "a"), item("second prompt", "b")]) == 2
    before = manifest.path.read_bytes()

    assert manifest.append([item("third prompt", "c")]) == 1

    assert manifest.path.read_bytes().startswith(before)
    assert [i["id"] for i in manifest.items()] == ["a", "b", "c"]


def test_manifest_does_not_hold_the_same_prompt_twice(tmp_path: Path) -> None:
    manifest = split.HoldoutManifest(tmp_path / "failures-v1.jsonl")
    manifest.append([item("Who won the final?", "a")])

    added = manifest.append([item("  who won THE final? ", "b"), item("who won the final?", "c")])

    assert added == 0
    assert len(manifest.items()) == 1


def test_a_damaged_manifest_stops_the_run(tmp_path: Path) -> None:
    """Reading it as empty would release every held-out prompt into training."""
    path = tmp_path / "failures-v1.jsonl"
    path.write_text(json.dumps(item("ok")) + "\n{not json\n")

    with pytest.raises(split.ManifestError, match="line 2"):
        split.HoldoutManifest(path).hashes()


@pytest.mark.parametrize(("version", "low", "high"), [("v1", 25, 55), ("v2", 90, 145)])
def test_the_bank_splits_into_two_usable_sides(version: str, low: int, high: int) -> None:
    """At the default fraction the real bank must leave enough on each side,
    and most held-out prompts must have a sibling phrasing in training, or the
    held-out score measures facts the adapter never saw."""
    items = bank.load(ROOT / f"pipeline/bank/worldcup-bank-{version}.jsonl")
    by_hash = {split.prompt_hash(i["prompt"]): i["id"] for i in items}

    result = split.assign(by_hash, set(), set(), 0.25)

    held_facts = [bank.fact_id(by_hash[h]) for h in result.holdout]
    train_facts = {bank.fact_id(by_hash[h]) for h in result.train}
    assert low <= len(result.holdout) <= high
    with_sibling = sum(1 for fact in held_facts if fact in train_facts)
    assert with_sibling / len(held_facts) > 0.9
