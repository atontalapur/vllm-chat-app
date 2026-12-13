"""Export: versioned, cumulative, scrubbed, and never across the split."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.bank import bank  # noqa: E402
from pipeline.curate import export as ex  # noqa: E402
from pipeline.curate import split  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BANK = {i["id"]: i for i in bank.load(ROOT / "pipeline/bank/worldcup-bank-v1.jsonl")}
T0 = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
T1 = datetime(2026, 12, 9, 13, 0, 0, tzinfo=UTC)

Row = tuple[str, object, str, str | None, str]


def row(item_id: str, request_id: str | None = None, target: str | None = None) -> Row:
    item = BANK[item_id]
    messages = [{"role": "user", "content": item["prompt"]}]
    return (request_id or f"req-{item_id}", messages, target or item["gold"], item_id, "bank")


def rows_for(n: int) -> list[Row]:
    return [row(item_id) for item_id in list(BANK)[:n]]


def train_file(data_dir: Path, name: str) -> list[dict[str, Any]]:
    path = data_dir / "datasets" / name / "train.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_first_export_writes_a_hashed_dataset_and_a_holdout_file(tmp_path: Path) -> None:
    _, report = ex.export(rows_for(40), BANK, tmp_path, 0.25, T0)

    assert report["new_train_examples"] + report["new_holdout_items"] == 40
    assert report["new_holdout_items"] > 0
    name = report["dataset"]
    assert name.startswith("ds-20261209T120000Z-")
    manifest = json.loads((tmp_path / "datasets" / name / "manifest.json").read_text())
    raw = (tmp_path / "datasets" / name / "train.jsonl").read_bytes()
    # The acceptance criterion: the content hash is recorded and is real.
    assert manifest["train_sha256"] == ex.sha256_bytes(raw)
    assert name.endswith(manifest["train_sha256"][:8])
    assert manifest["examples"] == report["new_train_examples"]
    assert manifest["parent"] is None
    assert manifest["holdout"]["items"] == report["new_holdout_items"]


def test_a_dataset_is_readable_by_other_users(tmp_path: Path) -> None:
    """Later stages may run under another uid. mkdtemp's default is 0700."""
    _, report = ex.export(rows_for(40), BANK, tmp_path, 0.25, T0)

    mode = (tmp_path / "datasets" / report["dataset"]).stat().st_mode & 0o777
    assert mode == 0o755


def test_training_examples_are_chat_pairs_with_the_corrected_target(tmp_path: Path) -> None:
    _, report = ex.export(rows_for(40), BANK, tmp_path, 0.0, T0)

    first = train_file(tmp_path, report["dataset"])[0]
    item = BANK[first["meta"]["item_id"]]
    assert first["messages"] == [
        {"role": "user", "content": item["prompt"]},
        {"role": "assistant", "content": item["gold"]},
    ]
    assert first["meta"]["source"] == "bank"


def test_holdout_items_are_scoreable_eval_items(tmp_path: Path) -> None:
    ex.export(rows_for(40), BANK, tmp_path, 0.25, T0)

    held = split.HoldoutManifest(tmp_path / ex.HOLDOUT_FILE).items()
    assert set(held[0]) == {
        "id",
        "prompt",
        "must_include",
        "must_not_include",
        "judge",
        "gold",
        "notes",
    }
    assert held[0]["judge"] == BANK[held[0]["id"]]["judge"]


def test_the_two_sides_never_share_a_prompt(tmp_path: Path) -> None:
    _, report = ex.export(rows_for(162), BANK, tmp_path, 0.25, T0)

    trained = {e["meta"]["prompt_hash"] for e in train_file(tmp_path, report["dataset"])}
    held = split.HoldoutManifest(tmp_path / ex.HOLDOUT_FILE).hashes()
    assert trained and held
    assert not trained & held


def test_a_second_export_is_cumulative_and_names_its_parent(tmp_path: Path) -> None:
    _, first = ex.export(rows_for(40), BANK, tmp_path, 0.25, T0)

    _, second = ex.export(rows_for(80)[40:], BANK, tmp_path, 0.25, T1)

    assert second["parent"] == first["dataset"]
    assert second["dataset_examples"] == first["dataset_examples"] + second["new_train_examples"]
    # The first dataset is untouched.
    manifest = json.loads((tmp_path / "datasets" / first["dataset"] / "manifest.json").read_text())
    raw = (tmp_path / "datasets" / first["dataset"] / "train.jsonl").read_bytes()
    assert manifest["train_sha256"] == ex.sha256_bytes(raw)


def test_nothing_new_writes_no_dataset_but_still_accounts_for_the_traces(tmp_path: Path) -> None:
    ex.export(rows_for(40), BANK, tmp_path, 0.25, T0)
    again = [row(item_id, request_id=f"again-{item_id}") for item_id in list(BANK)[:40]]

    plan, report = ex.export(again, BANK, tmp_path, 0.25, T1)

    assert report["dataset"] is None
    assert report["new_holdout_items"] == 0
    assert report["skipped"] == {"prompt_already_exported": 40}
    assert len(plan.exported_request_ids) == 40
    assert len(list((tmp_path / "datasets").iterdir())) == 1


def test_changing_the_fraction_between_runs_moves_nothing(tmp_path: Path) -> None:
    _, first = ex.export(rows_for(60), BANK, tmp_path, 0.1, T0)
    held_before = split.HoldoutManifest(tmp_path / ex.HOLDOUT_FILE).hashes()

    _, second = ex.export(rows_for(120)[60:], BANK, tmp_path, 0.9, T1)

    trained = {e["meta"]["prompt_hash"] for e in train_file(tmp_path, second["dataset"])}
    first_trained = {e["meta"]["prompt_hash"] for e in train_file(tmp_path, first["dataset"])}
    assert first_trained <= trained
    assert not held_before & trained


def test_pii_is_scrubbed_from_prompt_and_target_and_counted(tmp_path: Path) -> None:
    rows: list[Row] = [
        (
            "r1",
            [{"role": "user", "content": "I am jo@example.com. Who won in 1979?"}],
            "West Indies. Call +1 415 555 0132.",
            None,
            "teacher",
        ),
    ]

    _, report = ex.export(rows, BANK, tmp_path, 0.0, T0)

    text = (tmp_path / "datasets" / report["dataset"] / "train.jsonl").read_text()
    assert "jo@example.com" not in text and "555 0132" not in text
    assert "[EMAIL]" in text and "[PHONE]" in text
    assert report["pii_scrubbed"] == {"email": 1, "phone": 1}


def test_a_planted_held_out_prompt_stops_the_export_before_any_write(tmp_path: Path) -> None:
    """A parent dataset that already contains a held-out prompt, which rules
    1 to 3 should never allow. The export must refuse and write nothing."""
    _, first = ex.export(rows_for(40), BANK, tmp_path, 0.0, T0)
    planted = train_file(tmp_path, first["dataset"])[0]["messages"][0]["content"]
    holdout = tmp_path / ex.HOLDOUT_FILE
    holdout.parent.mkdir(parents=True)
    holdout.write_text(json.dumps({"id": "x", "prompt": planted, "gold": "g"}) + "\n")
    before = holdout.read_bytes()

    with pytest.raises(split.OverlapError, match="held-out"):
        ex.export(rows_for(50)[40:], BANK, tmp_path, 0.0, T1)

    assert holdout.read_bytes() == before
    assert len(list((tmp_path / "datasets").iterdir())) == 1


def test_a_parent_that_no_longer_matches_its_hash_is_refused(tmp_path: Path) -> None:
    _, first = ex.export(rows_for(40), BANK, tmp_path, 0.25, T0)
    path = tmp_path / "datasets" / first["dataset"] / "train.jsonl"
    path.write_text(path.read_text() + "\n")

    with pytest.raises(ValueError, match="does not match its manifest hash"):
        ex.export(rows_for(80)[40:], BANK, tmp_path, 0.25, T1)


def test_multi_turn_rows_are_skipped_not_exported(tmp_path: Path) -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "who won?"},
    ]

    plan, report = ex.export([("r1", messages, "x", None, "teacher")], BANK, tmp_path, 0.0, T0)

    assert report["skipped"] == {"not_single_question": 1}
    assert plan.exported_request_ids == []


def test_the_same_content_hashes_the_same_whatever_the_key_order() -> None:
    a = ex.dumps_lines([{"b": 1, "a": 2}])
    b = ex.dumps_lines([{"a": 2, "b": 1}])

    assert ex.sha256_bytes(a) == ex.sha256_bytes(b)
