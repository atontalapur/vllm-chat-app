"""The registry's pure half: reading manifests off disk. The SQL and its
constraints are checked against a real Postgres in scripts/check-curation.sh."""

import json
from pathlib import Path

from pipeline import registry


def manifest(name: str, parent: str | None = None) -> dict:
    return {
        "name": name,
        "created_at": "2026-12-09T18:08:00+00:00",
        "parent": parent,
        "train_sha256": "a" * 64,
        "examples": 3,
        "new_examples": 2,
        "new_by_source": {"bank": 2},
        "pii_scrubbed": {},
        "holdout": {
            "path": "holdout/failures-v1.jsonl",
            "items": 1,
            "sha256": None,
            "fraction": 0.25,
        },
    }


def write(datasets: Path, m: dict) -> None:
    (datasets / m["name"]).mkdir(parents=True)
    (datasets / m["name"] / "manifest.json").write_text(json.dumps(m))


class FakeConn:
    def __init__(self, known: set[str]):
        self.known = known

    def execute(self, sql, row):
        new = row["name"] not in self.known
        self.known.add(row["name"])
        return type("Result", (), {"rowcount": int(new)})()


def test_a_manifest_becomes_a_row_with_the_holdout_flattened():
    row = registry.dataset_row(manifest("ds-a", parent="ds-0"))
    assert row == {
        "name": "ds-a",
        "train_sha256": "a" * 64,
        "parent": "ds-0",
        "examples": 3,
        "new_examples": 2,
        "holdout_items": 1,
        "holdout_sha256": None,
        "created_at": "2026-12-09T18:08:00+00:00",
    }


def test_no_datasets_directory_means_no_manifests(tmp_path):
    assert registry.manifests_on_disk(tmp_path / "datasets") == []


def test_manifests_come_back_parent_first(tmp_path):
    write(tmp_path, manifest("ds-20260102T000000Z-bbbbbbbb", parent="ds-20260101T000000Z-aaaaaaaa"))
    write(tmp_path, manifest("ds-20260101T000000Z-aaaaaaaa"))
    names = [m["name"] for m in registry.manifests_on_disk(tmp_path)]
    assert names == ["ds-20260101T000000Z-aaaaaaaa", "ds-20260102T000000Z-bbbbbbbb"]


def test_a_directory_without_a_manifest_is_skipped(tmp_path):
    (tmp_path / ".ds-staging").mkdir()
    write(tmp_path, manifest("ds-a"))
    assert [m["name"] for m in registry.manifests_on_disk(tmp_path)] == ["ds-a"]


def test_registering_counts_only_datasets_the_registry_lacked(tmp_path):
    write(tmp_path, manifest("ds-a"))
    write(tmp_path, manifest("ds-b", parent="ds-a"))
    conn = FakeConn(known={"ds-a"})
    assert registry.register_datasets(conn, tmp_path) == 1
    assert registry.register_datasets(conn, tmp_path) == 0
