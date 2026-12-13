"""The run registry: the SQL every batch job uses to record what it did.

Tables are in `pipeline/db/migrations/0007_run_registry.sql`. Functions take
an open psycopg connection, so this module imports nothing outside the
standard library and the callers decide when to commit.

The files under `data/` are the source of truth for a dataset or an adapter:
each carries a manifest with its own hash. The registry is the index over
them, and the place for things that are not files: runs, gate decisions and
what is being served.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REGISTER_DATASET = """
INSERT INTO datasets
    (name, train_sha256, parent, examples, new_examples, holdout_items, holdout_sha256, created_at)
VALUES (%(name)s, %(train_sha256)s, %(parent)s, %(examples)s, %(new_examples)s,
        %(holdout_items)s, %(holdout_sha256)s, %(created_at)s)
ON CONFLICT (name) DO NOTHING
"""


def dataset_row(manifest: dict[str, Any]) -> dict[str, Any]:
    """A dataset's manifest.json as a `datasets` row."""
    return {
        "name": manifest["name"],
        "train_sha256": manifest["train_sha256"],
        "parent": manifest["parent"],
        "examples": manifest["examples"],
        "new_examples": manifest["new_examples"],
        "holdout_items": manifest["holdout"]["items"],
        "holdout_sha256": manifest["holdout"]["sha256"],
        "created_at": manifest["created_at"],
    }


def manifests_on_disk(datasets_dir: Path) -> list[dict[str, Any]]:
    """Every dataset manifest, oldest first, so a parent is always registered
    before the dataset that names it."""
    if not datasets_dir.is_dir():
        return []
    paths = sorted(p / "manifest.json" for p in datasets_dir.iterdir())
    return [json.loads(p.read_text()) for p in paths if p.is_file()]


def register_datasets(conn: Any, datasets_dir: Path) -> int:
    """Record every dataset on disk that the registry does not have yet.

    Called by export after it writes, and safe to call at any time: a dataset
    written by a run that died before reaching the database is picked up by
    the next one. Returns how many rows were added.
    """
    added = 0
    for manifest in manifests_on_disk(datasets_dir):
        added += conn.execute(REGISTER_DATASET, dataset_row(manifest)).rowcount
    return added


START_RUN = """
INSERT INTO training_runs (dataset, base_model, hyperparameters)
VALUES (%s, %s, %s::jsonb)
RETURNING id
"""

# `status = 'running'` in the WHERE: a run is closed once.
FINISH_RUN = """
UPDATE training_runs
SET status = 'succeeded', finished_at = now(), wall_clock_s = %s, gpu_cost_usd = %s
WHERE id = %s AND status = 'running'
"""

FAIL_RUN = """
UPDATE training_runs
SET status = 'failed', finished_at = now(), error = %s
WHERE id = %s AND status = 'running'
"""

REGISTER_ADAPTER = """
INSERT INTO adapters (name, run_id, path, sha256, created_at)
VALUES (%s, %s, %s, %s, %s)
"""

# Long enough for the last line of a traceback, short enough to read in psql.
ERROR_CHARS = 500


def gpu_cost(wall_clock_s: float, usd_per_hour: float | None) -> float | None:
    """What the run cost at the box's hourly price, or None when no price is
    configured. A guess is worse than a blank."""
    if usd_per_hour is None:
        return None
    return round(wall_clock_s / 3600 * usd_per_hour, 4)


def start_run(conn: Any, dataset: str, base_model: str, hyperparameters: dict[str, Any]) -> int:
    """Open a training run. Fails if the dataset is not registered."""
    row = conn.execute(START_RUN, (dataset, base_model, json.dumps(hyperparameters))).fetchone()
    return int(row[0])


def fail_run(conn: Any, run_id: int, error: str) -> None:
    conn.execute(FAIL_RUN, (error[-ERROR_CHARS:], run_id))


def finish_run(conn: Any, run_id: int, manifest: dict[str, Any], adapter_path: str) -> None:
    """Close a run and record its adapter, together or not at all."""
    metrics = manifest["metrics"]
    with conn.transaction():
        conn.execute(FINISH_RUN, (metrics["wall_clock_s"], metrics.get("gpu_cost_usd"), run_id))
        conn.execute(
            REGISTER_ADAPTER,
            (manifest["name"], run_id, adapter_path, manifest["sha256"], manifest["created_at"]),
        )
