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


# The newest adapter nobody has gated. An adapter is gated once: a decision
# is a record, and a second opinion would be a second row to choose between.
NEXT_CANDIDATE = """
SELECT a.name FROM adapters a
WHERE NOT EXISTS (SELECT 1 FROM gate_decisions g WHERE g.adapter = a.name)
ORDER BY a.created_at DESC, a.name DESC
LIMIT 1
"""

# What is served: the newest promotions row. No row, or a null adapter,
# means the base model.
SERVED_ADAPTER = "SELECT adapter FROM promotions ORDER BY id DESC LIMIT 1"

RECORD_DECISION = """
INSERT INTO gate_decisions (adapter, baseline, decision, reason, heldout, regression, target)
VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb)
RETURNING id
"""


def next_candidate(conn: Any) -> str | None:
    row = conn.execute(NEXT_CANDIDATE).fetchone()
    return str(row[0]) if row else None


def served_adapter(conn: Any) -> str | None:
    """The adapter being served, or None for the base model."""
    row = conn.execute(SERVED_ADAPTER).fetchone()
    return str(row[0]) if row and row[0] is not None else None


def record_decision(
    conn: Any,
    adapter: str,
    baseline: str | None,
    decision: str,
    reason: str,
    heldout: dict[str, Any],
    regression: dict[str, Any],
    target: dict[str, Any] | None,
) -> int:
    params = (
        adapter,
        baseline,
        decision,
        reason,
        json.dumps(heldout),
        json.dumps(regression),
        json.dumps(target) if target is not None else None,
    )
    return int(conn.execute(RECORD_DECISION, params).fetchone()[0])


LATEST_DECISION = (
    "SELECT id, adapter, decision, reason FROM gate_decisions ORDER BY id DESC LIMIT 1"
)

CURRENT_PROMOTION = "SELECT id, kind, adapter, previous FROM promotions ORDER BY id DESC LIMIT 1"

DECISION_WAS_PROMOTED = "SELECT 1 FROM promotions WHERE gate_decision = %s LIMIT 1"

RECORD_PROMOTION = """
INSERT INTO promotions (kind, adapter, previous, gate_decision)
VALUES (%s, %s, %s, %s)
RETURNING id
"""


def latest_decision(conn: Any) -> dict[str, Any] | None:
    row = conn.execute(LATEST_DECISION).fetchone()
    if row is None:
        return None
    return {"id": row[0], "adapter": row[1], "decision": row[2], "reason": row[3]}


def current_promotion(conn: Any) -> dict[str, Any] | None:
    """The newest promotions row: what is served and what it replaced."""
    row = conn.execute(CURRENT_PROMOTION).fetchone()
    if row is None:
        return None
    return {"id": row[0], "kind": row[1], "adapter": row[2], "previous": row[3]}


def decision_was_promoted(conn: Any, decision_id: int) -> bool:
    return conn.execute(DECISION_WAS_PROMOTED, (decision_id,)).fetchone() is not None


def record_promotion(
    conn: Any, kind: str, adapter: str | None, previous: str | None, gate_decision: int | None
) -> int:
    row = conn.execute(RECORD_PROMOTION, (kind, adapter, previous, gate_decision)).fetchone()
    return int(row[0])
