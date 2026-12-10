"""Export: turn corrected traces into a versioned dataset and a held-out set.

    make curate

Takes every selected trace that has a verified correction and:

1. scrubs PII from the prompt and the target (`pii.py`)
2. decides each prompt's side (`split.py`): held out, or training
3. appends new held-out items to `data/holdout/failures-v1.jsonl`
4. writes a new training dataset under `data/datasets/<name>/`
5. marks the traces `exported`

**A dataset is cumulative.** Each one holds every training example so far:
the previous dataset's examples plus the new ones. Adapters are trained from
the base model each time, not stacked, so the trainer wants the whole set, and
"how many new examples since last time" is the number the training trigger
reads (S4-5). If a run has nothing new for training, no dataset is written.

**A dataset is never changed.** Its name carries the hash of its contents:
`ds-<utc time>-<first 8 of sha256(train.jsonl)>`. `manifest.json` records the
full hash, the parent dataset, the counts, the PII found, and the held-out
file's hash at that moment, so a training run can name exactly what it
consumed. Nothing here deletes or overwrites a dataset.

**The overlap check runs before anything is written.** If a training prompt
is in the held-out set the job exits 1 and leaves no file and no status
change behind.

**Order of writes.** Held-out file, then dataset, then database. A crash in
between is safe to re-run: prompts already on disk keep their side through
their history, and the run just finishes marking the traces.

**The registry.** Every dataset on disk gets a row in `datasets`
(`pipeline/registry.py`), in the same transaction that marks the traces. A
training run can only name a dataset that has one. A dataset written by a run
that died before the database step is registered by the next run.

Training examples are one JSON object per line:

    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "<corrected target>"}],
     "meta": {"prompt_hash": "...", "request_id": "...", "item_id": "wb-004-a",
              "source": "bank"}}

Runs in the `pipeline` job image; psycopg is imported inside `run`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline import registry  # noqa: E402
from pipeline.bank import bank  # noqa: E402
from pipeline.curate import pii, split  # noqa: E402
from pipeline.curate.correct import single_prompt  # noqa: E402

HOLDOUT_FILE = "holdout/failures-v1.jsonl"
DATASETS_DIR = "datasets"

EXPORTABLE = """
SELECT t.request_id, t.messages, c.target, c.item_id, c.source
FROM traces t
JOIN corrections c USING (request_id)
WHERE t.curation_status = 'selected' AND c.verified
ORDER BY t.created_at, t.request_id
"""

MARK_EXPORTED = (
    "UPDATE traces SET curation_status = 'exported' "
    "WHERE request_id = ANY(%s) AND curation_status = 'selected'"
)

# Fields of a held-out item: the eval-set schema, so run.py can score it.
_EVAL_FIELDS = ("id", "prompt", "must_include", "must_not_include", "judge", "gold", "notes")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dumps_lines(rows: list[dict[str, Any]]) -> bytes:
    """The exact bytes of a JSONL file. Sorted keys, so the hash depends on
    the content and not on dict order."""
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()


@dataclass
class ExportPlan:
    """Everything one run decided, before a byte is written."""

    train_examples: list[dict[str, Any]] = field(default_factory=list)
    new_train: int = 0
    holdout_items: list[dict[str, Any]] = field(default_factory=list)
    exported_request_ids: list[str] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    pii: Counter[str] = field(default_factory=Counter)
    sources: Counter[str] = field(default_factory=Counter)


def build(
    rows: list[tuple[str, object, str, str | None, str]],
    bank_items: dict[str, dict[str, Any]],
    held_out: frozenset[str],
    parent_examples: list[dict[str, Any]],
    fraction: float,
) -> ExportPlan:
    """Decide the export. Pure: no files, no database.

    `rows` are (request_id, messages, target, item_id, source), oldest first.
    Raises `split.OverlapError` if the training side would touch the held-out
    set.
    """
    plan = ExportPlan(train_examples=list(parent_examples))
    trained = {e["meta"]["prompt_hash"] for e in parent_examples}
    seen: set[str] = set()
    candidates: dict[str, dict[str, Any]] = {}

    for request_id, messages, target, item_id, source in rows:
        prompt = single_prompt(messages)
        if prompt is None:
            plan.skipped["not_single_question"] += 1
            continue
        clean_prompt, found = pii.scrub(prompt)
        plan.pii.update(found)
        clean_target, found = pii.scrub(target)
        plan.pii.update(found)

        digest = split.prompt_hash(clean_prompt)
        # Every row here is accounted for by an example on disk, including a
        # second trace of a prompt already exported, so all are marked.
        plan.exported_request_ids.append(request_id)
        if digest in seen or digest in trained or digest in held_out:
            plan.skipped["prompt_already_exported"] += 1
            continue
        seen.add(digest)
        candidates[digest] = {
            "request_id": request_id,
            "prompt": clean_prompt,
            "target": clean_target,
            "item_id": item_id,
            "source": source,
        }

    sides = split.assign(candidates, held_out, trained, fraction)
    holdout_now = set(sides.holdout)
    for digest, c in candidates.items():
        item = bank_items.get(c["item_id"] or "")
        if digest in holdout_now and item is None:
            # Nothing to score it against, so it cannot be held out. It is
            # not trained on either: its hash says it belongs on the other
            # side, and overriding that would bias the split.
            plan.skipped["holdout_without_claims"] += 1
            continue
        if digest in holdout_now and item is not None:
            plan.holdout_items.append(
                {**{k: item[k] for k in _EVAL_FIELDS}, "prompt": c["prompt"], "gold": c["target"]}
            )
            continue
        plan.train_examples.append(
            {
                "messages": [
                    {"role": "user", "content": c["prompt"]},
                    {"role": "assistant", "content": c["target"]},
                ],
                "meta": {
                    "prompt_hash": digest,
                    "request_id": c["request_id"],
                    "item_id": c["item_id"],
                    "source": c["source"],
                },
            }
        )
        plan.new_train += 1
        plan.sources[c["source"]] += 1

    all_held_out = held_out | {split.prompt_hash(i["prompt"]) for i in plan.holdout_items}
    split.refuse_overlap((e["meta"]["prompt_hash"] for e in plan.train_examples), all_held_out)
    return plan


def latest_dataset(data_dir: Path) -> Path | None:
    """The newest dataset directory. Names start with a UTC timestamp, so the
    newest sorts last."""
    root = data_dir / DATASETS_DIR
    if not root.is_dir():
        return None
    found = sorted(p for p in root.iterdir() if (p / "manifest.json").is_file())
    return found[-1] if found else None


def read_examples(dataset: Path | None) -> list[dict[str, Any]]:
    if dataset is None:
        return []
    raw = (dataset / "train.jsonl").read_bytes()
    recorded = json.loads((dataset / "manifest.json").read_text())["train_sha256"]
    if sha256_bytes(raw) != recorded:
        # Building on a dataset that no longer matches its own hash would
        # carry the damage into every dataset after it.
        raise ValueError(f"{dataset.name}: train.jsonl does not match its manifest hash")
    return [json.loads(line) for line in raw.decode().splitlines()]


def write_dataset(
    data_dir: Path,
    plan: ExportPlan,
    parent: Path | None,
    holdout: split.HoldoutManifest,
    fraction: float,
    now: datetime,
) -> dict[str, Any]:
    """Write one new dataset directory and return its manifest."""
    train_bytes = dumps_lines(plan.train_examples)
    digest = sha256_bytes(train_bytes)
    name = f"ds-{now.strftime('%Y%m%dT%H%M%SZ')}-{digest[:8]}"
    manifest = {
        "name": name,
        "created_at": now.isoformat(timespec="seconds"),
        "parent": parent.name if parent else None,
        "train_sha256": digest,
        "examples": len(plan.train_examples),
        "new_examples": plan.new_train,
        "new_by_source": dict(sorted(plan.sources.items())),
        "pii_scrubbed": dict(sorted(plan.pii.items())),
        "holdout": {
            "path": HOLDOUT_FILE,
            "items": len(holdout.items()),
            "sha256": sha256_bytes(holdout.path.read_bytes()) if holdout.path.exists() else None,
            "fraction": fraction,
        },
    }
    root = data_dir / DATASETS_DIR
    root.mkdir(parents=True, exist_ok=True)
    final = root / name
    if final.exists():
        raise FileExistsError(f"{final} already exists; datasets are never overwritten")
    # Written beside its final place, then renamed, so a half-written
    # directory never looks like a dataset.
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    (staging / "train.jsonl").write_bytes(train_bytes)
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # mkdtemp makes the directory private to its creator. A dataset is read by
    # later stages, which may run as another user.
    staging.chmod(0o755)
    staging.rename(final)
    return manifest


def export(
    rows: list[tuple[str, object, str, str | None, str]],
    bank_items: dict[str, dict[str, Any]],
    data_dir: Path,
    fraction: float,
    now: datetime | None = None,
) -> tuple[ExportPlan, dict[str, Any]]:
    """Plan and write. Returns the plan and the stage report."""
    holdout = split.HoldoutManifest(data_dir / HOLDOUT_FILE)
    parent = latest_dataset(data_dir)
    plan = build(rows, bank_items, holdout.hashes(), read_examples(parent), fraction)

    added = holdout.append(plan.holdout_items)
    manifest = None
    if plan.new_train:
        manifest = write_dataset(
            data_dir, plan, parent, holdout, fraction, now or datetime.now(UTC)
        )

    report = {
        "exportable": len(rows),
        "new_train_examples": plan.new_train,
        "new_holdout_items": added,
        "holdout_items_total": len(holdout.items()),
        "skipped": dict(sorted(plan.skipped.items())),
        "pii_scrubbed": dict(sorted(plan.pii.items())),
        "dataset": manifest["name"] if manifest else None,
        "dataset_examples": manifest["examples"] if manifest else None,
        "train_sha256": manifest["train_sha256"] if manifest else None,
        "parent": parent.name if parent else None,
    }
    return plan, report


def run(dsn: str, bank_items: dict[str, dict[str, Any]], data_dir: Path, fraction: float) -> Any:
    import psycopg

    with psycopg.connect(dsn) as conn:
        rows = [(r[0], r[1], r[2], r[3], r[4]) for r in conn.execute(EXPORTABLE).fetchall()]
        plan, report = export(rows, bank_items, data_dir, fraction)
        # Last, and only after the files exist.
        report["datasets_registered"] = registry.register_datasets(conn, data_dir / DATASETS_DIR)
        conn.execute(MARK_EXPORTED, (plan.exported_request_ids,))
    return report


def main() -> int:
    dsn = os.environ.get("CURATE_DB_URL", "")
    if not dsn:
        print("error: CURATE_DB_URL is not set", file=sys.stderr)
        return 2
    data_dir = Path(os.environ.get("DATA_DIR", "/data"))
    bank_path = Path(os.environ.get("BANK", "pipeline/bank/worldcup-bank-v1.jsonl"))
    try:
        fraction = float(os.environ.get("HOLDOUT_FRACTION", "0.25") or "0.25")
        bank_items = {item["id"]: item for item in bank.load(bank_path)}
        report = run(dsn, bank_items, data_dir, fraction)
    except (split.OverlapError, split.ManifestError, bank.BankError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"stage": "export", "data_dir": str(data_dir), **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
