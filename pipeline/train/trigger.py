"""Whether there is enough new data to train on.

    python -m pipeline.train.trigger

Datasets are cumulative, so the examples waiting are the newest dataset's
count minus the count of the dataset the newest adapter was trained on. Below
`TRAIN_MIN_EXAMPLES` there is nothing to do, and `make train` says so and
exits 0. `TRAIN_FORCE=1` trains anyway, as long as a dataset exists.

Read from the files under `data/`, not the database, so the answer is
available before anything is started or stopped for training.

Exit codes of this module, for scripts: 0 train, 3 do not train, 1 error.
There is no scheduler. To check on a timer, a cron line is enough:

    */30 * * * * cd /path/to/repo && make train >> train.log 2>&1

Standard library only.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.curate import export  # noqa: E402
from pipeline.train import config as cfg  # noqa: E402

DEFAULT_MIN_EXAMPLES = 20
SKIP = 3


@dataclass(frozen=True)
class Decision:
    train: bool
    reason: str
    dataset: str | None
    examples: int
    trained_examples: int
    new_examples: int
    min_examples: int
    forced: bool


def latest_adapter(data_dir: Path) -> Path | None:
    """The newest published adapter. Names start with a UTC timestamp."""
    root = data_dir / cfg.ADAPTERS_DIR
    if not root.is_dir():
        return None
    found = sorted(p for p in root.iterdir() if (p / "manifest.json").is_file())
    return found[-1] if found else None


def decide(data_dir: Path, min_examples: int, force: bool = False) -> Decision:
    dataset = export.latest_dataset(data_dir)
    if dataset is None:
        return Decision(False, "no dataset yet", None, 0, 0, 0, min_examples, force)
    examples = json.loads((dataset / "manifest.json").read_text())["examples"]

    adapter = latest_adapter(data_dir)
    trained = 0
    if adapter is not None:
        trained = json.loads((adapter / "manifest.json").read_text())["dataset"]["examples"]
    new = max(examples - trained, 0)

    if force:
        train, reason = True, "forced"
    elif new >= min_examples:
        train, reason = True, f"{new} new examples, threshold {min_examples}"
    else:
        train, reason = False, f"below threshold: {new} new examples, need {min_examples}"
    return Decision(train, reason, dataset.name, examples, trained, new, min_examples, force)


def from_env(env: Mapping[str, str], data_dir: Path) -> Decision:
    raw = env.get("TRAIN_MIN_EXAMPLES", "").strip()
    try:
        min_examples = int(raw) if raw else DEFAULT_MIN_EXAMPLES
    except ValueError as exc:
        raise cfg.ConfigError(f"TRAIN_MIN_EXAMPLES={raw!r} is not a whole number") from exc
    if min_examples < 1:
        raise cfg.ConfigError("TRAIN_MIN_EXAMPLES must be at least 1")
    force = env.get("TRAIN_FORCE", "").strip().lower() in ("1", "true", "on", "yes")
    return decide(data_dir, min_examples, force)


def main() -> int:
    data_dir = Path(os.environ.get("DATA_DIR", "/data"))
    try:
        decision = from_env(os.environ, data_dir)
    except (cfg.ConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"stage": "train-trigger", **asdict(decision)}, indent=2))
    return 0 if decision.train else SKIP


if __name__ == "__main__":
    raise SystemExit(main())
