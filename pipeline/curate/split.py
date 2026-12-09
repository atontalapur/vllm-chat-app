"""The frozen held-out split: which failures the model may never train on.

The gate (S5-2) asks whether a candidate adapter fixes failures it was not
trained on. That question only has an answer if some failures are set aside
before training and stay set aside in every later run. This module decides
which, and refuses to let the two sides touch.

**How a prompt gets its side.** By a hash of the normalised prompt, compared
with `HOLDOUT_FRACTION`. No random number, no state: the same prompt lands on
the same side on any machine, in any run, in any order.

**Why that alone is not enough.** Changing `HOLDOUT_FRACTION` moves the line,
and a prompt that was trained on last month would cross into the held-out set.
So history outranks the hash:

1. a prompt already in the held-out manifest is held out, always
2. a prompt already exported for training stays in training, always
3. only a prompt seen for the first time is decided by the hash

**The manifest is append-only.** `data/holdout/failures-v1.jsonl` is opened
for append and never rewritten. Items are in the eval-set schema, so the eval
runner scores the file with `--set` like any other set.

**The refusal.** `refuse_overlap` is called by export on the final training
set. If any training prompt's hash is in the manifest it raises, and no
dataset is written. Rules 1 to 3 should make that impossible, which is exactly
why it is checked: a guard that only holds while the code around it is right
is not a guard.

What "held out" means here: held-out *prompts*. The bank asks each fact in
several phrasings, and other phrasings of a held-out prompt's fact may be
trained on. See `pipeline/bank/README.md`.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Part of every hash. Changing it reshuffles every undecided prompt, so it
# changes only together with a new manifest version (failures-v2).
SALT = "holdout-v1"

_WHITESPACE = re.compile(r"\s+")


class OverlapError(Exception):
    """A training example's prompt is in the held-out set."""


class ManifestError(Exception):
    """The held-out manifest cannot be read as written."""


def prompt_hash(prompt: str) -> str:
    """Identity of a prompt for the split: case and spacing do not count."""
    normalised = _WHITESPACE.sub(" ", prompt).strip().casefold()
    return hashlib.sha256(normalised.encode()).hexdigest()


def hash_says_holdout(digest: str, fraction: float) -> bool:
    """The stateless rule, for a prompt with no history."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"holdout fraction must be in [0, 1), got {fraction}")
    salted = hashlib.sha256(f"{SALT}:{digest}".encode()).hexdigest()
    return int(salted[:8], 16) / 2**32 < fraction


@dataclass(frozen=True)
class Assignment:
    holdout: list[str]
    train: list[str]


def assign(
    hashes: Iterable[str],
    held_out: frozenset[str] | set[str],
    trained: frozenset[str] | set[str],
    fraction: float,
) -> Assignment:
    """Side for each prompt hash. History first, then the hash rule."""
    both = set(held_out) & set(trained)
    if both:
        raise OverlapError(
            f"{len(both)} prompts are in both the held-out manifest and a training set, "
            f"e.g. {sorted(both)[0][:12]}"
        )
    holdout: list[str] = []
    train: list[str] = []
    for digest in dict.fromkeys(hashes):
        if digest in held_out:
            holdout.append(digest)
        elif digest in trained:
            train.append(digest)
        elif hash_says_holdout(digest, fraction):
            holdout.append(digest)
        else:
            train.append(digest)
    return Assignment(holdout=holdout, train=train)


def refuse_overlap(train_hashes: Iterable[str], held_out: frozenset[str] | set[str]) -> None:
    """Raise if any training prompt is held out. Called on the final set."""
    leaked = sorted(set(train_hashes) & set(held_out))
    if leaked:
        raise OverlapError(
            f"{len(leaked)} training examples are in the held-out set "
            f"(first prompt hash {leaked[0][:12]}); no dataset written"
        )


class HoldoutManifest:
    """The append-only held-out file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def items(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        items: list[dict[str, Any]] = []
        for line_no, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                item = json.loads(raw)
                item["prompt"], item["id"]  # noqa: B018 - presence check
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                # A damaged manifest must stop the run. Treating it as empty
                # would release every held-out prompt into training.
                raise ManifestError(f"{self.path} line {line_no} is not a held-out item") from exc
            items.append(item)
        return items

    def hashes(self) -> frozenset[str]:
        return frozenset(prompt_hash(item["prompt"]) for item in self.items())

    def append(self, new_items: list[dict[str, Any]]) -> int:
        """Add items whose prompt is not already held out. Returns how many."""
        seen = set(self.hashes())
        fresh: list[dict[str, Any]] = []
        for item in new_items:
            digest = prompt_hash(item["prompt"])
            if digest not in seen:
                seen.add(digest)
                fresh.append(item)
        if fresh:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                for item in fresh:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return len(fresh)
