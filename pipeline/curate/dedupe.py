"""Near-duplicate removal: one training example per question, not per asking.

    make curate

Runs after the quality filters and before corrections, so no judge call is
spent on a repeat. A selected trace is a near-duplicate when its prompt is
almost the same text as one of:

    near_trace      an older selected trace in this run
    near_exported   a prompt already in the latest training dataset
    near_held_out   a prompt in the frozen held-out set

The third matters most. A training prompt that is a light rewording of a
held-out prompt would make the gate's held-out score a measure of memory.

**The rule.** Two prompts are near-duplicates when either holds:

1. they are the same text once case, punctuation and spacing are removed
2. the cosine similarity of their sentence embeddings is at least
   CURATE_DUPLICATE_SIMILARITY (default 0.93) *and* they name the same numbers

**Why the numbers.** Measured on the prompt bank with the pinned model
(`embed.py`): "Who won the 2021 T20 World Cup final, and by what margin?" and
the same question about 2022 score 0.947. Those are different facts. A
reworded copy of one question ("hey, who won the 1983 World Cup final??")
scores 0.961. No threshold separates the two, because to the model a year is
one token among ten. Requiring the same numbers does.

**Why 0.93.** The closest pair of deliberately different phrasings of one
fact in the bank scores 0.928, and those must survive: the held-out split
depends on a fact having several phrasings. Rewordings that change a word or
two measured 0.96 to 0.99.

**Why rule 1 is separate.** A prompt that differs only by a missing question
mark measured 0.906, under the threshold. Stripping punctuation before
embedding was tried and made things worse: distinct phrasings rose to 0.963
while "hey, who won ...??" fell to 0.912, so nothing separated them. The
embeddings see the raw text and the exact comparison handles punctuation.

The oldest trace of a group is kept. Rejected traces get
`curation_status = 'rejected_duplicate'` and what they resembled in
`rejection_reason`. Nothing is deleted.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.bank import bank  # noqa: E402
from pipeline.curate import embed, pii, split  # noqa: E402
from pipeline.curate import export as ex  # noqa: E402
from pipeline.curate.correct import single_prompt  # noqa: E402

SELECTED = """
SELECT request_id, messages FROM traces
WHERE curation_status = 'selected'
ORDER BY created_at, request_id
"""

MARK_DUPLICATE = (
    "UPDATE traces SET curation_status = 'rejected_duplicate', rejection_reason = %s "
    "WHERE request_id = %s AND curation_status = 'selected'"
)


class ConfigError(Exception):
    """An environment variable holds something the check cannot use."""


@dataclass(frozen=True)
class DedupeConfig:
    threshold: float = 0.93

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> DedupeConfig:
        env = os.environ if env is None else env
        raw = env.get("CURATE_DUPLICATE_SIMILARITY", "").strip()
        if not raw:
            return cls()
        try:
            value = float(raw)
        except ValueError as exc:
            raise ConfigError(f"CURATE_DUPLICATE_SIMILARITY={raw!r} is not a number") from exc
        if not 0.0 < value <= 1.0:
            raise ConfigError("CURATE_DUPLICATE_SIMILARITY must be in (0, 1]")
        return cls(threshold=value)


_NOT_WORD = re.compile(r"[\W_]+")


def bare(text: str) -> str:
    """The prompt with case, punctuation and spacing removed."""
    return _NOT_WORD.sub(" ", text.casefold()).strip()


def same_question(a: str, b: str, similarity: float, threshold: float) -> bool:
    if bare(a) == bare(b):
        return True
    return similarity >= threshold and bank.numbers(a) == bank.numbers(b)


def find_duplicates(
    candidates: Sequence[tuple[str, str]],
    existing: Sequence[tuple[str, str]],
    among: Sequence[Sequence[float]],
    against: Sequence[Sequence[float]],
    threshold: float,
) -> dict[str, str]:
    """Which candidates repeat something, and what. Pure.

    `candidates` are (request_id, prompt), oldest first. `existing` are
    (label, prompt) for what is already on disk. `among[i][k]` is the
    similarity of candidates i and k, `against[i][j]` of candidate i and
    existing j. Returns request_id -> reason for each duplicate.
    """
    duplicates: dict[str, str] = {}
    kept: list[int] = []
    for i, (request_id, prompt) in enumerate(candidates):
        matches = [
            (against[i][j], label)
            for j, (label, other) in enumerate(existing)
            if same_question(prompt, other, against[i][j], threshold)
        ]
        # What is on disk outranks this run: it cannot be the one dropped.
        if not matches:
            matches = [
                (among[i][k], f"near_trace:{candidates[k][0]}")
                for k in kept
                if same_question(prompt, candidates[k][1], among[i][k], threshold)
            ]
        if matches:
            duplicates[request_id] = max(matches)[1]
        else:
            kept.append(i)
    return duplicates


def on_disk(data_dir: Path) -> list[tuple[str, str]]:
    """Prompts a new example must not repeat: held out first, then trained."""
    held = [
        (f"near_held_out:{item['id']}", item["prompt"])
        for item in split.HoldoutManifest(data_dir / ex.HOLDOUT_FILE).items()
    ]
    trained = [
        (f"near_exported:{e['meta']['prompt_hash'][:12]}", e["messages"][0]["content"])
        for e in ex.read_examples(ex.latest_dataset(data_dir))
    ]
    return held + trained


def funnel(candidates: int, duplicates: Mapping[str, str]) -> dict[str, Any]:
    return {
        "selected": candidates,
        "rejected": len(duplicates),
        "kept": candidates - len(duplicates),
        "by_reason": dict(sorted(Counter(r.split(":", 1)[0] for r in duplicates.values()).items())),
    }


def run(dsn: str, data_dir: Path, config: DedupeConfig) -> dict[str, Any]:
    import psycopg

    with psycopg.connect(dsn) as conn:
        rows = conn.execute(SELECTED).fetchall()
        # Compared as they will be exported: scrubbed. A multi-turn trace has
        # no single prompt to compare and is left for export to skip.
        candidates = [
            (r[0], pii.scrub(prompt)[0])
            for r in rows
            if (prompt := single_prompt(r[1])) is not None
        ]
        existing = on_disk(data_dir)
        model = embed.load()
        texts = [text for _, text in candidates]
        duplicates = find_duplicates(
            candidates,
            existing,
            embed.similarity(model, texts, texts),
            embed.similarity(model, texts, [text for _, text in existing]),
            config.threshold,
        )
        with conn.cursor() as cur:
            cur.executemany(MARK_DUPLICATE, [(reason, rid) for rid, reason in duplicates.items()])
    return {
        "model": f"{embed.MODEL}@{embed.REVISION[:8]}",
        "device": str(model.device),
        "compared_against_on_disk": len(existing),
        **funnel(len(candidates), duplicates),
    }


def main() -> int:
    dsn = os.environ.get("CURATE_DB_URL", "")
    if not dsn:
        print("error: CURATE_DB_URL is not set", file=sys.stderr)
        return 2
    data_dir = Path(os.environ.get("DATA_DIR", "/data"))
    try:
        config = DedupeConfig.from_env()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        report = run(dsn, data_dir, config)
    except (split.ManifestError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"stage": "dedupe", "threshold": config.threshold, **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
