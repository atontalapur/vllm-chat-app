"""Contamination check: no training example may resemble an eval prompt.

    make curate

The gate trusts the eval set because the model has never been trained on it.
A failed trace that happens to ask an eval question, in the same words or in
others, would break that the moment it was exported: the next adapter would
score higher on the item it had been shown the answer to.

Runs after near-duplicate removal and before corrections. A selected trace is
rejected when its prompt and any prompt in CURATE_EVAL_SETS have embedding
cosine similarity of at least CURATE_CONTAMINATION_SIMILARITY (default 0.80),
unless both prompts name numbers and share none.

**Stricter than dedupe, on purpose.** Dedupe (0.93, same numbers) keeps
paraphrases, because a second way of asking is a useful training example.
Here a paraphrase is the leak. The two mistakes also cost differently: a
wrongly rejected trace is one lost example, a wrongly kept one is an eval
score nobody can trust.

**What 0.80 does**, measured with the pinned model (`embed.py`) against
"Who won the 2011 Cricket World Cup final, and by what margin?":

    0.981  By what margin was the 2011 Cricket World Cup final won, and
           which team won it?
    0.942  Tell me who won the Cricket World Cup final in 2011 and the
           margin of victory.
    0.845  Which side lifted the 2011 Cricket World Cup, and how big was
           the win in the final?          (shares a quarter of its words)
    0.781  The 2011 World Cup final: winner and margin?         not caught
    0.746  India played Sri Lanka in the 2011 final. Who won and by how
           much?                                                not caught

The last two are the limit of this check. A paraphrase that far from the
original wording gets through.

**What it costs.** Of the 162 bank prompts, 5 are within 0.80 of an eval
prompt and can never be trained on. All five ask a different fact about an
event the eval set also asks about, for example the top scorer of the 2003
final against the winner of the 2003 final. They are refused anyway: a target
about the same match can carry the eval item's answer in passing.

**The number rule.** "Who won the 2021 T20 World Cup final" and the same
about 2022 score 0.947 and are unrelated facts, so a pair that names
different numbers is not a match. Unlike dedupe, a pair where only one side
names a number is still compared.

**The audit.** The latest dataset on disk is checked against the eval sets
too. It should always pass, since everything in it came through here. It
stops passing when an eval set gains items after examples were exported, and
then the job exits 1 and names them. Nothing is deleted: what to do with a
contaminated dataset is a person's decision.

Rejected traces get `curation_status = 'rejected_contaminated'` and
`rejection_reason = 'near_eval:<item id>'`.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.bank import bank  # noqa: E402
from pipeline.curate import embed, pii  # noqa: E402
from pipeline.curate import export as ex  # noqa: E402
from pipeline.curate.correct import single_prompt  # noqa: E402
from pipeline.curate.dedupe import SELECTED  # noqa: E402
from pipeline.eval.run import RunError, load_set  # noqa: E402

MARK_CONTAMINATED = (
    "UPDATE traces SET curation_status = 'rejected_contaminated', rejection_reason = %s "
    "WHERE request_id = %s AND curation_status = 'selected'"
)

DEFAULT_EVAL_SETS = "pipeline/eval/worldcup-v1.jsonl,pipeline/eval/general-v1.jsonl"


class ConfigError(Exception):
    """An environment variable holds something the check cannot use."""


@dataclass(frozen=True)
class ContaminationConfig:
    threshold: float = 0.80
    eval_sets: tuple[Path, ...] = (Path(DEFAULT_EVAL_SETS),)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ContaminationConfig:
        env = os.environ if env is None else env
        raw = env.get("CURATE_CONTAMINATION_SIMILARITY", "").strip() or "0.80"
        try:
            threshold = float(raw)
        except ValueError as exc:
            raise ConfigError(f"CURATE_CONTAMINATION_SIMILARITY={raw!r} is not a number") from exc
        if not 0.0 < threshold <= 1.0:
            raise ConfigError("CURATE_CONTAMINATION_SIMILARITY must be in (0, 1]")
        names = [n.strip() for n in env.get("CURATE_EVAL_SETS", DEFAULT_EVAL_SETS).split(",")]
        paths = tuple(Path(n) for n in names if n)
        if not paths:
            # An empty list would pass every trace. Switching the check off
            # has to be harder than leaving a variable blank.
            raise ConfigError("CURATE_EVAL_SETS names no eval set")
        return cls(threshold=threshold, eval_sets=paths)


def numbers_clash(a: str, b: str) -> bool:
    """Both prompts name numbers and share none: different questions."""
    na, nb = bank.numbers(a), bank.numbers(b)
    return bool(na and nb and not na & nb)


def find_contaminated(
    prompts: Sequence[tuple[str, str]],
    eval_items: Sequence[tuple[str, str]],
    sims: Sequence[Sequence[float]],
    threshold: float,
) -> dict[str, tuple[str, float]]:
    """Which prompts resemble an eval item. Pure.

    `prompts` are (key, prompt), `eval_items` are (item id, prompt), and
    `sims[i][j]` is their similarity. Returns key -> (closest eval item id,
    similarity) for each match.
    """
    found: dict[str, tuple[str, float]] = {}
    for i, (key, prompt) in enumerate(prompts):
        matches = [
            (sims[i][j], item_id)
            for j, (item_id, other) in enumerate(eval_items)
            if sims[i][j] >= threshold and not numbers_clash(prompt, other)
        ]
        if matches:
            score, item_id = max(matches)
            found[key] = (item_id, round(score, 3))
    return found


def load_eval_items(paths: Sequence[Path]) -> list[tuple[str, str]]:
    return [(item["id"], item["prompt"]) for path in paths for item in load_set(path)]


def _named(found: Mapping[str, tuple[str, float]]) -> dict[str, dict[str, Any]]:
    return {key: {"eval_item": item, "similarity": score} for key, (item, score) in found.items()}


def run(dsn: str, data_dir: Path, config: ContaminationConfig) -> dict[str, Any]:
    import psycopg

    eval_items = load_eval_items(config.eval_sets)
    eval_texts = [text for _, text in eval_items]
    dataset = ex.latest_dataset(data_dir)
    on_disk = [
        (e["meta"]["prompt_hash"][:12], e["messages"][0]["content"])
        for e in ex.read_examples(dataset)
    ]

    with psycopg.connect(dsn) as conn:
        rows = conn.execute(SELECTED).fetchall()
        candidates = [
            (r[0], pii.scrub(prompt)[0])
            for r in rows
            if (prompt := single_prompt(r[1])) is not None
        ]
        model = embed.load()
        found = find_contaminated(
            candidates,
            eval_items,
            embed.similarity(model, [t for _, t in candidates], eval_texts),
            config.threshold,
        )
        with conn.cursor() as cur:
            cur.executemany(
                MARK_CONTAMINATED, [(f"near_eval:{item}", rid) for rid, (item, _) in found.items()]
            )
    audit = find_contaminated(
        on_disk,
        eval_items,
        embed.similarity(model, [t for _, t in on_disk], eval_texts),
        config.threshold,
    )
    return {
        "eval_sets": [str(p) for p in config.eval_sets],
        "eval_items": len(eval_items),
        "device": str(model.device),
        "selected": len(candidates),
        "rejected": len(found),
        "kept": len(candidates) - len(found),
        "matches": _named(found),
        "dataset_audited": dataset.name if dataset else None,
        "dataset_contaminated": _named(audit),
    }


def main() -> int:
    dsn = os.environ.get("CURATE_DB_URL", "")
    if not dsn:
        print("error: CURATE_DB_URL is not set", file=sys.stderr)
        return 2
    data_dir = Path(os.environ.get("DATA_DIR", "/data"))
    try:
        config = ContaminationConfig.from_env()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        report = run(dsn, data_dir, config)
    except (RunError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"stage": "contamination", "threshold": config.threshold, **report}, indent=2))
    if report["dataset_contaminated"]:
        print(
            f"error: {len(report['dataset_contaminated'])} examples in {report['dataset_audited']} "
            "resemble an eval prompt; do not train on it",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
