"""Judge saved gate answers again, after the judge has changed.

    python3 pipeline/gate/rescore.py data/gpu-run-20261223/gate/<adapter> \\
        --heldout data/gpu-run-20261223/holdout/failures-v1.jsonl \\
        --base-url http://localhost:8000/v1 --judge-model Qwen/Qwen2.5-7B-Instruct \\
        --out rescored/<adapter>

The answers are the expensive part of a gate run and they are saved, so a new
rubric needs no training and no adapter. This reads the `*-candidate.json` and
`*-baseline.json` files, asks the current judge about the same answers, and
applies the gate's own rule to the result.

It never writes to its input or to the registry. What the gate decided at the
time stays on record; this says what it would decide now.

Verdicts are kept in `--cache`, so an interrupted run picks up where it was and
answers shared between runs are judged once. The cache is keyed by rubric,
judge, claims and answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.eval.judge import RUBRIC_VERSION, ItemScore, Judge, JudgeError  # noqa: E402
from pipeline.eval.run import load_set, sha256_file  # noqa: E402
from pipeline.gate import decide as rule  # noqa: E402
from pipeline.gate import stats  # noqa: E402

SIDES = ("candidate", "baseline")


class RescoreError(Exception):
    pass


class Cache:
    """Finished verdicts, one JSON object per line."""

    def __init__(self, path: Path, judge_model: str) -> None:
        self.path, self.judge_model = path, judge_model
        self.found: dict[str, dict[str, Any]] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                self.found[entry["key"]] = entry["score"]

    def key(self, item: dict[str, Any], response: str) -> str:
        parts = [
            RUBRIC_VERSION,
            self.judge_model,
            item["prompt"],
            item["judge"],
            item["must_include"],
            item["must_not_include"],
            response,
        ]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def add(self, key: str, score: dict[str, Any]) -> None:
        self.found[key] = score
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "score": score}) + "\n")


def _fields(scored: ItemScore) -> dict[str, Any]:
    return {
        "string_score": scored.string_score,
        "judge_score": scored.judge_score,
        "score": scored.score,
        "tripped_trap": scored.tripped_trap,
        "must_state": scored.must_state,
        "must_not_claim": scored.must_not_claim,
    }


def rescore(
    saved: dict[str, Any], eval_set: Path, judge: Any, cache: Cache, workers: int = 1
) -> dict[str, Any]:
    """One saved result file with its answers judged again."""
    # A later version of the set may check an answer differently. It has to ask
    # the same questions, or the saved answers are answers to something else.
    items = {item["id"]: item for item in load_set(eval_set)}
    if {i["id"]: i["prompt"] for i in saved["items"]} != {k: i["prompt"] for k, i in items.items()}:
        raise RescoreError(f"{eval_set} does not ask the questions these answers are for")

    def one(old: dict[str, Any]) -> dict[str, Any]:
        if old["response"] is None:
            raise RescoreError(f"{old['id']} has no saved answer")
        item = items[old["id"]]
        key = cache.key(item, old["response"])
        score = cache.found.get(key)
        if score is None:
            score = _fields(judge.score_item(item, old["response"]))
            cache.add(key, score)
        return {**old, **score}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, saved["items"]))
    return {
        **saved,
        "rubric_version": RUBRIC_VERSION,
        "judge_model": cache.judge_model,
        "eval_set": {"path": str(eval_set), "sha256": sha256_file(eval_set), "items": len(items)},
        "rescored_from": {
            "eval_set": saved["eval_set"],
            "rubric_version": saved["rubric_version"],
            "judge_model": saved["judge_model"],
            "set_score": saved["summary"]["set_score"],
        },
        "summary": {
            "items": len(results),
            "failed": 0,
            "complete": True,  # an answer that cannot be judged raises
            "set_score": sum(r["score"] for r in results) / len(results),
            "traps_tripped": sum(1 for r in results if r["tripped_trap"]),
        },
        "items": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("gate_dir", type=Path, help="a saved gate/<adapter> directory")
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--regression", type=Path, default=Path("pipeline/eval/general-v2.jsonl"))
    parser.add_argument("--target", type=Path, default=Path("pipeline/eval/worldcup-v1.jsonl"))
    parser.add_argument(
        "--target-tolerance",
        type=float,
        default=0.05,
        help="default: the limit runs 1 to 3 were gated on, not the gate's current one",
    )
    parser.add_argument("--base-url", default="http://vllm:8000/v1")
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="default: verdicts.jsonl beside --out")
    args = parser.parse_args(argv)

    if args.out.resolve() == args.gate_dir.resolve():
        parser.error("--out must not be the directory being read")

    cache = Cache(args.cache or args.out.parent / "verdicts.jsonl", args.judge_model)
    judge = Judge(base_url=args.base_url, judge_model=args.judge_model, timeout_s=args.timeout_s)
    sets = {"heldout": args.heldout, "regression": args.regression, "target": args.target}
    try:
        config = replace(
            rule.GateConfig.from_env(os.environ), target_tolerance=args.target_tolerance
        )
        args.out.mkdir(parents=True, exist_ok=True)
        comparisons: dict[str, dict[str, Any]] = {}
        for name, path in sets.items():
            sides = {}
            for side in SIDES:
                saved = json.loads((args.gate_dir / f"{name}-{side}.json").read_text())
                sides[side] = rescore(saved, path, judge, cache, args.workers)
                out = args.out / f"{name}-{side}.json"
                out.write_text(json.dumps(sides[side], indent=2) + "\n")
                print(f"wrote {out}", file=sys.stderr)
            comparisons[name] = stats.compare(
                *(stats.scores(sides[side]) for side in SIDES),
                level=config.confidence,
                resamples=config.resamples,
                seed=config.seed,
            )
    except (RescoreError, JudgeError, rule.ConfigError, stats.CompareError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    decision = rule.decide(
        comparisons["heldout"], comparisons["regression"], comparisons["target"], config
    )
    record = {
        "adapter": args.gate_dir.name,
        "rubric_version": RUBRIC_VERSION,
        "judge_model": args.judge_model,
        "decision": decision.decision,
        "reason": decision.reason,
        "checks": decision.checks,
        **comparisons,
    }
    (args.out / "decision-rescored.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
