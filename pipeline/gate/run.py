"""Stage 4: decide whether the newest adapter may be served.

    make gate

Picks the newest adapter in the registry that has no gate decision yet, and
compares it with what is served now: the promoted adapter, or the base model
when nothing has been promoted. Both are scored on three sets by the same
runner (pipeline/eval/run.py), with the base model as judge for both:

    held-out     data/holdout/failures-v1.jsonl   failures it never trained on
    regression   pipeline/eval/general-v2.jsonl   what it must not break
    target       pipeline/eval/worldcup-v2.jsonl  the domain, own tolerance

When an adapter is served, the base model is scored on the target set too, so
that small drops from one adapter to the next cannot add up unseen.

The rule is in decide.py. One row goes into `gate_decisions` with the three
comparisons and the reason, and the same goes to
`data/gate/<adapter>/decision.json` beside the score files it was made from.

**A rejection is a result, not a failure.** The job exits 0 for promote and
for reject. It exits 1 only when it could not decide: a set that would not
score, a server that would not load the adapter. Then nothing is recorded and
the adapter is gated again next time.

**The gate decides, it does not promote.** `make promote` acts on the row.

**Candidate and baseline are served side by side.** The gate loads the
candidate into the running vLLM under its own name (pipeline/serve/lora.py),
so both sides are scored against the same server with no restart between.
`GATE_CANDIDATE_MODEL` names an already-served model to score in the
candidate's place. It exists for rehearsing the stage on a laptop, where no
server can load an adapter. A decision made that way says so in its reason.

Runs in the `pipeline` job image; psycopg is imported inside `main`.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline import registry  # noqa: E402
from pipeline.curate.export import HOLDOUT_FILE  # noqa: E402
from pipeline.eval import run as eval_run  # noqa: E402
from pipeline.gate import decide as rule  # noqa: E402
from pipeline.gate import stats  # noqa: E402
from pipeline.serve import lora  # noqa: E402

GATE_DIR = "gate"


class GateError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    base_url: str
    base_model: str
    regression_set: Path
    target_set: Path | None
    # Score this served model in place of loading the candidate adapter.
    stand_in: str | None = None
    # Gate this adapter instead of the newest ungated one.
    adapter: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        base_model = env.get("JUDGE_MODEL", "").strip()
        base_url = env.get("JUDGE_URL", "").strip()
        if not base_model or not base_url:
            raise rule.ConfigError("JUDGE_URL and JUDGE_MODEL must be set")
        target = env.get("GATE_TARGET_SET", "pipeline/eval/worldcup-v2.jsonl").strip()
        return cls(
            base_url=base_url.rstrip("/"),
            base_model=base_model,
            regression_set=Path(
                env.get("GATE_REGRESSION_SET", "").strip() or "pipeline/eval/general-v2.jsonl"
            ),
            target_set=Path(target) if target else None,
            stand_in=env.get("GATE_CANDIDATE_MODEL", "").strip() or None,
            adapter=env.get("GATE_ADAPTER", "").strip() or None,
        )


def score(model: str, eval_set: Path, out: Path, settings: Settings) -> dict[str, Any]:
    """Score one model on one set with the shared runner, and return what it
    wrote. The judge is the base model whichever side is being scored."""
    out.parent.mkdir(parents=True, exist_ok=True)
    code = eval_run.main(
        [
            "--model",
            model,
            "--set",
            str(eval_set),
            "--out",
            str(out),
            "--base-url",
            settings.base_url,
            "--judge-model",
            settings.base_model,
        ]
    )
    if not out.is_file():
        raise GateError(f"scoring {model} on {eval_set} wrote no result (exit {code})")
    result: dict[str, Any] = json.loads(out.read_text())
    return result


def _compare(
    candidate: dict[str, Any], baseline: dict[str, Any], eval_set: Path, config: rule.GateConfig
) -> dict[str, Any]:
    comparison = stats.compare(
        stats.scores(candidate),
        stats.scores(baseline),
        level=config.confidence,
        resamples=config.resamples,
        seed=config.seed,
    )
    comparison["set"] = str(eval_set)
    comparison["set_sha256"] = candidate["eval_set"]["sha256"]
    return comparison


def gate(
    conn: Any,
    data_dir: Path,
    settings: Settings,
    config: rule.GateConfig,
    score_fn: Callable[[str, Path, Path, Settings], dict[str, Any]] = score,
    load_fn: Callable[[str, str], bool] = lora.ensure_loaded,
) -> dict[str, Any] | None:
    """Gate one adapter. Returns the decision as recorded, or None when no
    adapter is waiting."""
    candidate = settings.adapter or registry.next_candidate(conn)
    if candidate is None:
        return None
    baseline_adapter = registry.served_adapter(conn)
    baseline_model = baseline_adapter or settings.base_model

    heldout_set = data_dir / HOLDOUT_FILE
    if not heldout_set.is_file():
        raise GateError(f"{heldout_set} does not exist; run make curate")

    if settings.stand_in is None:
        candidate_model = candidate
        load_fn(settings.base_url, candidate)
    else:
        candidate_model = settings.stand_in
    if baseline_adapter is not None:
        load_fn(settings.base_url, baseline_adapter)

    out_dir = data_dir / GATE_DIR / candidate
    sets = {"heldout": heldout_set, "regression": settings.regression_set}
    if settings.target_set is not None:
        sets["target"] = settings.target_set

    comparisons: dict[str, dict[str, Any]] = {}
    for name, path in sets.items():
        candidate_run = score_fn(
            candidate_model, path, out_dir / f"{name}-candidate.json", settings
        )
        baseline_run = score_fn(baseline_model, path, out_dir / f"{name}-baseline.json", settings)
        comparisons[name] = _compare(candidate_run, baseline_run, path, config)
        if name == "target" and baseline_adapter is not None:
            base_run = score_fn(settings.base_model, path, out_dir / "target-base.json", settings)
            comparisons["base_target"] = _compare(candidate_run, base_run, path, config)

    decision = rule.decide(
        comparisons["heldout"],
        comparisons["regression"],
        comparisons.get("target"),
        config,
        comparisons.get("base_target"),
    )
    reason = decision.reason
    if settings.stand_in is not None:
        reason = f"[rehearsal: scored {settings.stand_in} in the adapter's place] {reason}"

    record = {
        "adapter": candidate,
        "baseline": baseline_adapter,
        "candidate_model": candidate_model,
        "baseline_model": baseline_model,
        "judge_model": settings.base_model,
        "decision": decision.decision,
        "reason": reason,
        "checks": decision.checks,
        "config": asdict(config),
        **comparisons,
    }
    record["gate_decision"] = registry.record_decision(
        conn,
        candidate,
        baseline_adapter,
        decision.decision,
        reason,
        comparisons["heldout"],
        comparisons["regression"],
        comparisons.get("target"),
    )
    (out_dir / "decision.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> int:
    dsn = os.environ.get("CURATE_DB_URL", "")
    if not dsn:
        print("error: CURATE_DB_URL is not set", file=sys.stderr)
        return 2
    data_dir = Path(os.environ.get("DATA_DIR", "/data"))
    try:
        settings = Settings.from_env(os.environ)
        config = rule.GateConfig.from_env(os.environ)
        import psycopg

        with psycopg.connect(dsn, autocommit=True) as conn:
            record = gate(conn, data_dir, settings, config)
    except (
        GateError,
        rule.ConfigError,
        stats.CompareError,
        lora.ServeError,
        eval_run.RunError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if record is None:
        print(json.dumps({"stage": "gate", "gated": False, "reason": "no adapter is waiting"}))
        return 0
    print(json.dumps({"stage": "gate", "gated": True, **record}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
