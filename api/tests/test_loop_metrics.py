"""The loop's gauges, and the dashboard that plots them.

A panel querying a name that is not exported draws "No data", which looks
the same as a loop that has not run yet. So the names are tied together here.
"""

import json
import re
from pathlib import Path
from typing import Any

from app.loop_metrics import LoopMetrics
from app.metrics import REGISTRY_READ_FAILURES
from prometheus_client import REGISTRY, generate_latest

DASHBOARD = Path(__file__).resolve().parents[2] / "metrics/grafana/dashboards/loop.json"

LOOP_METRICS = [
    "loop_dataset_examples",
    "loop_queued_examples",
    "loop_adapters",
    "loop_training_runs",
    "loop_training_wall_clock_seconds",
    "loop_training_gpu_cost_usd",
    "loop_gate_decisions",
    "loop_promotions",
    "loop_eval_score",
    "loop_gate_heldout_difference",
    "loop_gate_heldout_ci_low",
]
# Exported by other modules and plotted on the loop dashboard too.
SHARED_METRICS = [
    "active_model_info",
    "active_model_fallbacks_total",
    "registry_read_failures_total",
    "failure_signals_total",
    "feedback_total",
]

EMPTY: dict[str, Any] = {
    "examples": None,
    "trained_examples": None,
    "adapters": 0,
    "wall_clock_s": None,
    "gpu_cost_usd": None,
    "runs": {},
    "decisions": {},
    "promotions": {},
    "gate": None,
}

COMPARISON = {"candidate": 0.8, "baseline": 0.2, "difference": 0.6, "ci_low": 0.3, "ci_high": 0.9}

AFTER_ONE_LOOP: dict[str, Any] = {
    "examples": 40,
    "trained_examples": 29,
    "adapters": 2,
    "wall_clock_s": 612.5,
    "gpu_cost_usd": 0.051,
    "runs": {"succeeded": 2, "failed": 1},
    "decisions": {"promote": 1, "reject": 1},
    "promotions": {"promote": 1, "rollback": 1},
    "gate": {
        "adapter": "ad-2",
        "heldout": COMPARISON,
        "regression": {**COMPARISON, "candidate": 0.97, "baseline": 0.97},
        "target": None,
    },
}


class Scripted(LoopMetrics):
    def __init__(self, snapshots: list) -> None:
        super().__init__(dsn="postgresql://unused", refresh_s=15, timeout_s=1)
        self.snapshots = snapshots

    async def _read(self) -> dict[str, Any]:
        snapshot = self.snapshots.pop(0)
        if isinstance(snapshot, Exception):
            raise snapshot
        return snapshot


def exported() -> str:
    return generate_latest(REGISTRY).decode()


def value(line_start: str) -> float:
    for line in exported().splitlines():
        if line.startswith(line_start + " "):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{line_start} is not exported")


async def test_an_empty_registry_exports_zeros_not_nothing() -> None:
    await Scripted([EMPTY]).refresh()
    assert value("loop_dataset_examples") == 0
    assert value("loop_queued_examples") == 0
    for status in ("running", "succeeded", "failed"):
        assert value(f'loop_training_runs{{status="{status}"}}') == 0
    for decision in ("promote", "reject"):
        assert value(f'loop_gate_decisions{{decision="{decision}"}}') == 0
    for kind in ("promote", "rollback"):
        assert value(f'loop_promotions{{kind="{kind}"}}') == 0
    assert "loop_eval_score{" not in exported()


async def test_the_registry_contents_become_gauges() -> None:
    await Scripted([AFTER_ONE_LOOP]).refresh()
    assert value("loop_dataset_examples") == 40
    assert value("loop_queued_examples") == 11
    assert value("loop_adapters") == 2
    assert value("loop_training_wall_clock_seconds") == 612.5
    assert value("loop_training_gpu_cost_usd") == 0.051
    assert value('loop_training_runs{status="succeeded"}') == 2
    assert value('loop_training_runs{status="failed"}') == 1
    assert value('loop_training_runs{status="running"}') == 0
    assert value('loop_gate_decisions{decision="reject"}') == 1
    assert value('loop_promotions{kind="rollback"}') == 1
    assert value("loop_gate_heldout_difference") == 0.6
    assert value("loop_gate_heldout_ci_low") == 0.3


async def test_scores_are_exported_for_each_scored_set_and_side() -> None:
    await Scripted([AFTER_ONE_LOOP]).refresh()
    assert value('loop_eval_score{adapter="ad-2",set="heldout",side="candidate"}') == 0.8
    assert value('loop_eval_score{adapter="ad-2",set="heldout",side="baseline"}') == 0.2
    assert value('loop_eval_score{adapter="ad-2",set="regression",side="candidate"}') == 0.97
    assert 'set="target"' not in exported()


async def test_a_new_gate_decision_replaces_the_old_scores() -> None:
    newer = {**AFTER_ONE_LOOP, "gate": {**AFTER_ONE_LOOP["gate"], "adapter": "ad-3"}}
    poller = Scripted([AFTER_ONE_LOOP, newer])
    await poller.refresh()
    await poller.refresh()
    assert 'adapter="ad-3"' in exported()
    assert 'adapter="ad-2"' not in exported()


async def test_a_decision_without_scores_is_not_plotted() -> None:
    fixture = {
        **AFTER_ONE_LOOP,
        "gate": {"adapter": "ad-9", "heldout": {}, "regression": {}, "target": None},
    }
    await Scripted([fixture]).refresh()
    assert "loop_eval_score{" not in exported()
    assert value("loop_gate_heldout_difference") == 0


async def test_a_failed_read_keeps_the_previous_values() -> None:
    failures = REGISTRY_READ_FAILURES.labels(reader="loop_metrics")
    before = failures._value.get()
    poller = Scripted([AFTER_ONE_LOOP, ConnectionError("postgres is down")])
    await poller.refresh()
    assert await poller.refresh() is False
    assert value("loop_dataset_examples") == 40
    assert failures._value.get() == before + 1


def panel_exprs() -> list[str]:
    dashboard = json.loads(DASHBOARD.read_text())
    return [t["expr"] for p in dashboard["panels"] for t in p.get("targets", [])]


def test_the_dashboard_only_queries_metrics_this_service_exports() -> None:
    names = set(LOOP_METRICS) | set(SHARED_METRICS)
    text = exported()
    for name in names:
        assert name in text, f"{name} is listed here but not exported"

    queried = {
        name
        for expr in panel_exprs()
        for name in re.findall(r"\b([a-z]+(?:_[a-z]+)+)\b", expr)
        if name not in ("clamp_min",)
    }
    unknown = queried - names
    assert not unknown, f"dashboard queries metrics that do not exist: {sorted(unknown)}"


def test_every_loop_metric_appears_on_the_dashboard() -> None:
    exprs = " ".join(panel_exprs())
    for name in LOOP_METRICS:
        assert name in exprs, f"{name} is exported but on no panel"


def test_panel_ids_are_unique_and_every_panel_has_a_query() -> None:
    dashboard = json.loads(DASHBOARD.read_text())
    ids = [p["id"] for p in dashboard["panels"]]
    assert len(ids) == len(set(ids))
    assert all(p["targets"] for p in dashboard["panels"])
    assert dashboard["uid"] == "vllm-chat-loop"
