"""The fine-tuning loop's state, as Prometheus gauges.

The loop's stages are batch jobs. A job that runs for four minutes and exits
cannot be scraped, and a push gateway would be one more service. But every
job writes what it did to the run registry, and the api is already scraped
and can already read the registry. So the api reads the registry on a timer
and exports what it finds:

    datasets, training_runs, adapters,          loop_* gauges on /metrics
    gate_decisions, promotions         ---->    (this module, every refresh_s)

These are gauges of the registry's current contents, not counters of events
this process saw. They survive an api restart with no gap, and they are right
even for runs that happened while the api was down.

The polling, and the rule that a failed read keeps the previous values, are
in `registry_poll.py`.
"""

from __future__ import annotations

from typing import Any

from app.metrics import (
    LOOP_ADAPTERS,
    LOOP_DATASET_EXAMPLES,
    LOOP_EVAL_SCORE,
    LOOP_GATE_DECISIONS,
    LOOP_GATE_HELDOUT_CI_LOW,
    LOOP_GATE_HELDOUT_DIFFERENCE,
    LOOP_PROMOTIONS,
    LOOP_QUEUED_EXAMPLES,
    LOOP_TRAINING_COST,
    LOOP_TRAINING_RUNS,
    LOOP_TRAINING_WALL_CLOCK,
)
from app.registry_poll import RegistryPoller

# One row. "Queued" is what the training trigger counts: examples in the
# newest dataset that the newest adapter has not seen.
_TOTALS = """
SELECT
    (SELECT examples FROM datasets ORDER BY created_at DESC, name DESC LIMIT 1),
    (SELECT d.examples
       FROM adapters a
       JOIN training_runs r ON r.id = a.run_id
       JOIN datasets d ON d.name = r.dataset
      ORDER BY a.created_at DESC, a.name DESC LIMIT 1),
    (SELECT count(*) FROM adapters),
    (SELECT wall_clock_s FROM training_runs WHERE status = 'succeeded' ORDER BY id DESC LIMIT 1),
    (SELECT sum(gpu_cost_usd) FROM training_runs)
"""
_RUNS = "SELECT status, count(*) FROM training_runs GROUP BY status"
_DECISIONS = "SELECT decision, count(*) FROM gate_decisions GROUP BY decision"
_PROMOTIONS = "SELECT kind, count(*) FROM promotions GROUP BY kind"
_LATEST_GATE = """
SELECT adapter, heldout, regression, target
FROM gate_decisions ORDER BY id DESC LIMIT 1
"""

RUN_STATUSES = ("running", "succeeded", "failed")
DECISIONS = ("promote", "reject")
PROMOTION_KINDS = ("promote", "rollback")


class LoopMetrics(RegistryPoller):
    name = "loop_metrics"

    async def _read(self) -> dict[str, Any]:
        async with await self._connect() as conn:
            totals = await (await conn.execute(_TOTALS)).fetchone()
            runs = await (await conn.execute(_RUNS)).fetchall()
            decisions = await (await conn.execute(_DECISIONS)).fetchall()
            promotions = await (await conn.execute(_PROMOTIONS)).fetchall()
            gate = await (await conn.execute(_LATEST_GATE)).fetchone()
        assert totals is not None  # a SELECT of scalar subqueries always returns one row
        return {
            "examples": totals[0],
            "trained_examples": totals[1],
            "adapters": totals[2],
            "wall_clock_s": totals[3],
            "gpu_cost_usd": totals[4],
            "runs": dict(runs),
            "decisions": dict(decisions),
            "promotions": dict(promotions),
            "gate": None
            if gate is None
            else {
                "adapter": gate[0],
                "heldout": gate[1],
                "regression": gate[2],
                "target": gate[3],
            },
        }

    def _apply(self, snapshot: dict[str, Any]) -> None:
        examples = snapshot["examples"] or 0
        LOOP_DATASET_EXAMPLES.set(examples)
        LOOP_QUEUED_EXAMPLES.set(max(examples - (snapshot["trained_examples"] or 0), 0))
        LOOP_ADAPTERS.set(snapshot["adapters"] or 0)
        LOOP_TRAINING_WALL_CLOCK.set(snapshot["wall_clock_s"] or 0)
        LOOP_TRAINING_COST.set(snapshot["gpu_cost_usd"] or 0)

        for status in RUN_STATUSES:
            LOOP_TRAINING_RUNS.labels(status=status).set(snapshot["runs"].get(status, 0))
        for decision in DECISIONS:
            LOOP_GATE_DECISIONS.labels(decision=decision).set(
                snapshot["decisions"].get(decision, 0)
            )
        for kind in PROMOTION_KINDS:
            LOOP_PROMOTIONS.labels(kind=kind).set(snapshot["promotions"].get(kind, 0))

        # Scores of the newest gate decision only: the adapter label changes
        # with each decision, and old series are dropped, not left to go stale.
        LOOP_EVAL_SCORE.clear()
        gate = snapshot["gate"]
        if gate is None:
            LOOP_GATE_HELDOUT_DIFFERENCE.set(0)
            LOOP_GATE_HELDOUT_CI_LOW.set(0)
            return
        for name in ("heldout", "regression", "target"):
            comparison = gate[name]
            # A fixture or a skipped set has no scores to plot.
            if not comparison or "candidate" not in comparison:
                continue
            for side in ("candidate", "baseline"):
                LOOP_EVAL_SCORE.labels(adapter=gate["adapter"], set=name, side=side).set(
                    comparison[side]
                )
        heldout = gate["heldout"] or {}
        LOOP_GATE_HELDOUT_DIFFERENCE.set(heldout.get("difference", 0))
        LOOP_GATE_HELDOUT_CI_LOW.set(heldout.get("ci_low", 0))
