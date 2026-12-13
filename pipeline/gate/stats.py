"""Comparing two models on the same eval set.

Both models answer the same items, so the comparison is paired: the quantity
is the per-item score difference, candidate minus baseline. Its mean is the
change in set score. The interval around it comes from a percentile
bootstrap: resample the items with replacement many times, take the mean
difference of each resample, and read off the middle `level` of those means.

Paired, because the items differ far more from one another than the models
differ on any one item. Resampling the two runs separately would bury a real
improvement under that item-to-item spread.

Seeded, so the same two runs always give the same interval and a decision can
be reproduced from the files it was made from.

Standard library only.
"""

from __future__ import annotations

import random
import statistics
from typing import Any


class CompareError(ValueError):
    pass


def scores(run: dict[str, Any]) -> dict[str, float]:
    """Item id to score, from an eval run's output (pipeline/eval/run.py).
    Refuses a run with failed items: its mean is over a different set."""
    summary = run["summary"]
    if not summary["complete"]:
        raise CompareError(
            f"{run['model']} on {run['eval_set']['path']}: "
            f"{summary['failed']} of {summary['items']} items failed"
        )
    return {item["id"]: float(item["score"]) for item in run["items"]}


def paired_differences(candidate: dict[str, float], baseline: dict[str, float]) -> list[float]:
    """Candidate minus baseline per item, in id order. The two runs must
    cover exactly the same items."""
    if candidate.keys() != baseline.keys():
        only = sorted(candidate.keys() ^ baseline.keys())
        raise CompareError(f"the runs cover different items: {only[:5]}")
    if not candidate:
        raise CompareError("no items to compare")
    return [candidate[i] - baseline[i] for i in sorted(candidate)]


def bootstrap_interval(
    differences: list[float], level: float, resamples: int, seed: int
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of `differences`."""
    if not 0 < level < 1:
        raise CompareError("level must be between 0 and 1")
    if resamples < 100:
        raise CompareError("fewer than 100 resamples gives no usable percentile")
    # Resampling for a statistic, not a secret. It has to be repeatable.
    rng = random.Random(seed)  # noqa: S311
    n = len(differences)
    means = sorted(statistics.fmean(rng.choices(differences, k=n)) for _ in range(resamples))
    tail = (1 - level) / 2
    low = means[int(tail * resamples)]
    high = means[min(int((1 - tail) * resamples), resamples - 1)]
    return low, high


def compare(
    candidate: dict[str, float],
    baseline: dict[str, float],
    level: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Everything the gate records about one set: both means, the difference
    and its interval, and what produced the interval."""
    differences = paired_differences(candidate, baseline)
    low, high = bootstrap_interval(differences, level, resamples, seed)
    return {
        "items": len(differences),
        "candidate": round(statistics.fmean(candidate.values()), 4),
        "baseline": round(statistics.fmean(baseline.values()), 4),
        "difference": round(statistics.fmean(differences), 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "level": level,
        "resamples": resamples,
        "seed": seed,
        "improved_items": sum(1 for d in differences if d > 0),
        "worsened_items": sum(1 for d in differences if d < 0),
    }
