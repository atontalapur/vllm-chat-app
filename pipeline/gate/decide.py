"""The promotion rule.

A candidate adapter is promoted only if both hold:

(a) **It fixes failures.** On the held-out set, built from failures the
    adapter never trained on, the interval around the score difference lies
    wholly above zero. A higher mean is not enough: with a few dozen items a
    mean moves by chance.

(b) **It breaks nothing else.** On the general regression set its score has
    not dropped by more than `GATE_REGRESSION_TOLERANCE`. The target set
    (`worldcup-v2`), when one is scored, has its own `GATE_TARGET_TOLERANCE`.

(a) asks for evidence of improvement and (b) only for the absence of a clear
drop, on purpose. The adapter was trained to change (a), so it has to show
it did. Nothing was done to (b), so the default is that it is unchanged, and
the tolerance is there to absorb the judge's own noise.

**Why 0.05 for regression.** One item is 0.033 of the 30-item set. A tolerance
below one item would reject a candidate for a single flipped judgement. 0.05
allows one item and no more.

**Why 0.03 for the target.** One item is 0.006 of the 155-item set, so 0.03
allows four. Per-item changes in runs 1 to 3 had a standard deviation of 0.215
on `worldcup-v1`. If that holds here, 0.03 rejects a harmless candidate about 4%
of the time and catches a true drop of 0.05 about 88% of the time. At 0.05 those
are under 1% and 50%. Set on 2026-12-25, before run 4 and before any adapter was
scored on the set. Runs 1 to 3 were gated at 0.05 on `worldcup-v1`.

**Why the target is also held to the base model.** The baseline is the served
adapter, so each promotion could lose 0.03 against the last and the losses
would add up unseen. When an adapter is served, the candidate may also be at
most `GATE_BASE_TARGET_TOLERANCE` (0.05) below the base model on the target
set. With the same standard deviation, 0.05 rejects a candidate level with the
base under 1% of the time, and one that is truly 0.024 below it, which is where
run 3 measured on `worldcup-v1`, about 7%. Set on 2026-12-27, before run 4.

**Too few held-out items is a rejection**, not a pass. Below
`GATE_MIN_HELDOUT_ITEMS` the interval is too wide to mean anything.

Standard library only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

PROMOTE = "promote"
REJECT = "reject"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class GateConfig:
    confidence: float = 0.95
    regression_tolerance: float = 0.05
    target_tolerance: float = 0.03
    base_target_tolerance: float = 0.05
    min_heldout_items: int = 5
    resamples: int = 10_000
    seed: int = 0

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> GateConfig:
        def read(name: str, kind: type, default: Any) -> Any:
            raw = env.get(name, "").strip()
            if not raw:
                return default
            try:
                return kind(raw)
            except ValueError as exc:
                raise ConfigError(f"{name}={raw!r} is not a valid {kind.__name__}") from exc

        config = cls(
            confidence=read("GATE_CONFIDENCE", float, cls.confidence),
            regression_tolerance=read("GATE_REGRESSION_TOLERANCE", float, cls.regression_tolerance),
            target_tolerance=read("GATE_TARGET_TOLERANCE", float, cls.target_tolerance),
            base_target_tolerance=read(
                "GATE_BASE_TARGET_TOLERANCE", float, cls.base_target_tolerance
            ),
            min_heldout_items=read("GATE_MIN_HELDOUT_ITEMS", int, cls.min_heldout_items),
            resamples=read("GATE_BOOTSTRAP_RESAMPLES", int, cls.resamples),
            seed=read("GATE_SEED", int, cls.seed),
        )
        if not 0.5 <= config.confidence < 1:
            raise ConfigError("GATE_CONFIDENCE must be at least 0.5 and below 1")
        if not 0 <= config.regression_tolerance < 1:
            raise ConfigError("GATE_REGRESSION_TOLERANCE must be at least 0 and below 1")
        if not 0 <= config.target_tolerance < 1:
            raise ConfigError("GATE_TARGET_TOLERANCE must be at least 0 and below 1")
        if not 0 <= config.base_target_tolerance < 1:
            raise ConfigError("GATE_BASE_TARGET_TOLERANCE must be at least 0 and below 1")
        if config.min_heldout_items < 1:
            raise ConfigError("GATE_MIN_HELDOUT_ITEMS must be at least 1")
        if config.resamples < 100:
            raise ConfigError("GATE_BOOTSTRAP_RESAMPLES must be at least 100")
        return config


@dataclass(frozen=True)
class Decision:
    decision: str
    reason: str
    # Check name to whether it passed, in the order they were applied.
    checks: dict[str, bool]


def decide(
    heldout: dict[str, Any],
    regression: dict[str, Any],
    target: dict[str, Any] | None,
    config: GateConfig,
    base_target: dict[str, Any] | None = None,
) -> Decision:
    """Apply the rule to comparisons from `stats.compare`. Every check runs,
    so a rejection names everything that was wrong, not just the first.

    `base_target` is the candidate against the base model on the target set,
    given only when the baseline is a served adapter."""
    checks: dict[str, bool] = {}
    failures: list[str] = []

    enough = heldout["items"] >= config.min_heldout_items
    checks["heldout_enough_items"] = enough
    if not enough:
        failures.append(
            f"held-out set has {heldout['items']} items, need {config.min_heldout_items}"
        )

    improved = heldout["ci_low"] > 0
    checks["heldout_improved"] = improved
    if not improved:
        failures.append(
            f"no clear improvement on held-out failures: {_change(heldout)}, "
            "interval does not exclude zero"
        )

    for name, label, comparison, tolerance in (
        ("regression", "regression set", regression, config.regression_tolerance),
        ("target", "target set", target, config.target_tolerance),
        (
            "base_target",
            "target set against the base model",
            base_target,
            config.base_target_tolerance,
        ),
    ):
        if comparison is None:
            continue
        held = comparison["difference"] >= -tolerance
        checks[f"{name}_within_tolerance"] = held
        if not held:
            failures.append(f"{label} dropped by more than {tolerance}: {_change(comparison)}")

    if failures:
        return Decision(REJECT, "; ".join(failures), checks)
    reason = (
        f"held-out failures improved: {_change(heldout)}; "
        f"regression set within {config.regression_tolerance}: {_change(regression)}"
    )
    return Decision(PROMOTE, reason, checks)


def _change(c: dict[str, Any]) -> str:
    level = round(c["level"] * 100)
    return (
        f"{c['baseline']:.3f} to {c['candidate']:.3f} "
        f"({c['difference']:+.3f}, {level}% interval {c['ci_low']:+.3f} to {c['ci_high']:+.3f})"
    )
