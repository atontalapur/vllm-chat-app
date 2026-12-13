"""Failure selection: mark the traces worth turning into training examples.

    make curate

A trace is selected when at least one reason applies:

    low_logprob       mean_logprob below CURATE_MAX_MEAN_LOGPROB
    low_judge_score   judge_score below CURATE_MAX_JUDGE_SCORE
    regenerated       the same conversation was sent again within
                      CURATE_REGENERATE_WINDOW_S, which is what a user does
                      when the first answer was no good
    <signal kind>     a failure_signals row of a kind in CURATE_SIGNALS,
                      thumbs_down by default

Selection is one SQL statement, `SELECT_FAILURES` below. The thresholds are
environment variables read at run time, so tuning them (S6-4) is an edit to
`.env`, not to code. An empty value switches that reason off.

Only traces nobody has looked at (`curation_status IS NULL`) are considered,
and a trace that matches nothing is left that way. It is examined again on the
next run, which is what lets a thumbs-down that arrives late, or a loosened
threshold, still pick it up. The cost is that the working set never shrinks on
its own. At this stack's volume that is a table scan of a few thousand rows.

The reasons are stored on the row in `selection_reasons`, so the funnel can be
rebuilt from the table.

Runs in the `pipeline` job image, which carries psycopg. The import is inside
`run` so the config and the tests need nothing but the standard library.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# Kinds a trace can be selected on. upstream_error is absent on purpose: a
# request that never reached the model has no trace and nothing to correct.
SELECTABLE_SIGNALS = frozenset({"thumbs_down", "stream_interrupted", "truncated"})

# One statement, so a trace cannot be read under one set of thresholds and
# marked under another. NULL thresholds make their comparison NULL, which the
# CASE treats as "no", so an unset reason needs no branch here.
SELECT_FAILURES = """
WITH candidates AS (
    SELECT
        t.request_id,
        array_remove(ARRAY[
            CASE WHEN t.mean_logprob < %(max_mean_logprob)s::float8
                 THEN 'low_logprob' END,
            CASE WHEN t.judge_score < %(max_judge_score)s::float8
                 THEN 'low_judge_score' END,
            CASE WHEN %(regenerate_window_s)s::float8 > 0 AND EXISTS (
                     SELECT 1 FROM traces again
                     WHERE again.messages = t.messages
                       AND again.request_id <> t.request_id
                       AND again.created_at > t.created_at
                       AND again.created_at <= t.created_at
                           + make_interval(secs => %(regenerate_window_s)s::float8))
                 THEN 'regenerated' END
        ], NULL)
        || COALESCE((
            SELECT array_agg(DISTINCT s.kind ORDER BY s.kind)
            FROM failure_signals s
            WHERE s.request_id = t.request_id
              AND s.kind = ANY(%(signal_kinds)s::text[])
        ), '{}') AS reasons
    FROM traces t
    WHERE t.curation_status IS NULL
)
UPDATE traces t
SET curation_status = 'selected',
    selection_reasons = c.reasons
FROM candidates c
WHERE c.request_id = t.request_id
  AND cardinality(c.reasons) > 0
RETURNING t.request_id, t.selection_reasons
"""

COUNT_UNPROCESSED = "SELECT count(*) FROM traces WHERE curation_status IS NULL"


class ConfigError(Exception):
    """An environment variable holds something selection cannot use."""


def _optional_float(env: Mapping[str, str], name: str, default: float | None) -> float | None:
    raw = env.get(name)
    if raw is None:
        return default
    if not raw.strip():
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name}={raw!r} is not a number") from exc


@dataclass(frozen=True)
class SelectionConfig:
    """Thresholds, as read from the environment.

    The defaults are starting points, not measurements. -0.7 is a mean token
    probability of about 0.5, and 1.0 selects any answer the judge marked
    down at all. S6-4 replaces both with values chosen from observed runs.
    """

    max_mean_logprob: float | None = -0.7
    max_judge_score: float | None = 1.0
    regenerate_window_s: float = 300.0
    signal_kinds: tuple[str, ...] = ("thumbs_down",)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> SelectionConfig:
        env = os.environ if env is None else env
        default = cls()

        raw_kinds = env.get("CURATE_SIGNALS")
        if raw_kinds is None:
            kinds = default.signal_kinds
        else:
            kinds = tuple(sorted({k.strip() for k in raw_kinds.split(",") if k.strip()}))
            unknown = set(kinds) - SELECTABLE_SIGNALS
            if unknown:
                raise ConfigError(
                    f"CURATE_SIGNALS has {sorted(unknown)}; "
                    f"choose from {sorted(SELECTABLE_SIGNALS)}"
                )

        window = _optional_float(env, "CURATE_REGENERATE_WINDOW_S", default.regenerate_window_s)
        return cls(
            max_mean_logprob=_optional_float(
                env, "CURATE_MAX_MEAN_LOGPROB", default.max_mean_logprob
            ),
            max_judge_score=_optional_float(env, "CURATE_MAX_JUDGE_SCORE", default.max_judge_score),
            regenerate_window_s=window or 0.0,
            signal_kinds=kinds,
        )

    def params(self) -> dict[str, Any]:
        return {
            "max_mean_logprob": self.max_mean_logprob,
            "max_judge_score": self.max_judge_score,
            "regenerate_window_s": self.regenerate_window_s,
            "signal_kinds": list(self.signal_kinds),
        }


def funnel(examined: int, selected: list[tuple[str, list[str]]]) -> dict[str, Any]:
    """Counts for the stage report. A trace with two reasons counts under
    both, so the per-reason numbers can add up to more than `selected`."""
    by_reason = Counter(reason for _, reasons in selected for reason in reasons)
    return {
        "examined": examined,
        "selected": len(selected),
        "left_unprocessed": examined - len(selected),
        "by_reason": dict(sorted(by_reason.items())),
    }


def run(dsn: str, config: SelectionConfig) -> dict[str, Any]:
    import psycopg

    with psycopg.connect(dsn) as conn:
        examined = conn.execute(COUNT_UNPROCESSED).fetchone()
        rows = conn.execute(SELECT_FAILURES, config.params()).fetchall()
    return funnel(examined[0] if examined else 0, [(r[0], list(r[1])) for r in rows])


def main() -> int:
    dsn = os.environ.get("CURATE_DB_URL", "")
    if not dsn:
        print("error: CURATE_DB_URL is not set", file=sys.stderr)
        return 2
    try:
        config = SelectionConfig.from_env()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    result = {"stage": "select", "config": config.params(), **run(dsn, config)}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
