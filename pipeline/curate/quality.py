"""Quality filters: drop selected traces that cannot make a sound example.

    make curate

Runs after selection and before corrections, so no judge call is spent on a
trace that is about to be thrown away. A selected trace is rejected when:

    empty_response     the model returned nothing
    truncated          generation stopped on max_tokens (finish_reason length)
    no_finish_reason   the stream ended without one, which is what a
                       connection lost mid-answer leaves behind
    prompt_too_long    the conversation is over CURATE_MAX_PROMPT_CHARS

The first three share a reason for being here. The trace was selected because
something said the answer was bad, and for these the cheapest explanation is
that the answer was cut off, not that the model was wrong. A correction would
then teach the model a fact it may already have had. The fourth keeps one
pasted document from becoming a training example several thousand tokens long.

Rejected traces get `curation_status = 'rejected_quality'` and the reason in
`rejection_reason`. Nothing is deleted.

One SQL statement, like selection, and for the same reason: the rule and the
write cannot disagree. Runs in the `pipeline` job image.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# First matching reason wins, in this order: an empty response usually has no
# finish_reason either, and "empty" is the more useful thing to be told.
REJECT_LOW_QUALITY = """
WITH judged AS (
    SELECT
        t.request_id,
        CASE
            WHEN btrim(t.response) = '' THEN 'empty_response'
            WHEN t.finish_reason = 'length' THEN 'truncated'
            WHEN t.finish_reason IS NULL THEN 'no_finish_reason'
            WHEN (SELECT COALESCE(sum(length(m->>'content')), 0)
                  FROM jsonb_array_elements(t.messages) m) > %(max_prompt_chars)s::int
                THEN 'prompt_too_long'
        END AS reason
    FROM traces t
    WHERE t.curation_status = 'selected'
)
UPDATE traces t
SET curation_status = 'rejected_quality',
    rejection_reason = j.reason
FROM judged j
WHERE j.request_id = t.request_id
  AND j.reason IS NOT NULL
RETURNING t.request_id, t.rejection_reason
"""

COUNT_SELECTED = "SELECT count(*) FROM traces WHERE curation_status = 'selected'"


class ConfigError(Exception):
    """An environment variable holds something the filters cannot use."""


@dataclass(frozen=True)
class QualityConfig:
    # 4000 characters is roughly 1000 tokens of English. The bank's longest
    # prompt is under 150, so this only ever catches pasted text.
    max_prompt_chars: int = 4000

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> QualityConfig:
        env = os.environ if env is None else env
        raw = env.get("CURATE_MAX_PROMPT_CHARS", "").strip()
        if not raw:
            return cls()
        try:
            value = int(raw)
        except ValueError as exc:
            raise ConfigError(f"CURATE_MAX_PROMPT_CHARS={raw!r} is not a whole number") from exc
        if value <= 0:
            raise ConfigError("CURATE_MAX_PROMPT_CHARS must be positive")
        return cls(max_prompt_chars=value)

    def params(self) -> dict[str, Any]:
        return {"max_prompt_chars": self.max_prompt_chars}


def funnel(selected: int, rejected: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "selected": selected,
        "rejected": len(rejected),
        "kept": selected - len(rejected),
        "by_reason": dict(sorted(Counter(reason for _, reason in rejected).items())),
    }


def run(dsn: str, config: QualityConfig) -> dict[str, Any]:
    import psycopg

    with psycopg.connect(dsn) as conn:
        selected = conn.execute(COUNT_SELECTED).fetchone()
        rows = conn.execute(REJECT_LOW_QUALITY, config.params()).fetchall()
    return funnel(selected[0] if selected else 0, [(r[0], r[1]) for r in rows])


def main() -> int:
    dsn = os.environ.get("CURATE_DB_URL", "")
    if not dsn:
        print("error: CURATE_DB_URL is not set", file=sys.stderr)
        return 2
    try:
        config = QualityConfig.from_env()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"stage": "quality", "config": config.params(), **run(dsn, config)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
