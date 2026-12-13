"""Corrections: give each selected trace the answer it should have had.

    make curate

For every selected trace that has no correction yet:

1. Take the prompt. Only single-question conversations are handled: one user
   message, with or without a system message. A multi-turn trace has no bank
   item that could match it and is left for the teacher source (S3-9).
2. Look the prompt up in the prompt bank, ignoring case and spacing. A match
   gives the corrected target: the item's `gold` answer.
3. Check the target. The judge scores `gold` against the item's own claims,
   once per fact. Gold that fails is a bad bank item: it is reported and its
   traces get no correction, so it cannot become a training target.
4. Score the trace's original response with the same judge and store it in
   `traces.judge_score`. This is the number the low_judge_score reason in
   `select.py` reads, and it records how wrong the answer was.

A trace with no bank match stays selected with no correction. Export (S3-5)
only takes traces that have a verified one.

`CORRECT_VERIFY=off` skips steps 3 and 4 and stores the correction with
`verified = false`. It exists for the database check in CI, which has no
model server. Rows written that way are not exportable until verified.

Runs in the `pipeline` job image. psycopg is imported inside `run`, so the
logic here and its tests need only the standard library.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.bank import bank  # noqa: E402
from pipeline.eval.judge import ItemScore, Judge, JudgeError  # noqa: E402

_WHITESPACE = re.compile(r"\s+")

PENDING = """
SELECT t.request_id, t.messages, t.response
FROM traces t
LEFT JOIN corrections c USING (request_id)
WHERE t.curation_status = 'selected' AND c.request_id IS NULL
ORDER BY t.created_at, t.request_id
"""

# ON CONFLICT names its target here because curator holds SELECT. Two
# overlapping runs then insert each correction once.
INSERT_CORRECTION = """
INSERT INTO corrections (request_id, target, source, item_id, verified)
VALUES (%s, %s, 'bank', %s, %s)
ON CONFLICT (request_id) DO NOTHING
"""

SET_JUDGE_SCORE = "UPDATE traces SET judge_score = %s WHERE request_id = %s"


class Scorer(Protocol):
    def score_item(self, item: dict[str, Any], response: str) -> ItemScore: ...


def normalise(prompt: str) -> str:
    return _WHITESPACE.sub(" ", prompt).strip().casefold()


def single_prompt(messages: object) -> str | None:
    """The user's question, if the conversation is exactly one question."""
    if not isinstance(messages, list):
        return None
    turns = [m for m in messages if isinstance(m, dict) and m.get("role") != "system"]
    if len(turns) != 1 or turns[0].get("role") != "user":
        return None
    content = turns[0].get("content")
    return content if isinstance(content, str) and content.strip() else None


def index_bank(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {normalise(item["prompt"]): item for item in items}


@dataclass(frozen=True)
class Correction:
    request_id: str
    target: str
    item_id: str
    verified: bool
    # The judge's score of the trace's original response. None when
    # verification is off or the judge could not score it.
    response_score: float | None = None


@dataclass
class Plan:
    """What one run decided, before anything is written."""

    pending: int = 0
    corrections: list[Correction] = field(default_factory=list)
    no_match: list[str] = field(default_factory=list)
    bad_gold: dict[str, str] = field(default_factory=dict)
    judge_errors: dict[str, str] = field(default_factory=dict)
    skipped_for_bad_gold: list[str] = field(default_factory=list)

    def funnel(self) -> dict[str, Any]:
        return {
            "pending": self.pending,
            "corrected": len(self.corrections),
            "verified": sum(1 for c in self.corrections if c.verified),
            "no_bank_match": len(self.no_match),
            "skipped_bad_gold": len(self.skipped_for_bad_gold),
            "bad_gold_facts": dict(sorted(self.bad_gold.items())),
            "judge_errors": dict(sorted(self.judge_errors.items())),
        }


def plan(
    pending: list[tuple[str, object, str]],
    items: list[dict[str, Any]],
    judge: Scorer | None,
) -> Plan:
    """Decide a correction for each pending trace. Writes nothing.

    `judge` is None when verification is off.
    """
    index = index_bank(items)
    result = Plan(pending=len(pending))
    # Gold is shared by every phrasing of a fact, so it is judged once per
    # fact, not once per trace.
    gold_ok: dict[str, bool] = {}

    for request_id, messages, response in pending:
        prompt = single_prompt(messages)
        item = index.get(normalise(prompt)) if prompt is not None else None
        if item is None:
            result.no_match.append(request_id)
            continue

        if judge is None:
            result.corrections.append(Correction(request_id, item["gold"], item["id"], False))
            continue

        fact = bank.fact_id(item["id"])
        if fact not in gold_ok:
            try:
                score = judge.score_item(item, item["gold"]).score
                gold_ok[fact] = score == 1.0
                if not gold_ok[fact]:
                    result.bad_gold[fact] = f"gold scores {score:.2f} against its own claims"
            except JudgeError as exc:
                # Not cached as bad: the judge failing is not the gold failing.
                result.judge_errors[request_id] = str(exc)
                continue
        if not gold_ok[fact]:
            result.skipped_for_bad_gold.append(request_id)
            continue

        response_score: float | None = None
        try:
            response_score = judge.score_item(item, response).score
        except JudgeError as exc:
            # The correction is still good. Only the trace's own score is lost.
            result.judge_errors[request_id] = str(exc)
        result.corrections.append(
            Correction(request_id, item["gold"], item["id"], True, response_score)
        )
    return result


def run(dsn: str, items: list[dict[str, Any]], judge: Scorer | None) -> dict[str, Any]:
    import psycopg

    with psycopg.connect(dsn) as conn:
        pending = [(r[0], r[1], r[2]) for r in conn.execute(PENDING).fetchall()]
        decided = plan(pending, items, judge)
        for c in decided.corrections:
            conn.execute(INSERT_CORRECTION, (c.request_id, c.target, c.item_id, c.verified))
            if c.response_score is not None:
                conn.execute(SET_JUDGE_SCORE, (c.response_score, c.request_id))
    return decided.funnel()


def main() -> int:
    dsn = os.environ.get("CURATE_DB_URL", "")
    if not dsn:
        print("error: CURATE_DB_URL is not set", file=sys.stderr)
        return 2
    bank_path = Path(os.environ.get("BANK", "pipeline/bank/worldcup-bank-v1.jsonl"))
    try:
        items = bank.load(bank_path)
    except (bank.BankError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    judge: Judge | None = None
    if os.environ.get("CORRECT_VERIFY", "on").strip().lower() != "off":
        judge_url, judge_model = os.environ.get("JUDGE_URL", ""), os.environ.get("JUDGE_MODEL", "")
        if not judge_url or not judge_model:
            print(
                "error: JUDGE_URL and JUDGE_MODEL must be set, or CORRECT_VERIFY=off",
                file=sys.stderr,
            )
            return 2
        judge = Judge(base_url=judge_url, judge_model=judge_model)

    result = {
        "stage": "correct",
        "bank": str(bank_path),
        "verify": judge is not None,
        **run(dsn, items, judge),
    }
    print(json.dumps(result, indent=2))
    # Bad gold is a broken bank, which a person has to fix. Fail loudly.
    return 1 if result["bad_gold_facts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
