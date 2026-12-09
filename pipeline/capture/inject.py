"""Replay the prompt bank through the api and rate the answers.

    make capture

This is the synthetic user. For each bank prompt it does what a person would:
asks the question through the api (so the request is traced like any other),
reads the answer, and clicks thumbs-down if the answer is wrong. "Wrong" is
decided by the rubric judge against the bank item's claims, the same judge
and the same arithmetic the eval uses.

Two things it deliberately does not do:

- It never writes to the database. Everything lands there the way production
  traffic would, through `/chat/stream` and `/feedback`. If capture is broken,
  this fails the way a user would notice.
- It never touches `pipeline/eval/`. The bank is checked against the eval set
  by `pipeline/bank/bank.py` before a single prompt is sent.

Answers are requested at temperature 0. The run is for making failures on
demand, and a failure that comes and goes with the sampler is a poor one to
build a training example from.

Standard library only: runs in the api image with no install step.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.bank import bank  # noqa: E402
from pipeline.eval.judge import Judge, JudgeError  # noqa: E402

# How many times a 429 from /feedback is waited out before giving up on that
# rating. The limit is 10 per second and this sends one at a time, so a second
# attempt is already unusual.
_MAX_RATE_LIMIT_RETRIES = 3


@dataclass
class Outcome:
    """What happened to one prompt."""

    id: str
    prompt: str
    request_id: str | None = None
    response: str | None = None
    score: float | None = None
    tripped_trap: bool = False
    rating: str | None = None
    error: str | None = None


class CaptureError(Exception):
    """One prompt could not be completed."""


def _post(url: str, api_key: str, body: dict[str, Any], timeout_s: float) -> Any:
    request = urllib.request.Request(  # noqa: S310 - operator-supplied url of this stack's api
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-API-Key": api_key},
    )
    return urllib.request.urlopen(request, timeout=timeout_s)  # noqa: S310


def ask(
    api_url: str, api_key: str, prompt: str, max_tokens: int, timeout_s: float
) -> tuple[str, str]:
    """One answer through the api. Returns (request_id, text)."""
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    try:
        with _post(f"{api_url}/chat/stream", api_key, body, timeout_s) as response:
            request_id = response.headers.get("X-Request-ID", "")
            text: list[str] = []
            for raw in response:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data: ") or line.endswith("[DONE]"):
                    continue
                try:
                    chunk = json.loads(line[len("data: ") :])
                except json.JSONDecodeError:
                    continue
                if "error" in chunk:
                    # The api reports a mid-stream upstream failure on the
                    # stream itself. It has already recorded the signal.
                    raise CaptureError(f"stream failed: {chunk.get('detail')}")
                choices = chunk.get("choices") or [{}]
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    text.append(content)
    except urllib.error.HTTPError as exc:
        raise CaptureError(f"api returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise CaptureError(f"cannot reach api at {api_url}: {exc}") from exc
    if not request_id:
        raise CaptureError("api response carried no X-Request-ID")
    return request_id, "".join(text)


def rate(
    api_url: str,
    api_key: str,
    request_id: str,
    rating: str,
    timeout_s: float,
    sleep: Any = time.sleep,
) -> None:
    """Send one rating, waiting out the rate limit."""
    for _ in range(_MAX_RATE_LIMIT_RETRIES + 1):
        try:
            with _post(
                f"{api_url}/feedback",
                api_key,
                {"request_id": request_id, "rating": rating},
                timeout_s,
            ):
                return
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise CaptureError(f"feedback returned HTTP {exc.code}") from exc
            sleep(float(exc.headers.get("Retry-After", "1")))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise CaptureError(f"cannot reach api at {api_url}: {exc}") from exc
    raise CaptureError("feedback still rate limited after retries")


def capture_one(
    item: dict[str, Any],
    judge: Judge,
    api_url: str,
    api_key: str,
    max_tokens: int,
    timeout_s: float,
    fail_below: float,
) -> Outcome:
    """Ask, judge, rate. Records a failure rather than raising, so one bad
    prompt does not end a run that has already sent the others."""
    outcome = Outcome(id=item["id"], prompt=item["prompt"])
    try:
        outcome.request_id, outcome.response = ask(
            api_url, api_key, item["prompt"], max_tokens, timeout_s
        )
        scored = judge.score_item(item, outcome.response)
        outcome.score = scored.score
        outcome.tripped_trap = scored.tripped_trap
        rating = "down" if scored.score < fail_below else "up"
        rate(api_url, api_key, outcome.request_id, rating, timeout_s)
        outcome.rating = rating
    except (CaptureError, JudgeError) as exc:
        outcome.error = f"{type(exc).__name__}: {exc}"
    return outcome


def summarise(outcomes: list[Outcome]) -> dict[str, int]:
    return {
        "sent": len(outcomes),
        "rated_down": sum(1 for o in outcomes if o.rating == "down"),
        "rated_up": sum(1 for o in outcomes if o.rating == "up"),
        "errors": sum(1 for o in outcomes if o.error is not None),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--bank", type=Path, default=Path("pipeline/bank/worldcup-bank-v1.jsonl"))
    parser.add_argument("--eval-set", type=Path, default=Path("pipeline/eval/worldcup-v1.jsonl"))
    parser.add_argument("--api-url", default=os.environ.get("API_URL", "http://api:8080"))
    parser.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    parser.add_argument(
        "--judge-url", default=os.environ.get("VLLM_BASE_URL", "http://vllm:8000/v1")
    )
    parser.add_argument("--judge-model", default=os.environ.get("MODEL_ID", ""))
    parser.add_argument("--limit", type=int, default=None, help="send only the first N prompts")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument(
        "--fail-below",
        type=float,
        default=1.0,
        help="rate an answer down when its item score is below this (default: any miss)",
    )
    parser.add_argument("--out", type=Path, help="write per-prompt outcomes here as JSON")
    args = parser.parse_args(argv)

    if not args.api_key or not args.judge_model:
        print("error: API_KEY and MODEL_ID must be set (or passed as flags)", file=sys.stderr)
        return 2

    errors = bank.validate(args.bank, args.eval_set)
    if errors:
        print(f"error: {args.bank} is not usable: {errors[0]}", file=sys.stderr)
        return 2
    items = bank.load(args.bank)[: args.limit]

    judge = Judge(base_url=args.judge_url, judge_model=args.judge_model, timeout_s=args.timeout_s)
    api_url = args.api_url.rstrip("/")
    print(f"Sending {len(items)} prompts to {api_url}, judged by {args.judge_model}")

    outcomes: list[Outcome] = []
    for item in items:
        outcome = capture_one(
            item, judge, api_url, args.api_key, args.max_tokens, args.timeout_s, args.fail_below
        )
        outcomes.append(outcome)
        mark = outcome.rating or "error"
        shown = "" if outcome.score is None else f"{outcome.score:.2f}"
        print(f"  {outcome.id:<10} {mark:<5} {shown:<5} {outcome.error or ''}".rstrip())

    summary = summarise(outcomes)
    print(
        f"\n{summary['sent']} sent: {summary['rated_down']} rated down, "
        f"{summary['rated_up']} rated up, {summary['errors']} errors"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {
                    "bank": str(args.bank),
                    "judge_model": args.judge_model,
                    "fail_below": args.fail_below,
                    "summary": summary,
                    "outcomes": [asdict(o) for o in outcomes],
                },
                indent=2,
            )
            + "\n"
        )
    # A run where nothing could be rated captured nothing.
    return 0 if summary["rated_down"] + summary["rated_up"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
