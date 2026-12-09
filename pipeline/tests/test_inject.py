"""The synthetic user: ask through the api, judge, rate.

No network. The api is replaced at `_post`, the one place the module opens a
connection, and the judge by an object with the same `score_item`.
"""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.capture import inject  # noqa: E402
from pipeline.eval.judge import ItemScore, JudgeError  # noqa: E402

ITEM = {
    "id": "wb-001-a",
    "prompt": "Who won the 1979 final?",
    "must_include": ["West Indies"],
    "must_not_include": [],
    "judge": {"must_state": [], "must_not_claim": []},
    "gold": "West Indies won.",
    "notes": "",
}


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, request_id: str = "req-1") -> None:
        super().__init__(body)
        self.headers = {"X-Request-ID": request_id}


def sse(*texts: str) -> bytes:
    chunks = [json.dumps({"choices": [{"delta": {"content": t}}]}) for t in texts]
    return "".join(f"data: {c}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


def http_error(code: int, **headers: str) -> urllib.error.HTTPError:
    message = Message()
    for key, value in headers.items():
        message[key.replace("_", "-")] = value
    return urllib.error.HTTPError("http://api", code, "x", message, io.BytesIO(b""))


class FakeApi:
    """Records every call and answers from a script."""

    def __init__(self, chat: Any = None, feedback: list[Any] | None = None) -> None:
        self.chat = chat if chat is not None else FakeResponse(sse("West ", "Indies"))
        self.feedback = feedback or []
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, url: str, api_key: str, body: dict[str, Any], timeout_s: float) -> Any:
        self.calls.append((url, body))
        if url.endswith("/chat/stream"):
            reply = self.chat
        else:
            reply = self.feedback.pop(0) if self.feedback else FakeResponse(b"{}")
        if isinstance(reply, BaseException):
            raise reply
        return reply

    @property
    def ratings(self) -> list[dict[str, Any]]:
        return [body for url, body in self.calls if url.endswith("/feedback")]


class FakeJudge:
    def __init__(self, score: float = 1.0, error: Exception | None = None) -> None:
        self._score, self._error = score, error
        self.seen: list[str] = []

    def score_item(self, item: dict[str, Any], response: str) -> ItemScore:
        self.seen.append(response)
        if self._error:
            raise self._error
        return ItemScore(item_id=item["id"], string_score=self._score, judge_score=None)


def run(api: FakeApi, judge: FakeJudge, monkeypatch: pytest.MonkeyPatch) -> inject.Outcome:
    monkeypatch.setattr(inject, "_post", api)
    return inject.capture_one(ITEM, judge, "http://api", "k", 64, 5.0, 1.0)  # type: ignore[arg-type]


def test_a_wrong_answer_is_rated_down(monkeypatch: pytest.MonkeyPatch) -> None:
    api, judge = FakeApi(), FakeJudge(score=0.0)

    outcome = run(api, judge, monkeypatch)

    assert judge.seen == ["West Indies"]
    assert api.ratings == [{"request_id": "req-1", "rating": "down"}]
    assert (outcome.rating, outcome.score, outcome.error) == ("down", 0.0, None)


def test_a_right_answer_is_rated_up(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi()

    assert run(api, FakeJudge(score=1.0), monkeypatch).rating == "up"
    assert api.ratings == [{"request_id": "req-1", "rating": "up"}]


def test_the_question_goes_through_the_api_at_temperature_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi()

    run(api, FakeJudge(), monkeypatch)

    url, body = api.calls[0]
    assert url == "http://api/chat/stream"
    assert body["messages"] == [{"role": "user", "content": ITEM["prompt"]}]
    assert body["temperature"] == 0


def test_an_api_failure_is_recorded_and_not_rated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The api has already written its own upstream_error signal."""
    api = FakeApi(chat=http_error(502))

    outcome = run(api, FakeJudge(), monkeypatch)

    assert outcome.error == "CaptureError: api returned HTTP 502"
    assert api.ratings == []


def test_a_mid_stream_error_event_is_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    body = b'data: {"error": "upstream_error", "detail": "lost"}\n\n'
    api = FakeApi(chat=FakeResponse(body))

    outcome = run(api, FakeJudge(), monkeypatch)

    assert "stream failed: lost" in (outcome.error or "")
    assert api.ratings == []


def test_an_answer_the_judge_cannot_score_is_not_rated(monkeypatch: pytest.MonkeyPatch) -> None:
    """No verdict, no rating: a guess here would be a made-up training label."""
    api = FakeApi()

    outcome = run(api, FakeJudge(error=JudgeError("no verdict")), monkeypatch)

    assert outcome.error == "JudgeError: no verdict"
    assert outcome.response == "West Indies"
    assert api.ratings == []


def test_rate_waits_out_a_429(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(feedback=[http_error(429, Retry_After="2"), FakeResponse(b"{}")])
    monkeypatch.setattr(inject, "_post", api)
    slept: list[float] = []

    inject.rate("http://api", "k", "req-1", "down", 5.0, sleep=slept.append)

    assert slept == [2.0]
    assert len(api.ratings) == 2


def test_rate_gives_up_when_the_limit_never_clears(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(feedback=[http_error(429, Retry_After="1") for _ in range(10)])
    monkeypatch.setattr(inject, "_post", api)

    with pytest.raises(inject.CaptureError, match="still rate limited"):
        inject.rate("http://api", "k", "req-1", "down", 5.0, sleep=lambda _: None)


def test_summary_counts_each_outcome_once() -> None:
    outcomes = [
        inject.Outcome(id="a", prompt="", rating="down"),
        inject.Outcome(id="b", prompt="", rating="up"),
        inject.Outcome(id="c", prompt="", error="x"),
    ]

    assert inject.summarise(outcomes) == {"sent": 3, "rated_down": 1, "rated_up": 1, "errors": 1}


def test_main_refuses_to_run_without_a_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert inject.main(["--api-key", "", "--judge-model", "m"]) == 2
    assert "API_KEY" in capsys.readouterr().err
