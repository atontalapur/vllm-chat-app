"""POST /feedback: ratings in, thumbs-down signals out, and a limit on both.

The endpoint is the only place a client decides what gets written to the
training pipeline's input, so the tests are mostly about what it refuses.
"""

from typing import Any

import pytest
from app.metrics import FEEDBACK, FEEDBACK_RATE_LIMITED
from app.ratelimit import RateLimiter
from app.tracing import FailureSignal
from fastapi.testclient import TestClient

from tests.conftest import VALID_KEY
from tests.test_trace_store import RecordingStore, counter_value

REQUEST_ID = "7b0d6a54-6a37-4f43-8a3e-0d0f5a1c2b3d"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> RecordingStore:
    recording = RecordingStore()
    monkeypatch.setattr("app.main.trace_store", recording)
    return recording


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """A fresh limiter per test: the real one is process-global and would
    carry spent tokens from one test into the next."""
    fake = FakeClock()
    monkeypatch.setattr(
        "app.main.feedback_limiter", RateLimiter(rate_per_s=10.0, burst=3, clock=fake)
    )
    return fake


def rate(client: TestClient, rating: str = "down", key: str | None = VALID_KEY, **body: Any) -> Any:
    headers = {"X-API-Key": key} if key is not None else {}
    return client.post(
        "/feedback", json={"request_id": REQUEST_ID, "rating": rating, **body}, headers=headers
    )


def test_thumbs_down_becomes_a_signal(
    client: TestClient, store: RecordingStore, clock: FakeClock
) -> None:
    before = counter_value(FEEDBACK, rating="down")

    r = rate(client, "down")

    assert r.status_code == 202
    assert r.json() == {"status": "accepted"}
    assert store.signals == [FailureSignal(REQUEST_ID, "thumbs_down")]
    assert counter_value(FEEDBACK, rating="down") == before + 1


def test_thumbs_up_is_counted_and_not_stored(
    client: TestClient, store: RecordingStore, clock: FakeClock
) -> None:
    before = counter_value(FEEDBACK, rating="up")

    assert rate(client, "up").status_code == 202
    assert store.signals == []
    assert counter_value(FEEDBACK, rating="up") == before + 1


def test_needs_the_api_key(client: TestClient, store: RecordingStore, clock: FakeClock) -> None:
    assert rate(client, key=None).status_code == 401
    assert rate(client, key="wrong").status_code == 401
    assert store.signals == []


@pytest.mark.parametrize(
    "body",
    [
        {"request_id": "not-a-uuid", "rating": "down"},
        {"request_id": REQUEST_ID, "rating": "sideways"},
        {"request_id": REQUEST_ID},
        {"rating": "down"},
    ],
)
def test_rejects_malformed_ratings(
    client: TestClient, store: RecordingStore, clock: FakeClock, body: dict[str, str]
) -> None:
    r = client.post("/feedback", json=body, headers={"X-API-Key": VALID_KEY})

    assert r.status_code == 422
    assert store.signals == []


def test_over_the_limit_gets_429_and_writes_nothing(
    client: TestClient, store: RecordingStore, clock: FakeClock
) -> None:
    limited = counter_value(FEEDBACK_RATE_LIMITED)

    statuses = [rate(client).status_code for _ in range(5)]

    assert statuses == [202, 202, 202, 429, 429]
    assert len(store.signals) == 3
    assert counter_value(FEEDBACK_RATE_LIMITED) == limited + 2


def test_429_says_when_to_come_back(
    client: TestClient, store: RecordingStore, clock: FakeClock
) -> None:
    for _ in range(3):
        rate(client)

    r = rate(client)

    assert r.status_code == 429
    assert r.json()["error"] == "rate_limited"
    # 0.1s until the next token, rounded up: the header has no fractions.
    assert r.headers["Retry-After"] == "1"


def test_limit_refills_with_time(
    client: TestClient, store: RecordingStore, clock: FakeClock
) -> None:
    for _ in range(3):
        rate(client)
    assert rate(client).status_code == 429

    clock.now += 0.1

    assert rate(client).status_code == 202
    assert rate(client).status_code == 429


def test_unauthenticated_calls_do_not_spend_the_budget(
    client: TestClient, store: RecordingStore, clock: FakeClock
) -> None:
    for _ in range(10):
        rate(client, key="wrong")

    assert [rate(client).status_code for _ in range(3)] == [202, 202, 202]


def test_a_broken_store_still_returns_202(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    monkeypatch.setattr("app.main.trace_store", RecordingStore(explode=True))

    assert rate(client).status_code == 202


def test_buckets_are_per_key_and_bounded() -> None:
    fake = FakeClock()
    limiter = RateLimiter(rate_per_s=1.0, burst=1, clock=fake, max_keys=2)

    assert limiter.check("a") == 0.0
    assert limiter.check("a") == pytest.approx(1.0)
    assert limiter.check("b") == 0.0
    # A third key evicts the oldest instead of growing the table.
    assert limiter.check("c") == 0.0
    assert len(limiter._buckets) == 2
    assert "a" not in limiter._buckets


def test_feedback_counters_are_exported_at_zero(client: TestClient) -> None:
    body = client.get("/metrics").text

    assert 'feedback_total{rating="up"}' in body
    assert 'feedback_total{rating="down"}' in body
    assert "feedback_rate_limited_total" in body
