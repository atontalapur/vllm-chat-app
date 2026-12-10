"""Which model name goes upstream, and what happens when the answer changes,
the registry stops answering, or vLLM does not have the adapter."""

import asyncio
import json

import app.main as main
import httpx
import pytest
from app.active_model import ActiveModel
from app.metrics import ACTIVE_MODEL, ACTIVE_MODEL_FALLBACKS, REGISTRY_READ_FAILURES
from fastapi.testclient import TestClient

from tests.conftest import UPSTREAM_URL, VALID_KEY, sse

BASE = "test-model"
CHUNK = json.dumps({"id": "cmpl-1", "choices": [{"delta": {"content": "hi"}}]})


class Registry(ActiveModel):
    """An ActiveModel whose database read is a list of scripted answers: an
    adapter name, None for the base model, or an exception to raise."""

    def __init__(self, answers: list, refresh_s: float = 5.0) -> None:
        super().__init__(
            dsn="postgresql://unused", base_model=BASE, refresh_s=refresh_s, timeout_s=1
        )
        self.answers = answers
        self.reads = 0

    async def _read(self) -> str | None:
        self.reads += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def served_models() -> list[str]:
    return [s.labels["model"] for m in ACTIVE_MODEL.collect() for s in m.samples]


async def test_the_base_model_is_served_before_anything_is_promoted() -> None:
    model = Registry([None])
    assert model.current() == BASE
    assert await model.refresh() is True
    assert model.current() == BASE


async def test_a_promotion_is_picked_up_on_the_next_refresh() -> None:
    model = Registry([None, "ad-1"])
    await model.refresh()
    assert model.current() == BASE
    await model.refresh()
    assert model.current() == "ad-1"
    assert served_models() == ["ad-1"]


async def test_a_rollback_to_the_base_model_is_picked_up() -> None:
    model = Registry(["ad-1", None])
    await model.refresh()
    await model.refresh()
    assert model.current() == BASE
    assert served_models() == [BASE]


async def test_current_never_touches_the_database() -> None:
    model = Registry(["ad-1"])
    await model.refresh()
    for _ in range(100):
        model.current()
    assert model.reads == 1


async def test_a_failed_lookup_keeps_the_last_known_adapter() -> None:
    failures = REGISTRY_READ_FAILURES.labels(reader="active_model")
    before = failures._value.get()
    model = Registry(["ad-1", ConnectionError("postgres is down")])
    await model.refresh()
    assert await model.refresh() is False
    assert model.current() == "ad-1"
    assert failures._value.get() == before + 1


async def test_a_lookup_that_hangs_is_cut_off_and_keeps_the_last_answer() -> None:
    class Hung(Registry):
        async def _read(self) -> str | None:
            await asyncio.sleep(30)
            return "never"

    model = Hung(["unused"])
    model._timeout_s = 0.05
    assert await model.refresh() is False
    assert model.current() == BASE


async def test_a_failure_before_any_success_serves_the_base_model() -> None:
    model = Registry([ConnectionError("no route")])
    await model.refresh()
    assert model.current() == BASE


async def test_the_poller_refreshes_on_its_interval_and_stops_cleanly() -> None:
    model = Registry([None, "ad-1"], refresh_s=0.01)
    await model.start()
    await asyncio.sleep(0.1)
    assert model.current() == "ad-1"
    await model.aclose()
    reads = model.reads
    await asyncio.sleep(0.05)
    assert model.reads == reads


@pytest.mark.parametrize("dsn,refresh_s", [("", 5.0), ("postgresql://x", 0.0)])
async def test_without_a_store_or_an_interval_the_lookup_is_off(dsn: str, refresh_s: float) -> None:
    model = ActiveModel(dsn=dsn, base_model=BASE, refresh_s=refresh_s, timeout_s=1)
    await model.start()
    assert model.enabled is False
    assert model.current() == BASE
    await model.aclose()


@pytest.fixture
def promoted(monkeypatch: pytest.MonkeyPatch) -> str:
    """The api believing `ad-1` is promoted."""
    model = Registry(["ad-1"])
    model._current = "ad-1"
    monkeypatch.setattr(main, "active_model", model)
    return "ad-1"


def chat(client: TestClient, body: dict[str, object]) -> httpx.Response:
    return client.post("/chat/stream", json=body, headers={"X-API-Key": VALID_KEY})


def test_the_promoted_adapter_is_the_model_sent_upstream(
    client: TestClient, respx_mock, valid_body, promoted: str
) -> None:
    route = respx_mock.post(UPSTREAM_URL).mock(return_value=httpx.Response(200, text=sse(CHUNK)))
    assert chat(client, valid_body).status_code == 200
    assert json.loads(route.calls.last.request.content)["model"] == "ad-1"


def test_the_trace_records_the_model_that_answered(
    client: TestClient, respx_mock, valid_body, promoted: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    traces = []
    monkeypatch.setattr(main.trace_store, "submit", traces.append)
    respx_mock.post(UPSTREAM_URL).mock(return_value=httpx.Response(200, text=sse(CHUNK)))
    chat(client, valid_body)
    assert [t.model for t in traces] == ["ad-1"]


def test_an_adapter_vllm_does_not_have_falls_back_to_the_base_model(
    client: TestClient, respx_mock, valid_body, promoted: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    traces = []
    monkeypatch.setattr(main.trace_store, "submit", traces.append)
    before = ACTIVE_MODEL_FALLBACKS._value.get()

    def upstream(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["model"] == "ad-1":
            return httpx.Response(404, text="The model `ad-1` does not exist.")
        return httpx.Response(200, text=sse(CHUNK))

    route = respx_mock.post(UPSTREAM_URL).mock(side_effect=upstream)
    response = chat(client, valid_body)

    assert response.status_code == 200 and "hi" in response.text
    assert [json.loads(c.request.content)["model"] for c in route.calls] == ["ad-1", BASE]
    assert [t.model for t in traces] == [BASE]
    assert ACTIVE_MODEL_FALLBACKS._value.get() == before + 1


def test_a_404_for_the_base_model_is_still_a_502(
    client: TestClient, respx_mock, valid_body
) -> None:
    route = respx_mock.post(UPSTREAM_URL).mock(return_value=httpx.Response(404, text="nope"))
    assert chat(client, valid_body).status_code == 502
    assert route.call_count == 1


def test_a_fallback_that_also_fails_is_a_502(
    client: TestClient, respx_mock, valid_body, promoted: str
) -> None:
    respx_mock.post(UPSTREAM_URL).mock(return_value=httpx.Response(404, text="nope"))
    assert chat(client, valid_body).status_code == 502
