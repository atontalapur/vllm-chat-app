"""Promote, rollback and sync, against an in-memory registry and a recording
server. The SQL and its constraints run for real in scripts/check-curation.sh."""

import pytest

from pipeline import registry
from pipeline.serve import lora, promote


class FakeRegistry:
    """Just enough of the registry tables to answer promote's queries."""

    def __init__(self):
        self.decisions: list[dict] = []
        self.promotions: list[dict] = []

    def decide(self, adapter: str, decision: str, reason: str = "scores") -> int:
        self.decisions.append(
            {
                "id": len(self.decisions) + 1,
                "adapter": adapter,
                "decision": decision,
                "reason": reason,
            }
        )
        return len(self.decisions)

    def execute(self, sql, params=()):
        row = None
        if sql == registry.SERVED_ADAPTER:
            row = (self.promotions[-1]["adapter"],) if self.promotions else None
        elif sql == registry.LATEST_DECISION:
            if self.decisions:
                d = self.decisions[-1]
                row = (d["id"], d["adapter"], d["decision"], d["reason"])
        elif sql == registry.CURRENT_PROMOTION:
            if self.promotions:
                p = self.promotions[-1]
                row = (p["id"], p["kind"], p["adapter"], p["previous"])
        elif sql == registry.DECISION_WAS_PROMOTED:
            hit = any(p["gate_decision"] == params[0] for p in self.promotions)
            row = (1,) if hit else None
        elif sql == registry.RECORD_PROMOTION:
            kind, adapter, previous, gate_decision = params
            self.promotions.append(
                {
                    "id": len(self.promotions) + 1,
                    "kind": kind,
                    "adapter": adapter,
                    "previous": previous,
                    "gate_decision": gate_decision,
                }
            )
            row = (len(self.promotions),)
        else:
            raise AssertionError(f"unexpected statement: {sql}")
        return type("Result", (), {"fetchone": lambda self: row})()

    @property
    def serving(self) -> str | None:
        return self.promotions[-1]["adapter"] if self.promotions else None


class FakeServer:
    def __init__(self, loaded: set[str] | None = None, broken: set[str] | None = None):
        self.loaded = set(loaded or ())
        self.broken = set(broken or ())
        self.calls: list[str] = []

    def load(self, adapter: str) -> None:
        self.calls.append(f"load {adapter}")
        if adapter in self.broken:
            raise lora.ServeError(f"{adapter}: refused")
        self.loaded.add(adapter)

    def keep_only(self, keep: set[str]) -> list[str]:
        extra = sorted(self.loaded - keep)
        self.loaded -= set(extra)
        return extra


def test_a_passed_adapter_is_loaded_then_recorded():
    reg, server = FakeRegistry(), FakeServer()
    decision = reg.decide("ad-1", "promote")
    result = promote.promote(reg, server)
    assert result["promoted"] is True
    assert (result["serving"], result["previous"]) == ("ad-1", "base model")
    assert server.calls == ["load ad-1"]
    assert reg.promotions == [
        {"id": 1, "kind": "promote", "adapter": "ad-1", "previous": None, "gate_decision": decision}
    ]


def test_a_rejected_adapter_is_not_promoted():
    reg, server = FakeRegistry(), FakeServer()
    reg.decide("ad-1", "reject", "regression set dropped")
    result = promote.promote(reg, server)
    assert result["promoted"] is False
    assert "the gate rejected ad-1: regression set dropped" in result["reason"]
    assert server.calls == [] and reg.promotions == []


def test_without_a_gate_decision_nothing_is_promoted():
    result = promote.promote(FakeRegistry(), FakeServer())
    assert (result["promoted"], result["serving"]) == (False, "base model")


def test_a_decision_is_acted_on_once():
    reg, server = FakeRegistry(), FakeServer()
    reg.decide("ad-1", "promote")
    promote.promote(reg, server)
    again = promote.promote(reg, server)
    assert again["promoted"] is False and "already acted on" in again["reason"]
    assert len(reg.promotions) == 1


def test_a_rehearsal_decision_is_never_promoted():
    reg, server = FakeRegistry(), FakeServer()
    reg.decide("ad-1", "promote", "[rehearsal: scored x in the adapter's place] improved")
    result = promote.promote(reg, server)
    assert result["promoted"] is False and "rehearsal" in result["reason"]
    assert server.calls == []


def test_an_adapter_the_server_refuses_is_not_recorded():
    reg, server = FakeRegistry(), FakeServer(broken={"ad-1"})
    reg.decide("ad-1", "promote")
    with pytest.raises(lora.ServeError):
        promote.promote(reg, server)
    assert reg.promotions == []


def test_a_second_promotion_remembers_the_first_as_previous():
    reg, server = FakeRegistry(), FakeServer()
    reg.decide("ad-1", "promote")
    promote.promote(reg, server)
    reg.decide("ad-2", "promote")
    result = promote.promote(reg, server)
    assert (result["serving"], result["previous"]) == ("ad-2", "ad-1")
    assert server.loaded == {"ad-1", "ad-2"}


def test_only_the_served_adapter_and_the_rollback_target_stay_loaded():
    reg, server = FakeRegistry(), FakeServer()
    for adapter in ("ad-1", "ad-2", "ad-3"):
        reg.decide(adapter, "promote")
        result = promote.promote(reg, server)
    assert result["unloaded"] == ["ad-1"]
    assert server.loaded == {"ad-2", "ad-3"}


def test_rollback_returns_to_the_previous_adapter():
    reg, server = FakeRegistry(), FakeServer()
    for adapter in ("ad-1", "ad-2"):
        reg.decide(adapter, "promote")
        promote.promote(reg, server)
    result = promote.rollback(reg, server)
    assert (result["serving"], result["previous"]) == ("ad-1", "ad-2")
    assert reg.promotions[-1] == {
        "id": 3,
        "kind": "rollback",
        "adapter": "ad-1",
        "previous": "ad-2",
        "gate_decision": None,
    }


def test_rollback_from_the_first_adapter_returns_to_the_base_model():
    reg, server = FakeRegistry(), FakeServer()
    reg.decide("ad-1", "promote")
    promote.promote(reg, server)
    server.calls.clear()
    result = promote.rollback(reg, server)
    assert (result["serving"], reg.serving) == ("base model", None)
    assert server.calls == []


def test_rolling_back_twice_returns_to_where_it_started():
    reg, server = FakeRegistry(), FakeServer()
    reg.decide("ad-1", "promote")
    promote.promote(reg, server)
    promote.rollback(reg, server)
    promote.rollback(reg, server)
    assert reg.serving == "ad-1"


def test_rollback_with_nothing_promoted_does_nothing():
    reg = FakeRegistry()
    result = promote.rollback(reg, FakeServer())
    assert result["rolled_back"] is False and reg.promotions == []


def test_rollback_does_not_reopen_the_decision_for_promotion():
    reg, server = FakeRegistry(), FakeServer()
    reg.decide("ad-1", "promote")
    promote.promote(reg, server)
    promote.rollback(reg, server)
    assert promote.promote(reg, server)["promoted"] is False
    assert reg.serving is None


def test_sync_loads_the_served_adapter_after_a_restart():
    reg, server = FakeRegistry(), FakeServer()
    reg.decide("ad-1", "promote")
    promote.promote(reg, server)
    server.loaded.clear()
    server.calls.clear()
    assert promote.sync(reg, server) == {"serving": "ad-1"}
    assert server.calls == ["load ad-1"]


def test_sync_on_the_base_model_calls_nothing():
    server = FakeServer()
    assert promote.sync(FakeRegistry(), server) == {"serving": "base model"}
    assert server.calls == []


def test_load_can_be_switched_off():
    settings = promote.Settings.from_env({"SERVE_LOAD": "off"})
    server = settings.server()
    assert isinstance(server, promote.NoServer)
    server.load("ad-1")
    assert server.keep_only(set()) == []


def test_loading_needs_a_server_url():
    with pytest.raises(ValueError, match="JUDGE_URL"):
        promote.Settings.from_env({})
    assert (
        promote.Settings.from_env({"JUDGE_URL": "http://vllm:8000/v1/"}).base_url
        == "http://vllm:8000/v1"
    )
