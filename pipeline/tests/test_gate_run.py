"""The gate job's orchestration: which adapter, against what, and what gets
recorded. Scoring, loading and the database are faked. The rule itself is
tested in test_gate.py."""

import json
from pathlib import Path

import pytest

from pipeline import registry
from pipeline.gate import decide as rule
from pipeline.gate import run as gate_run
from pipeline.gate import stats

BASE = "base-model"
CONFIG = rule.GateConfig()

GOOD = [1.0] * 9 + [0.0]
BAD = [0.0] * 9 + [1.0]
STEADY = [1.0] * 27 + [0.0] * 3
BROKEN = [1.0] * 15 + [0.0] * 15


class FakeConn:
    def __init__(self, candidate: str | None = "ad-new", served: str | None = None):
        self.candidate, self.served = candidate, served
        self.decisions: list[tuple] = []

    def execute(self, sql, params=()):
        if sql == registry.NEXT_CANDIDATE:
            row = (self.candidate,) if self.candidate else None
        elif sql == registry.SERVED_ADAPTER:
            row = (self.served,) if self.served else None
        elif sql == registry.RECORD_DECISION:
            self.decisions.append(params)
            row = (41,)
        else:
            raise AssertionError(f"unexpected statement: {sql}")
        return type("Result", (), {"fetchone": lambda self: row})()


def settings(**changes) -> gate_run.Settings:
    values = {
        "base_url": "http://vllm:8000/v1",
        "base_model": BASE,
        "regression_set": Path("general.jsonl"),
        "target_set": Path("target.jsonl"),
    }
    return gate_run.Settings(**{**values, **changes})


def scorer(table: dict[tuple[str, str], list[float | None]]):
    """A score function that answers from `table[(model, set name)]` and
    writes the file a real run would."""
    calls: list[tuple[str, str]] = []

    def score(model, eval_set, out, _settings):
        name = Path(eval_set).stem.split("-")[0]
        calls.append((model, name))
        values = table[(model, name)]
        failed = sum(1 for v in values if v is None)
        result = {
            "model": model,
            "eval_set": {"path": str(eval_set), "sha256": f"sha-{name}"},
            "summary": {"complete": failed == 0, "failed": failed, "items": len(values)},
            "items": [{"id": f"i{n}", "score": v} for n, v in enumerate(values)],
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result))
        return result

    score.calls = calls
    return score


def loader():
    loaded: list[str] = []

    def load(_url, adapter):
        loaded.append(adapter)
        return True

    load.loaded = loaded
    return load


@pytest.fixture
def data(tmp_path):
    (tmp_path / "holdout").mkdir()
    (tmp_path / "holdout" / "failures-v1.jsonl").write_text("{}\n")
    return tmp_path


def table(candidate: str, baseline: str, heldout, regression, target=None):
    target = target or (STEADY, STEADY)
    return {
        (candidate, "failures"): heldout[0],
        (baseline, "failures"): heldout[1],
        (candidate, "general"): regression[0],
        (baseline, "general"): regression[1],
        (candidate, "target"): target[0],
        (baseline, "target"): target[1],
    }


def test_no_adapter_waiting_means_nothing_to_do(data):
    conn = FakeConn(candidate=None)
    assert gate_run.gate(conn, data, settings(), CONFIG, scorer({}), loader()) is None
    assert conn.decisions == []


def test_a_better_adapter_is_recorded_as_promote_against_the_base_model(data):
    conn, load = FakeConn(), loader()
    score = scorer(table("ad-new", BASE, (GOOD, BAD), (STEADY, STEADY)))
    record = gate_run.gate(conn, data, settings(), CONFIG, score, load)

    assert record["decision"] == rule.PROMOTE
    assert (record["adapter"], record["baseline"], record["baseline_model"]) == (
        "ad-new",
        None,
        BASE,
    )
    assert load.loaded == ["ad-new"]
    ((adapter, baseline, decision, reason, heldout, regression, target),) = conn.decisions
    assert (adapter, baseline, decision) == ("ad-new", None, "promote")
    assert json.loads(heldout)["difference"] == 0.8
    assert json.loads(regression)["difference"] == 0.0
    assert json.loads(target)["items"] == 30
    assert record["gate_decision"] == 41


def test_winning_on_failures_and_breaking_regression_is_recorded_as_reject(data):
    conn = FakeConn()
    score = scorer(table("ad-new", BASE, (GOOD, BAD), (BROKEN, STEADY)))
    record = gate_run.gate(conn, data, settings(), CONFIG, score, loader())
    assert record["decision"] == rule.REJECT
    assert record["checks"]["heldout_improved"] is True
    assert record["checks"]["regression_within_tolerance"] is False
    assert conn.decisions[0][2] == "reject"


def test_the_baseline_is_the_promoted_adapter_when_there_is_one(data):
    conn, load = FakeConn(served="ad-old"), loader()
    scores = table("ad-new", "ad-old", (GOOD, BAD), (STEADY, STEADY)) | {(BASE, "target"): STEADY}
    record = gate_run.gate(conn, data, settings(), CONFIG, scorer(scores), load)
    assert (record["baseline"], record["baseline_model"]) == ("ad-old", "ad-old")
    assert load.loaded == ["ad-new", "ad-old"]
    assert conn.decisions[0][1] == "ad-old"


def test_with_an_adapter_served_the_target_set_is_also_checked_against_the_base(data):
    """Each run may drop a little against the last. Without this the drops add up unseen."""
    low = [1.0] * 24 + [0.0] * 6  # down 0.1 on STEADY
    scores = table("ad-new", "ad-old", (GOOD, BAD), (STEADY, STEADY), (low, low))
    score = scorer(scores | {(BASE, "target"): STEADY})
    record = gate_run.gate(FakeConn(served="ad-old"), data, settings(), CONFIG, score, loader())

    assert record["decision"] == rule.REJECT
    assert record["checks"]["target_within_tolerance"] is True
    assert record["checks"]["base_target_within_tolerance"] is False
    assert record["base_target"]["difference"] == -0.1
    assert (BASE, "target") in score.calls
    assert (BASE, "failures") not in score.calls
    assert (data / "gate" / "ad-new" / "target-base.json").is_file()


def test_the_base_model_is_not_scored_twice_when_it_is_the_baseline(data):
    score = scorer(table("ad-new", BASE, (GOOD, BAD), (STEADY, STEADY)))
    record = gate_run.gate(FakeConn(), data, settings(), CONFIG, score, loader())
    assert score.calls.count((BASE, "target")) == 1
    assert "base_target" not in record


def test_both_sides_are_scored_on_every_set(data):
    score = scorer(table("ad-new", BASE, (GOOD, BAD), (STEADY, STEADY)))
    gate_run.gate(FakeConn(), data, settings(), CONFIG, score, loader())
    assert sorted(score.calls) == sorted(
        (model, name) for model in ("ad-new", BASE) for name in ("failures", "general", "target")
    )


def test_the_score_files_and_the_decision_are_kept_on_disk(data):
    score = scorer(table("ad-new", BASE, (GOOD, BAD), (STEADY, STEADY)))
    record = gate_run.gate(FakeConn(), data, settings(), CONFIG, score, loader())
    out = data / "gate" / "ad-new"
    assert sorted(p.name for p in out.iterdir()) == [
        "decision.json",
        "heldout-baseline.json",
        "heldout-candidate.json",
        "regression-baseline.json",
        "regression-candidate.json",
        "target-baseline.json",
        "target-candidate.json",
    ]
    assert json.loads((out / "decision.json").read_text()) == record


def test_a_set_that_would_not_score_records_no_decision(data):
    conn = FakeConn()
    score = scorer(table("ad-new", BASE, ([1.0, None, 1.0, 1.0, 1.0], [0.0] * 5), (STEADY, STEADY)))
    with pytest.raises(stats.CompareError):
        gate_run.gate(conn, data, settings(), CONFIG, score, loader())
    assert conn.decisions == []


def test_no_held_out_set_is_an_error(tmp_path):
    with pytest.raises(gate_run.GateError, match="make curate"):
        gate_run.gate(FakeConn(), tmp_path, settings(), CONFIG, scorer({}), loader())


def test_the_target_set_can_be_switched_off(data):
    score = scorer(table("ad-new", BASE, (GOOD, BAD), (STEADY, STEADY)))
    conn = FakeConn()
    record = gate_run.gate(conn, data, settings(target_set=None), CONFIG, score, loader())
    assert "target" not in record
    assert conn.decisions[0][6] is None


def test_a_rehearsal_scores_the_stand_in_loads_nothing_and_says_so(data):
    load = loader()
    score = scorer(table("other-model", BASE, (GOOD, BAD), (STEADY, STEADY)))
    record = gate_run.gate(FakeConn(), data, settings(stand_in="other-model"), CONFIG, score, load)
    assert load.loaded == []
    assert record["candidate_model"] == "other-model"
    assert record["reason"].startswith("[rehearsal: scored other-model in the adapter's place]")


def test_a_named_adapter_is_gated_instead_of_the_newest(data):
    score = scorer(table("ad-named", BASE, (GOOD, BAD), (STEADY, STEADY)))
    record = gate_run.gate(
        FakeConn(candidate="ad-new"), data, settings(adapter="ad-named"), CONFIG, score, loader()
    )
    assert record["adapter"] == "ad-named"


def test_settings_need_the_server_and_the_base_model():
    with pytest.raises(rule.ConfigError):
        gate_run.Settings.from_env({})
    s = gate_run.Settings.from_env({"JUDGE_URL": "http://vllm:8000/v1/", "JUDGE_MODEL": BASE})
    assert (s.base_url, s.base_model) == ("http://vllm:8000/v1", BASE)
    assert s.regression_set == Path("pipeline/eval/general-v2.jsonl")
    assert s.target_set == Path("pipeline/eval/worldcup-v2.jsonl")


def test_an_empty_target_set_switches_it_off():
    env = {"JUDGE_URL": "u", "JUDGE_MODEL": BASE, "GATE_TARGET_SET": ""}
    assert gate_run.Settings.from_env(env).target_set is None
