"""The gate's arithmetic and its rule. No model is involved: comparisons are
built from score tables."""

import pytest

from pipeline.gate import decide as rule
from pipeline.gate import stats

CONFIG = rule.GateConfig()


def table(values: list[float]) -> dict[str, float]:
    return {f"i{n:02d}": v for n, v in enumerate(values)}


def comparison(candidate: list[float], baseline: list[float]) -> dict:
    return stats.compare(table(candidate), table(baseline))


# A clear win, a tie, and a clear loss, each over 20 items.
BETTER = comparison([1.0] * 16 + [0.0] * 4, [0.0] * 14 + [1.0] * 2 + [0.0] * 4)
SAME = comparison([1.0] * 27 + [0.0] * 3, [1.0] * 27 + [0.0] * 3)
WORSE = comparison([1.0] * 20 + [0.0] * 10, [1.0] * 27 + [0.0] * 3)


def run(model: str, results: dict[str, float | None]) -> dict:
    failed = sum(1 for v in results.values() if v is None)
    return {
        "model": model,
        "eval_set": {"path": "set.jsonl"},
        "summary": {"complete": failed == 0, "failed": failed, "items": len(results)},
        "items": [{"id": k, "score": v} for k, v in results.items()],
    }


def test_scores_are_read_by_item_id():
    assert stats.scores(run("m", {"a": 1.0, "b": 0.5})) == {"a": 1.0, "b": 0.5}


def test_a_run_with_failed_items_is_refused():
    with pytest.raises(stats.CompareError, match="1 of 2 items failed"):
        stats.scores(run("m", {"a": 1.0, "b": None}))


def test_runs_over_different_items_are_refused():
    with pytest.raises(stats.CompareError, match="different items"):
        stats.paired_differences({"a": 1.0}, {"b": 1.0})


def test_differences_are_candidate_minus_baseline_per_item():
    assert stats.paired_differences({"b": 0.5, "a": 1.0}, {"a": 0.0, "b": 0.5}) == [1.0, 0.0]


def test_identical_runs_give_an_interval_of_zero():
    assert (SAME["difference"], SAME["ci_low"], SAME["ci_high"]) == (0.0, 0.0, 0.0)


def test_a_clear_improvement_has_an_interval_above_zero():
    assert BETTER["difference"] == 0.7
    assert 0 < BETTER["ci_low"] < 0.7 < BETTER["ci_high"]
    assert (BETTER["improved_items"], BETTER["worsened_items"]) == (14, 0)


def test_a_mixed_result_has_an_interval_across_zero():
    mixed = comparison([1, 1, 1, 0, 0, 1, 0, 1], [0, 1, 0, 1, 1, 1, 0, 0])
    assert mixed["difference"] == 0.125
    assert mixed["ci_low"] < 0 < mixed["ci_high"]


def test_the_same_runs_always_give_the_same_interval():
    a = [1, 0, 1, 1, 0, 1, 0.5, 1]
    b = [0, 0, 1, 0, 0, 1, 0.5, 0]
    assert comparison(a, b) == comparison(a, b)
    other_seed = stats.compare(table(a), table(b), seed=1)
    assert other_seed["difference"] == comparison(a, b)["difference"]


def test_the_interval_narrows_with_more_items():
    few = comparison([1, 0, 1, 1] * 3, [0, 0, 1, 0] * 3)
    many = comparison([1, 0, 1, 1] * 30, [0, 0, 1, 0] * 30)
    assert many["ci_high"] - many["ci_low"] < few["ci_high"] - few["ci_low"]


def test_better_on_failures_and_unchanged_elsewhere_is_promoted():
    decision = rule.decide(BETTER, SAME, SAME, CONFIG)
    assert decision.decision == rule.PROMOTE
    assert all(decision.checks.values())
    assert "held-out failures improved" in decision.reason


def test_winning_on_failures_but_losing_on_regression_is_rejected():
    decision = rule.decide(BETTER, WORSE, SAME, CONFIG)
    assert decision.decision == rule.REJECT
    assert decision.checks == {
        "heldout_enough_items": True,
        "heldout_improved": True,
        "regression_within_tolerance": False,
        "target_within_tolerance": True,
    }
    assert "regression set dropped by more than 0.05" in decision.reason


def test_no_improvement_on_failures_is_rejected_even_when_nothing_broke():
    decision = rule.decide(SAME, SAME, SAME, CONFIG)
    assert decision.decision == rule.REJECT
    assert "interval does not exclude zero" in decision.reason


def test_a_higher_mean_with_an_interval_across_zero_is_rejected():
    noisy = comparison([1, 1, 1, 0, 0, 1, 0, 1], [0, 1, 0, 1, 1, 1, 0, 0])
    assert noisy["difference"] > 0
    assert rule.decide(noisy, SAME, None, CONFIG).decision == rule.REJECT


def test_a_drop_on_the_target_set_is_rejected():
    decision = rule.decide(BETTER, SAME, WORSE, CONFIG)
    assert decision.decision == rule.REJECT
    assert decision.checks["target_within_tolerance"] is False


def test_the_target_set_has_its_own_tolerance():
    # Down 0.04: inside the regression limit, outside the target one.
    down = comparison([1.0] * 21 + [0.0] * 4, [1.0] * 22 + [0.0] * 3)
    assert down["difference"] == pytest.approx(-0.04)
    assert rule.decide(BETTER, down, SAME, CONFIG).decision == rule.PROMOTE
    decision = rule.decide(BETTER, SAME, down, CONFIG)
    assert decision.decision == rule.REJECT
    assert "target set dropped by more than 0.03" in decision.reason


def test_drops_that_add_up_against_the_base_model_are_rejected():
    # Level with the served adapter, which had itself lost ground: down 0.08 on the base.
    drifted = comparison([1.0] * 20 + [0.0] * 5, [1.0] * 22 + [0.0] * 3)
    decision = rule.decide(BETTER, SAME, SAME, CONFIG, drifted)
    assert decision.decision == rule.REJECT
    assert decision.checks["base_target_within_tolerance"] is False
    assert "target set against the base model dropped by more than 0.05" in decision.reason


def test_a_small_drop_against_the_base_model_passes():
    down = comparison([1.0] * 21 + [0.0] * 4, [1.0] * 22 + [0.0] * 3)
    decision = rule.decide(BETTER, SAME, SAME, CONFIG, down)
    assert decision.decision == rule.PROMOTE
    assert decision.checks["base_target_within_tolerance"] is True


def test_the_target_set_is_optional():
    decision = rule.decide(BETTER, SAME, None, CONFIG)
    assert decision.decision == rule.PROMOTE
    assert "target_within_tolerance" not in decision.checks


def test_a_drop_inside_the_tolerance_passes():
    one_item = comparison([1.0] * 26 + [0.0] * 4, [1.0] * 27 + [0.0] * 3)
    assert one_item["difference"] == pytest.approx(-0.0333, abs=1e-4)
    assert rule.decide(BETTER, one_item, None, CONFIG).decision == rule.PROMOTE


def test_too_few_held_out_items_is_a_rejection():
    tiny = comparison([1, 1, 1], [0, 0, 0])
    decision = rule.decide(tiny, SAME, None, CONFIG)
    assert decision.decision == rule.REJECT
    assert "held-out set has 3 items, need 5" in decision.reason


def test_a_rejection_names_every_failed_check():
    decision = rule.decide(SAME, WORSE, WORSE, CONFIG)
    assert decision.reason.count(";") == 2


def test_settings_default_and_are_read_from_the_environment():
    assert rule.GateConfig.from_env({}) == CONFIG
    config = rule.GateConfig.from_env(
        {
            "GATE_REGRESSION_TOLERANCE": "0.1",
            "GATE_CONFIDENCE": "0.9",
            "GATE_MIN_HELDOUT_ITEMS": "8",
        }
    )
    assert (config.regression_tolerance, config.confidence, config.min_heldout_items) == (
        0.1,
        0.9,
        8,
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("GATE_CONFIDENCE", "1"),
        ("GATE_CONFIDENCE", "high"),
        ("GATE_REGRESSION_TOLERANCE", "-0.1"),
        ("GATE_TARGET_TOLERANCE", "1"),
        ("GATE_BASE_TARGET_TOLERANCE", "-0.1"),
        ("GATE_MIN_HELDOUT_ITEMS", "0"),
        ("GATE_BOOTSTRAP_RESAMPLES", "10"),
    ],
)
def test_a_bad_setting_is_refused(name, value):
    with pytest.raises(rule.ConfigError):
        rule.GateConfig.from_env({name: value})
