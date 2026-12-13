"""The training trigger: enough new examples since the last adapter, or not."""

import json
from pathlib import Path

import pytest

from pipeline.train import config as cfg
from pipeline.train import trigger


def dataset(data: Path, name: str, examples: int) -> None:
    d = data / "datasets" / name
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"name": name, "examples": examples}))


def adapter(data: Path, name: str, trained_on: int) -> None:
    d = data / "adapters" / name
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(
        json.dumps({"name": name, "dataset": {"examples": trained_on}})
    )


def test_no_dataset_means_no_training_even_when_forced(tmp_path):
    decision = trigger.decide(tmp_path, 20, force=True)
    assert (decision.train, decision.reason) == (False, "no dataset yet")


def test_below_the_threshold_does_not_train(tmp_path):
    dataset(tmp_path, "ds-1", 19)
    decision = trigger.decide(tmp_path, 20)
    assert decision.train is False
    assert decision.reason == "below threshold: 19 new examples, need 20"


def test_reaching_the_threshold_trains(tmp_path):
    dataset(tmp_path, "ds-1", 20)
    decision = trigger.decide(tmp_path, 20)
    assert (decision.train, decision.dataset, decision.new_examples) == (True, "ds-1", 20)


def test_only_examples_since_the_newest_adapter_count(tmp_path):
    dataset(tmp_path, "ds-1", 29)
    dataset(tmp_path, "ds-2", 40)
    adapter(tmp_path, "ad-1", trained_on=29)
    decision = trigger.decide(tmp_path, 20)
    assert (decision.train, decision.new_examples, decision.trained_examples) == (False, 11, 29)


def test_a_dataset_that_was_already_trained_on_is_not_trained_again(tmp_path):
    dataset(tmp_path, "ds-1", 29)
    adapter(tmp_path, "ad-1", trained_on=29)
    assert trigger.decide(tmp_path, 1).train is False


def test_force_trains_below_the_threshold(tmp_path):
    dataset(tmp_path, "ds-1", 3)
    decision = trigger.decide(tmp_path, 20, force=True)
    assert (decision.train, decision.reason, decision.forced) == (True, "forced", True)


def test_the_newest_adapter_is_the_one_compared_against(tmp_path):
    dataset(tmp_path, "ds-1", 60)
    adapter(tmp_path, "ad-20260101T000000Z-aaaaaaaa", trained_on=10)
    adapter(tmp_path, "ad-20260201T000000Z-bbbbbbbb", trained_on=50)
    (tmp_path / "adapters" / ".staging-x").mkdir()
    assert trigger.decide(tmp_path, 20).new_examples == 10


def test_the_threshold_defaults_and_is_read_from_the_environment(tmp_path):
    dataset(tmp_path, "ds-1", 5)
    assert trigger.from_env({}, tmp_path).min_examples == trigger.DEFAULT_MIN_EXAMPLES
    assert trigger.from_env({"TRAIN_MIN_EXAMPLES": "5"}, tmp_path).train is True
    assert trigger.from_env({"TRAIN_FORCE": "1"}, tmp_path).train is True


@pytest.mark.parametrize("value", ["lots", "0", "-3", "2.5"])
def test_a_bad_threshold_is_refused(tmp_path, value):
    with pytest.raises(cfg.ConfigError):
        trigger.from_env({"TRAIN_MIN_EXAMPLES": value}, tmp_path)
