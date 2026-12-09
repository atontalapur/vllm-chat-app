"""Selection config and funnel arithmetic.

The SQL is not tested here: a mocked cursor would only agree with itself. It
runs against a real Postgres in `scripts/check-curation.sh`, which CI calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.curate.select import ConfigError, SelectionConfig, funnel  # noqa: E402


def test_defaults_apply_when_nothing_is_set() -> None:
    config = SelectionConfig.from_env({})

    assert config == SelectionConfig()
    assert config.params() == {
        "max_mean_logprob": -0.7,
        "max_judge_score": 1.0,
        "regenerate_window_s": 300.0,
        "signal_kinds": ["thumbs_down"],
    }


def test_thresholds_come_from_the_environment() -> None:
    """The acceptance criterion: tuning is an edit to .env, not to code."""
    config = SelectionConfig.from_env(
        {
            "CURATE_MAX_MEAN_LOGPROB": "-1.25",
            "CURATE_MAX_JUDGE_SCORE": "0.5",
            "CURATE_REGENERATE_WINDOW_S": "60",
            "CURATE_SIGNALS": "truncated, thumbs_down",
        }
    )

    assert config.max_mean_logprob == -1.25
    assert config.max_judge_score == 0.5
    assert config.regenerate_window_s == 60.0
    assert config.signal_kinds == ("thumbs_down", "truncated")


def test_an_empty_value_switches_the_reason_off() -> None:
    """Empty is not the same as unset: unset means the default."""
    config = SelectionConfig.from_env(
        {
            "CURATE_MAX_MEAN_LOGPROB": "",
            "CURATE_MAX_JUDGE_SCORE": " ",
            "CURATE_REGENERATE_WINDOW_S": "",
            "CURATE_SIGNALS": "",
        }
    )

    assert config.max_mean_logprob is None
    assert config.max_judge_score is None
    assert config.regenerate_window_s == 0.0
    assert config.signal_kinds == ()


def test_a_threshold_that_is_not_a_number_is_refused() -> None:
    with pytest.raises(ConfigError, match="CURATE_MAX_MEAN_LOGPROB"):
        SelectionConfig.from_env({"CURATE_MAX_MEAN_LOGPROB": "low"})


def test_upstream_errors_cannot_be_selected() -> None:
    """They have no trace, so there is nothing to correct."""
    with pytest.raises(ConfigError, match="upstream_error"):
        SelectionConfig.from_env({"CURATE_SIGNALS": "thumbs_down,upstream_error"})


def test_funnel_counts_a_trace_under_each_of_its_reasons() -> None:
    selected = [("a", ["low_logprob", "thumbs_down"]), ("b", ["thumbs_down"])]

    assert funnel(5, selected) == {
        "examined": 5,
        "selected": 2,
        "left_unprocessed": 3,
        "by_reason": {"low_logprob": 1, "thumbs_down": 2},
    }
