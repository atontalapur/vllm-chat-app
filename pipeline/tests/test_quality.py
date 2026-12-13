"""Quality filter config and funnel. The SQL runs in scripts/check-curation.sh."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.curate.quality import ConfigError, QualityConfig, funnel  # noqa: E402


def test_default_and_override() -> None:
    assert QualityConfig.from_env({}).max_prompt_chars == 4000
    assert QualityConfig.from_env({"CURATE_MAX_PROMPT_CHARS": ""}).max_prompt_chars == 4000
    assert QualityConfig.from_env({"CURATE_MAX_PROMPT_CHARS": "250"}).max_prompt_chars == 250


@pytest.mark.parametrize("raw", ["lots", "0", "-5", "1.5"])
def test_a_limit_that_cannot_be_a_limit_is_refused(raw: str) -> None:
    with pytest.raises(ConfigError):
        QualityConfig.from_env({"CURATE_MAX_PROMPT_CHARS": raw})


def test_funnel_counts_per_reason() -> None:
    """The acceptance criterion: counts logged per reason."""
    rejected = [("a", "truncated"), ("b", "truncated"), ("c", "empty_response")]

    assert funnel(10, rejected) == {
        "selected": 10,
        "rejected": 3,
        "kept": 7,
        "by_reason": {"empty_response": 1, "truncated": 2},
    }
