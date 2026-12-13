"""Near-duplicate grouping, with the similarities supplied by hand.

The embedding model is not installed where these run. The real model is
exercised by scripts/check-curation.sh inside the pipeline image.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.curate import embed  # noqa: E402
from pipeline.curate.dedupe import (  # noqa: E402
    ConfigError,
    DedupeConfig,
    find_duplicates,
    funnel,
    same_question,
)

Q83 = "Who won the 1983 World Cup final?"
Q83_AGAIN = "hey, who won the 1983 World Cup final??"
Q87 = "Who won the 1987 World Cup final?"
OTHER = "Where was the 2011 final played?"


def matrix(n: int, pairs: dict[tuple[int, int], float]) -> list[list[float]]:
    m = [[1.0 if i == j else 0.1 for j in range(n)] for i in range(n)]
    for (i, j), value in pairs.items():
        m[i][j] = m[j][i] = value
    return m


def test_the_embedding_model_is_pinned_and_on_the_cpu() -> None:
    """The acceptance criterion: CPU, never the GPU."""
    assert embed.DEVICE == "cpu"
    assert len(embed.REVISION) == 40


def test_a_reworded_repeat_collapses_onto_the_oldest() -> None:
    candidates = [("old", Q83), ("new", Q83_AGAIN), ("other", OTHER)]

    found = find_duplicates(candidates, [], matrix(3, {(0, 1): 0.96}), [[], [], []], 0.93)

    assert found == {"new": "near_trace:old"}


def test_the_same_template_about_another_year_is_not_a_duplicate() -> None:
    """0.947 measured between the 2021 and 2022 finals. Different facts."""
    candidates = [("a", Q83), ("b", Q87)]

    assert find_duplicates(candidates, [], matrix(2, {(0, 1): 0.95}), [[], []], 0.93) == {}
    assert not same_question(Q83, Q87, 0.99, 0.93)


def test_punctuation_and_case_alone_never_make_a_new_question() -> None:
    """A missing question mark measured 0.906, under the threshold."""
    candidates = [
        ("a", Q83),
        ("b", "who won the 1983 world cup final"),
        ("c", "WHO WON the 1983 World-Cup final!!"),
    ]

    found = find_duplicates(
        candidates, [], matrix(3, {(0, 1): 0.906, (0, 2): 0.5}), [[], [], []], 0.93
    )

    assert found == {"b": "near_trace:a", "c": "near_trace:a"}


def test_below_the_threshold_is_kept() -> None:
    candidates = [("a", Q83), ("b", "Which side lifted the trophy in 1983?")]

    assert find_duplicates(candidates, [], matrix(2, {(0, 1): 0.92}), [[], []], 0.93) == {}


def test_a_chain_collapses_onto_kept_traces_only() -> None:
    """b repeats a and is dropped. c resembles b but not a, so c is kept:
    nothing it resembles is still in the set."""
    candidates = [("a", Q83), ("b", Q83_AGAIN), ("c", "so who won the 1983 World Cup final then")]
    among = matrix(3, {(0, 1): 0.95, (1, 2): 0.95, (0, 2): 0.80})

    assert find_duplicates(candidates, [], among, [[], [], []], 0.93) == {"b": "near_trace:a"}


def test_a_repeat_of_a_held_out_prompt_is_rejected_and_named() -> None:
    candidates = [("a", Q83_AGAIN), ("b", OTHER)]
    existing = [("near_held_out:wb-004-a", Q83), ("near_exported:abc123", Q87)]

    found = find_duplicates(candidates, existing, matrix(2, {}), [[0.96, 0.95], [0.1, 0.1]], 0.93)

    assert found == {"a": "near_held_out:wb-004-a"}


def test_what_is_on_disk_outranks_an_older_trace_in_the_run() -> None:
    candidates = [("a", Q83), ("b", Q83_AGAIN)]
    existing = [("near_exported:abc123", Q83)]

    found = find_duplicates(candidates, existing, matrix(2, {(0, 1): 0.99}), [[1.0], [0.96]], 0.93)

    assert found == {"a": "near_exported:abc123", "b": "near_exported:abc123"}


def test_funnel_counts_per_kind() -> None:
    found = {"a": "near_trace:x", "b": "near_trace:y", "c": "near_held_out:wb-001-a"}

    assert funnel(10, found) == {
        "selected": 10,
        "rejected": 3,
        "kept": 7,
        "by_reason": {"near_held_out": 1, "near_trace": 2},
    }


def test_threshold_default_and_override() -> None:
    assert DedupeConfig.from_env({}).threshold == 0.93
    assert DedupeConfig.from_env({"CURATE_DUPLICATE_SIMILARITY": "0.8"}).threshold == 0.8


@pytest.mark.parametrize("raw", ["high", "0", "1.2", "-0.5"])
def test_an_impossible_threshold_is_refused(raw: str) -> None:
    with pytest.raises(ConfigError):
        DedupeConfig.from_env({"CURATE_DUPLICATE_SIMILARITY": raw})


def test_similarity_of_nothing_is_empty_without_loading_a_model() -> None:
    assert embed.similarity(None, [], ["x"]) == []
    assert embed.similarity(None, ["x", "y"], []) == [[], []]
