"""The contamination rule, with similarities supplied by hand.

The planted paraphrase is checked against the real embedding model in
scripts/check-curation.sh. Here the measured similarities are written in, and
the test pins the other half of the criterion: that exact and word-overlap
matching would have missed it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.bank import bank  # noqa: E402
from pipeline.curate import split  # noqa: E402
from pipeline.curate.contaminate import (  # noqa: E402
    ConfigError,
    ContaminationConfig,
    find_contaminated,
    numbers_clash,
)

EVAL = [("wc-001", "Who won the 2011 Cricket World Cup final, and by what margin?")]
# Measured 0.845 against wc-001 with the pinned model.
PARAPHRASE = "Which side lifted the 2011 Cricket World Cup, and how big was the win in the final?"


def test_the_planted_paraphrase_is_one_that_cheaper_checks_miss() -> None:
    eval_prompt = EVAL[0][1]

    assert split.prompt_hash(PARAPHRASE) != split.prompt_hash(eval_prompt)
    assert bank.overlap(PARAPHRASE, eval_prompt) < bank.MAX_EVAL_OVERLAP


def test_the_planted_paraphrase_is_caught_at_its_measured_similarity() -> None:
    prompts = [("t1", PARAPHRASE), ("t2", "Where is Lord's?")]

    found = find_contaminated(prompts, EVAL, [[0.845], [0.2]], 0.80)

    assert found == {"t1": ("wc-001", 0.845)}


def test_the_same_template_about_another_year_is_not_contamination() -> None:
    prompts = [("t1", "Who won the 2015 Cricket World Cup final, and by what margin?")]

    assert find_contaminated(prompts, EVAL, [[0.95]], 0.80) == {}


def test_one_side_without_a_number_is_still_compared() -> None:
    """Stricter than dedupe, which wants the numbers equal."""
    prompts = [("t1", "Who won that famous Mumbai World Cup final, and by what margin?")]

    assert not numbers_clash(prompts[0][1], EVAL[0][1])
    assert find_contaminated(prompts, EVAL, [[0.82]], 0.80) == {"t1": ("wc-001", 0.82)}


def test_the_closest_eval_item_is_the_one_named() -> None:
    eval_items = [("wc-001", "a 2011 question"), ("wc-002", "another 2011 question")]

    found = find_contaminated([("t1", "my 2011 question")], eval_items, [[0.81, 0.9]], 0.80)

    assert found == {"t1": ("wc-002", 0.9)}


def test_below_the_threshold_is_kept() -> None:
    assert find_contaminated([("t1", PARAPHRASE)], EVAL, [[0.79]], 0.80) == {}


def test_defaults() -> None:
    config = ContaminationConfig.from_env({})

    assert config.threshold == 0.80
    assert config.eval_sets == (
        Path("pipeline/eval/worldcup-v1.jsonl"),
        Path("pipeline/eval/general-v1.jsonl"),
    )


def test_several_eval_sets() -> None:
    config = ContaminationConfig.from_env({"CURATE_EVAL_SETS": "a.jsonl, b.jsonl"})

    assert config.eval_sets == (Path("a.jsonl"), Path("b.jsonl"))


def test_an_empty_eval_set_list_does_not_switch_the_check_off() -> None:
    with pytest.raises(ConfigError, match="names no eval set"):
        ContaminationConfig.from_env({"CURATE_EVAL_SETS": " , "})


@pytest.mark.parametrize("raw", ["strict", "0", "1.01"])
def test_an_impossible_threshold_is_refused(raw: str) -> None:
    with pytest.raises(ConfigError):
        ContaminationConfig.from_env({"CURATE_CONTAMINATION_SIMILARITY": raw})
