"""Judging saved gate answers again. The judge is a stub that counts calls."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.eval.judge import RUBRIC_VERSION, ItemScore, Judge, JudgeError  # noqa: E402
from pipeline.eval.run import sha256_file  # noqa: E402
from pipeline.gate import rescore  # noqa: E402


@pytest.fixture
def saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Six saved files where v1 scored everything 0, and a judge that gives 1
    to any answer saying `right`."""
    items = [
        {
            "id": f"q-{n}",
            "prompt": f"question {n}",
            "must_include": [],
            "must_not_include": [],
            "judge": {"must_state": ["x"], "must_not_claim": []},
            "gold": "x",
            "notes": "n",
        }
        for n in range(8)
    ]
    eval_set = tmp_path / "set.jsonl"
    eval_set.write_text("".join(json.dumps(i) + "\n" for i in items))
    gate_dir = tmp_path / "gate" / "ad-1"
    gate_dir.mkdir(parents=True)
    for name in ("heldout", "regression", "target"):
        for side in rescore.SIDES:
            answer = "right" if side == "candidate" or name != "heldout" else "wrong"
            payload = {
                "judge_model": "base",
                "rubric_version": "rubric-v1",
                "eval_set": {"sha256": sha256_file(eval_set)},
                "summary": {"set_score": 0.0, "complete": True},
                "items": [
                    {
                        "id": i["id"],
                        "prompt": i["prompt"],
                        "response": answer,
                        "score": 0.0,
                        "error": None,
                    }
                    for i in items
                ],
            }
            (gate_dir / f"{name}-{side}.json").write_text(json.dumps(payload))

    calls: list[str] = []

    def score_item(self: Judge, item: dict[str, Any], response: str) -> ItemScore:
        calls.append(item["id"])
        return ItemScore(item["id"], None, 1.0 if response == "right" else 0.0)

    monkeypatch.setattr(Judge, "score_item", score_item)
    out = tmp_path / "out" / "ad-1"
    argv = [str(gate_dir), "--judge-model", "base", "--out", str(out)]
    for option in ("--heldout", "--regression", "--target"):
        argv += [option, str(eval_set)]
    return {"argv": argv, "gate": gate_dir, "out": out, "calls": calls, "set": eval_set}


def test_the_decision_comes_from_the_new_scores(saved: dict[str, Any]) -> None:
    assert rescore.main(saved["argv"]) == 0

    record = json.loads((saved["out"] / "decision-rescored.json").read_text())
    assert record["decision"] == "promote"
    assert record["heldout"]["difference"] == 1.0
    result = json.loads((saved["out"] / "heldout-candidate.json").read_text())
    assert result["rubric_version"] == RUBRIC_VERSION
    assert result["rescored_from"]["rubric_version"] == "rubric-v1"
    assert result["items"][0]["response"] == "right"


def test_the_saved_files_are_not_changed(saved: dict[str, Any]) -> None:
    before = {p.name: p.read_bytes() for p in saved["gate"].iterdir()}
    rescore.main(saved["argv"])
    assert {p.name: p.read_bytes() for p in saved["gate"].iterdir()} == before


def test_an_answer_is_judged_once_across_files_and_reruns(saved: dict[str, Any]) -> None:
    rescore.main(saved["argv"])
    assert len(saved["calls"]) == 16  # 8 items, two different answers each
    rescore.main(saved["argv"])
    assert len(saved["calls"]) == 16


def test_a_set_with_other_questions_is_refused(
    saved: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    saved["set"].write_text(saved["set"].read_text().replace("question 0", "edited"))
    assert rescore.main(saved["argv"]) == 1
    assert "does not ask the questions these answers are for" in capsys.readouterr().err


def test_a_set_with_the_same_questions_and_new_checks_is_used(saved: dict[str, Any]) -> None:
    saved["set"].write_text(saved["set"].read_text().replace('["x"]', '["x", "y"]'))
    assert rescore.main(saved["argv"]) == 0

    result = json.loads((saved["out"] / "heldout-candidate.json").read_text())
    assert result["eval_set"]["sha256"] == sha256_file(saved["set"])
    assert result["rescored_from"]["eval_set"]["sha256"] != result["eval_set"]["sha256"]


def test_a_judge_failure_gives_no_decision(
    saved: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self: Judge, item: dict[str, Any], response: str) -> ItemScore:
        raise JudgeError("down")

    monkeypatch.setattr(Judge, "score_item", fail)
    assert rescore.main(saved["argv"]) == 1
    assert not (saved["out"] / "decision-rescored.json").exists()


def test_writing_over_the_input_is_refused(saved: dict[str, Any]) -> None:
    argv = [a if a != str(saved["out"]) else str(saved["gate"]) for a in saved["argv"]]
    with pytest.raises(SystemExit):
        rescore.main(argv)
