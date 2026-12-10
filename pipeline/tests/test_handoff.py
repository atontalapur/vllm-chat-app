"""The GPU handoff's ordering, with docker compose replaced by a recorder.

What cannot be checked here is the real thing: that vLLM frees the card and
comes back healthy. That is measured on the box (docs/gpu-handoff.md).
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "train-handoff.sh"

# Stands in for `docker compose`. Logs each call, and answers the questions
# the script asks from FAKE_* variables.
FAKE = """#!/bin/sh
echo "$*" >> "$FAKE_LOG"
case "$*" in
  *"config --services"*) printf '%s\\n' $FAKE_SERVICES ;;
  *"ps --status running"*) printf '%s\\n' $FAKE_RUNNING ;;
  *"pipeline.train.trigger"*) exit "${FAKE_TRIGGER_EXIT:-0}" ;;
  *"run --rm"*"trainer") exit "${FAKE_TRAIN_EXIT:-0}" ;;
  *"up -d --wait vllm"*) exit "${FAKE_UP_EXIT:-0}" ;;
esac
"""


@pytest.fixture
def handoff(tmp_path):
    fake = tmp_path / "compose"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    log = tmp_path / "calls.log"

    def run(**fake_env):
        log.write_text("")
        env = {
            "PATH": "/usr/bin:/bin",
            "COMPOSE": str(fake),
            "FAKE_LOG": str(log),
            "DATA_PATH": str(tmp_path / "data"),
            "FAKE_SERVICES": "vllm api",
            "FAKE_RUNNING": "vllm api",
            **fake_env,
        }
        # The repo's own script, with a fixed argument list.
        result = subprocess.run(  # noqa: S603
            ["/bin/sh", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60
        )
        calls = log.read_text().splitlines()
        return result, calls

    return run


def position(calls: list[str], needle: str) -> int:
    for i, call in enumerate(calls):
        if needle in call:
            return i
    raise AssertionError(f"no call containing {needle!r} in {calls}")


def trained(calls: list[str]) -> bool:
    return any("run --rm" in c and c.endswith("trainer") for c in calls)


def never(calls: list[str], needle: str) -> bool:
    return not any(needle in call for call in calls)


def report(result) -> dict:
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_serving_is_stopped_for_training_and_started_after(handoff):
    result, calls = handoff()
    assert result.returncode == 0
    trigger = position(calls, "pipeline.train.trigger")
    stop = position(calls, "stop vllm")
    train = max(i for i, c in enumerate(calls) if c.endswith("trainer"))
    start = position(calls, "up -d --wait vllm api")
    assert trigger < stop < train < start
    assert report(result)["serving_stopped"] == "yes"
    assert report(result)["train_exit"] == 0


def test_nothing_to_train_on_never_touches_serving(handoff):
    result, calls = handoff(FAKE_TRIGGER_EXIT="3")
    assert result.returncode == 0
    assert never(calls, "stop vllm") and never(calls, "up -d")
    assert not trained(calls)


def test_a_trigger_error_stops_the_script_before_serving_is_touched(handoff):
    result, calls = handoff(FAKE_TRIGGER_EXIT="1")
    assert result.returncode == 1
    assert never(calls, "stop vllm")


def test_serving_comes_back_when_training_fails(handoff):
    result, calls = handoff(FAKE_TRAIN_EXIT="1")
    assert result.returncode == 1
    assert position(calls, "stop vllm") < position(calls, "up -d --wait vllm")
    assert report(result)["train_exit"] == 1


def test_serving_that_was_down_is_left_down(handoff):
    result, calls = handoff(FAKE_RUNNING="api")
    assert result.returncode == 0
    assert never(calls, "stop vllm") and never(calls, "up -d")
    assert report(result)["serving_stopped"] == "no"
    assert report(result)["serving_downtime_s"] == 0


def test_a_stack_without_vllm_just_trains(handoff):
    result, calls = handoff(FAKE_SERVICES="api", FAKE_RUNNING="api")
    assert result.returncode == 0
    assert never(calls, "stop vllm") and never(calls, "up -d")
    assert trained(calls)


def test_a_restart_that_fails_is_not_reported_as_success(handoff):
    result, _ = handoff(FAKE_UP_EXIT="1")
    assert result.returncode != 0


def test_the_jobs_run_as_the_calling_user(handoff):
    _, calls = handoff()
    assert f"--user {os.getuid()}:{os.getgid()}" in calls[position(calls, "pipeline.train.trigger")]
