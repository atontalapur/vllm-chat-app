"""scripts/run-then-stop.sh, with curl replaced by a recorder.

What cannot be checked here is that Vast stops the box when asked.
"""

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run-then-stop.sh"

pytestmark = pytest.mark.skipif(shutil.which("timeout") is None, reason="needs GNU timeout")

# Logs the arguments and stdin of each call. Fails the first FAKE_STOP_FAILS stops.
FAKE_CURL = """#!/bin/sh
echo "$*" >> "$FAKE_DIR/calls"
cat >> "$FAKE_DIR/stdin"
case "$*" in
  *running*) echo "${FAKE_START_REPLY:-{\\"success\\": true\\}}" ;;
  *stopped*)
    echo x >> "$FAKE_DIR/stops"
    if [ "$(wc -l < "$FAKE_DIR/stops")" -le "${FAKE_STOP_FAILS:-0}" ]; then
      echo "API requests too frequent"
    else
      echo '{"success": true}'
    fi ;;
esac
"""


@pytest.fixture
def box(tmp_path):
    fake = tmp_path / "bin" / "curl"
    fake.parent.mkdir()
    fake.write_text(FAKE_CURL)
    fake.chmod(0o755)
    (tmp_path / "calls").write_text("")
    env = {
        "PATH": f"{fake.parent}:{os.environ['PATH']}",
        "FAKE_DIR": str(tmp_path),
        "VAST_ENV_FILE": str(tmp_path / "environment"),
        "CONTAINER_ID": "42",
        "CONTAINER_API_KEY": "sekret",
        "GRACE_MIN": "0",
        "RETRY_S": "0",
    }

    def start(*command, **extra):
        # The repo's own script, with a fixed argument list.
        return subprocess.Popen(  # noqa: S603
            ["/bin/sh", str(SCRIPT), *command],
            env={**env, **extra},
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

    def run(*command, **extra):
        process = start(*command, **extra)
        _, err = process.communicate(timeout=60)
        return process.returncode, err, (tmp_path / "calls").read_text().splitlines()

    run.start = start
    run.dir = tmp_path
    return run


def stops(calls):
    return [c for c in calls if '"stopped"' in c]


def test_stops_this_box_after_the_command(box):
    marker = box.dir / "ran"
    code, _, calls = box("touch", str(marker))
    assert code == 0
    assert marker.exists()
    assert len(stops(calls)) == 1
    assert "/instances/42/" in stops(calls)[0]


def test_a_failed_command_still_stops_the_box_and_keeps_its_exit_code(box):
    code, _, calls = box("sh", "-c", "exit 7")
    assert code == 7
    assert len(stops(calls)) == 1


def test_a_refused_key_is_found_before_the_command_runs(box):
    marker = box.dir / "ran"
    code, err, calls = box("touch", str(marker), FAKE_START_REPLY="no")
    assert code == 2
    assert "Nothing was run" in err
    assert not marker.exists()
    assert not stops(calls)


def test_a_box_without_an_id_runs_nothing(box):
    marker = box.dir / "ran"
    code, _, calls = box("touch", str(marker), CONTAINER_ID="")
    assert code == 2
    assert not marker.exists()
    assert calls == []


def test_id_and_key_come_from_etc_environment_when_not_exported(box):
    (box.dir / "environment").write_text('CONTAINER_ID="77"\nCONTAINER_API_KEY=filekey\n')
    code, _, calls = box("true", CONTAINER_ID="", CONTAINER_API_KEY="")
    assert code == 0
    assert "/instances/77/" in stops(calls)[0]
    assert "Bearer filekey" in (box.dir / "stdin").read_text()


def test_the_key_is_not_in_the_arguments_or_the_output(box):
    _, err, calls = box("true")
    assert "sekret" not in err + "".join(calls)
    assert "Bearer sekret" in (box.dir / "stdin").read_text()


def test_a_failed_stop_is_retried(box):
    code, _, calls = box("true", FAKE_STOP_FAILS="2")
    assert code == 0
    assert len(stops(calls)) == 3


def test_giving_up_on_the_stop_is_an_error_that_says_so(box):
    code, err, calls = box("true", FAKE_STOP_FAILS="99")
    assert code == 1
    assert len(stops(calls)) == 10
    assert "still billing" in err


@pytest.mark.parametrize("bad", [{"MAX_HOURS": "0"}, {"MAX_HOURS": "x"}, {"GRACE_MIN": "1.5"}])
def test_bad_limits_run_nothing(box, bad):
    code, _, calls = box("true", **bad)
    assert code == 2
    assert calls == []


def wait_for_command(box):
    deadline = time.monotonic() + 20
    while not (box.dir / "started").exists():
        assert time.monotonic() < deadline, "the command never started"
        time.sleep(0.05)


def test_ctrl_c_cancels_the_stop(box):
    process = box.start("sh", "-c", f"touch {box.dir}/started; sleep 30")
    wait_for_command(box)
    os.killpg(process.pid, signal.SIGINT)
    _, err = process.communicate(timeout=20)
    assert process.returncode == 130
    assert "STILL RUNNING" in err
    assert not stops((box.dir / "calls").read_text().splitlines())


def test_losing_the_terminal_does_not_cancel_the_stop(box):
    process = box.start("sh", "-c", f"touch {box.dir}/started; sleep 1")
    wait_for_command(box)
    os.killpg(process.pid, signal.SIGHUP)
    process.communicate(timeout=20)
    # The command itself may be ended: on Ubuntu `timeout` acts on the hangup.
    assert len(stops((box.dir / "calls").read_text().splitlines())) == 1


def test_a_command_past_the_limit_is_ended_and_the_box_stopped(box):
    # A `timeout` that expires at once, since MAX_HOURS counts in hours.
    fake = box.dir / "bin" / "timeout"
    fake.write_text('#!/bin/sh\necho "$*" > "$FAKE_DIR/timeout"\nexit 124\n')
    fake.chmod(0o755)
    code, err, calls = box("true", MAX_HOURS="3")
    assert code == 124
    assert " 3h true" in (box.dir / "timeout").read_text()
    assert "past the 3 h limit" in err
    assert len(stops(calls)) == 1
