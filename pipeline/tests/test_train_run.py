"""A training run's bookkeeping: what reaches the registry when it succeeds
and when it fails. Training is faked here; a real run against Postgres is
shown in pipeline/train/README.md."""

import contextlib
import json
from pathlib import Path

import pytest

from pipeline import registry
from pipeline.curate import export
from pipeline.train import config as cfg
from pipeline.train import qlora

CONFIG = cfg.TrainConfig(base_model="m")


class FakeConn:
    """Records statements. Answers the one query that returns a row."""

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []

    def execute(self, sql, params=()):
        self.calls.append((sql, params))
        return type("Result", (), {"rowcount": 1, "fetchone": lambda self: (7,)})()

    @contextlib.contextmanager
    def transaction(self):
        yield

    def ran(self, sql) -> list[tuple]:
        return [params for s, params in self.calls if s == sql]


def dataset(data: Path) -> None:
    rows = [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}]
    raw = export.dumps_lines(rows)
    d = data / "datasets" / "ds-20261209T000000Z-aaaaaaaa"
    d.mkdir(parents=True)
    (d / "train.jsonl").write_bytes(raw)
    manifest = {
        "name": d.name,
        "created_at": "2026-12-09T00:00:00+00:00",
        "parent": None,
        "train_sha256": export.sha256_bytes(raw),
        "examples": 1,
        "new_examples": 1,
        "holdout": {"items": 0, "sha256": None},
    }
    (d / "manifest.json").write_text(json.dumps(manifest))


def fake_train(config, examples, out_dir):
    (out_dir / cfg.WEIGHTS).write_bytes(b"weights")
    return {"train_loss": 1.0, "wall_clock_s": 1800.0}


def test_a_successful_run_is_opened_closed_and_given_its_adapter(tmp_path):
    dataset(tmp_path)
    conn = FakeConn()
    manifest = qlora.run(CONFIG, tmp_path, conn, usd_per_hour=0.30, train_fn=fake_train)

    assert conn.ran(registry.START_RUN) == [
        ("ds-20261209T000000Z-aaaaaaaa", "m", json.dumps(CONFIG.hyperparameters()))
    ]
    assert conn.ran(registry.FINISH_RUN) == [(1800.0, 0.15, 7)]
    assert conn.ran(registry.REGISTER_ADAPTER) == [
        (
            manifest["name"],
            7,
            f"adapters/{manifest['name']}",
            manifest["sha256"],
            manifest["created_at"],
        )
    ]
    assert conn.ran(registry.FAIL_RUN) == []
    assert manifest["run_id"] == 7
    assert manifest["metrics"]["gpu_cost_usd"] == 0.15


def test_the_dataset_is_registered_before_the_run_that_names_it(tmp_path):
    dataset(tmp_path)
    conn = FakeConn()
    qlora.run(CONFIG, tmp_path, conn, train_fn=fake_train)
    order = [sql for sql, _ in conn.calls]
    assert order.index(registry.REGISTER_DATASET) < order.index(registry.START_RUN)


def test_a_failed_run_is_recorded_and_leaves_no_adapter(tmp_path):
    dataset(tmp_path)
    conn = FakeConn()

    def broken(config, examples, out_dir):
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError):
        qlora.run(CONFIG, tmp_path, conn, train_fn=broken)

    assert conn.ran(registry.FAIL_RUN) == [("RuntimeError: CUDA out of memory", 7)]
    assert conn.ran(registry.FINISH_RUN) == []
    assert conn.ran(registry.REGISTER_ADAPTER) == []
    assert list((tmp_path / "adapters").iterdir()) == []


def test_no_dataset_opens_no_run(tmp_path):
    conn = FakeConn()
    with pytest.raises(FileNotFoundError):
        qlora.run(CONFIG, tmp_path, conn, train_fn=fake_train)
    assert conn.calls == []


def test_a_damaged_dataset_opens_no_run(tmp_path):
    dataset(tmp_path)
    (tmp_path / "datasets" / "ds-20261209T000000Z-aaaaaaaa" / "train.jsonl").write_bytes(b"{}\n")
    conn = FakeConn()
    with pytest.raises(ValueError, match="manifest hash"):
        qlora.run(CONFIG, tmp_path, conn, train_fn=fake_train)
    assert conn.calls == []


def test_cost_is_wall_clock_times_the_hourly_price():
    assert registry.gpu_cost(1800.0, 0.30) == 0.15
    assert registry.gpu_cost(90.0, 0.22) == 0.0055


def test_no_price_means_no_cost():
    assert registry.gpu_cost(1800.0, None) is None


def test_a_long_error_keeps_its_end():
    conn = FakeConn()
    registry.fail_run(conn, 7, "x" * 600 + "the cause")
    ((error, run_id),) = conn.ran(registry.FAIL_RUN)
    assert len(error) == registry.ERROR_CHARS and error.endswith("the cause")


@pytest.mark.parametrize("raw,expected", [("", None), ("0.30", 0.30), (" 0 ", 0.0)])
def test_the_price_is_optional(raw, expected):
    assert qlora.price({"GPU_USD_PER_HOUR": raw}) == expected


@pytest.mark.parametrize("raw", ["cheap", "-1"])
def test_a_bad_price_is_refused(raw):
    with pytest.raises(cfg.ConfigError):
        qlora.price({"GPU_USD_PER_HOUR": raw})
