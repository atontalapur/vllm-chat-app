"""Training settings and the adapter layout. The training itself needs torch
and a model, and is proven by a real run (pipeline/train/README.md)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pipeline.train import config as cfg

NOW = datetime(2026, 12, 10, 9, 30, tzinfo=UTC)
DATASET = {"name": "ds-a", "train_sha256": "a" * 64, "examples": 29, "new_examples": 29}


def staged(adapters: Path, weights: bytes = b"weights") -> Path:
    staging = adapters / ".staging-x"
    staging.mkdir(parents=True)
    (staging / cfg.WEIGHTS).write_bytes(weights)
    return staging


def test_only_the_base_model_is_required():
    config = cfg.TrainConfig.from_env({"TRAIN_BASE_MODEL": "Qwen/Qwen2.5-7B-Instruct"})
    assert config.quantize is True
    assert (config.lora_r, config.lora_alpha, config.epochs) == (16, 32, 3.0)


def test_a_missing_base_model_is_an_error():
    with pytest.raises(cfg.ConfigError, match="TRAIN_BASE_MODEL"):
        cfg.TrainConfig.from_env({})


def test_an_empty_setting_means_the_default():
    config = cfg.TrainConfig.from_env(
        {"TRAIN_BASE_MODEL": "m", "TRAIN_EPOCHS": "", "TRAIN_LORA_R": " "}
    )
    assert (config.epochs, config.lora_r) == (3.0, 16)


def test_settings_are_read_with_their_types():
    config = cfg.TrainConfig.from_env(
        {
            "TRAIN_BASE_MODEL": "m",
            "TRAIN_QUANTIZE": "0",
            "TRAIN_EPOCHS": "1.5",
            "TRAIN_LEARNING_RATE": "1e-4",
            "TRAIN_LORA_R": "8",
            "TRAIN_TARGET_MODULES": "q_proj,v_proj",
        }
    )
    assert config.quantize is False
    assert (config.epochs, config.learning_rate, config.lora_r) == (1.5, 1e-4, 8)
    assert config.target_modules == "q_proj,v_proj"


@pytest.mark.parametrize(
    "name,value",
    [
        ("TRAIN_EPOCHS", "many"),
        ("TRAIN_LORA_R", "1.5"),
        ("TRAIN_QUANTIZE", "maybe"),
        ("TRAIN_EPOCHS", "0"),
        ("TRAIN_BATCH_SIZE", "-1"),
        ("TRAIN_LORA_DROPOUT", "1"),
    ],
)
def test_a_bad_setting_is_refused(name, value):
    with pytest.raises(cfg.ConfigError):
        cfg.TrainConfig.from_env({"TRAIN_BASE_MODEL": "m", name: value})


def test_hyperparameters_hold_every_setting_but_the_base_model():
    config = cfg.TrainConfig(base_model="m")
    values = config.hyperparameters()
    assert "base_model" not in values
    assert values["lora_r"] == 16 and values["quantize"] is True and values["seed"] == 42
    json.dumps(values)


def test_target_modules_is_a_keyword_or_a_list():
    assert cfg.target_modules("all-linear") == "all-linear"
    assert cfg.target_modules("q_proj, v_proj,") == ["q_proj", "v_proj"]


def test_only_messages_reach_the_trainer():
    rows = [{"messages": [{"role": "user", "content": "q"}], "meta": {"request_id": "r1"}}]
    assert cfg.to_chat(rows) == [{"messages": [{"role": "user", "content": "q"}]}]


def test_an_adapter_is_named_after_its_weights_and_records_its_lineage(tmp_path):
    staging = staged(tmp_path)
    config = cfg.TrainConfig(base_model="m")
    manifest = cfg.publish(staging, tmp_path, DATASET, config, {"train_loss": 1.2}, NOW)

    digest = cfg.sha256_file(tmp_path / manifest["name"] / cfg.WEIGHTS)
    assert manifest["name"] == f"ad-20261210T093000Z-{digest[:8]}"
    assert manifest["sha256"] == digest
    assert manifest["dataset"] == {"name": "ds-a", "train_sha256": "a" * 64, "examples": 29}
    assert manifest["base_model"] == "m"
    assert manifest["hyperparameters"] == config.hyperparameters()
    assert manifest["metrics"] == {"train_loss": 1.2}
    assert json.loads((tmp_path / manifest["name"] / "manifest.json").read_text()) == manifest
    assert not staging.exists()


def test_an_adapter_is_readable_by_other_users(tmp_path):
    staging = staged(tmp_path)
    staging.chmod(0o700)
    (staging / cfg.WEIGHTS).chmod(0o600)
    manifest = cfg.publish(staging, tmp_path, DATASET, cfg.TrainConfig(base_model="m"), {}, NOW)
    assert (tmp_path / manifest["name"]).stat().st_mode & 0o777 == 0o755
    weights = tmp_path / manifest["name"] / cfg.WEIGHTS
    assert weights.stat().st_mode & 0o777 == 0o644


def test_a_run_that_left_no_weights_publishes_nothing(tmp_path):
    staging = tmp_path / ".staging-x"
    staging.mkdir()
    with pytest.raises(FileNotFoundError):
        cfg.publish(staging, tmp_path, DATASET, cfg.TrainConfig(base_model="m"), {}, NOW)
    assert [p.name for p in tmp_path.iterdir()] == [".staging-x"]


def test_an_existing_adapter_is_never_overwritten(tmp_path):
    config = cfg.TrainConfig(base_model="m")
    first = cfg.publish(staged(tmp_path), tmp_path, DATASET, config, {"run": 1}, NOW)
    with pytest.raises(FileExistsError):
        cfg.publish(staged(tmp_path), tmp_path, DATASET, config, {"run": 2}, NOW)
    kept = json.loads((tmp_path / first["name"] / "manifest.json").read_text())
    assert kept["metrics"] == {"run": 1}
