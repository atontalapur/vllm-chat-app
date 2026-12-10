"""Training settings and the adapter directory layout. Standard library only,
so everything here is unit-tested without torch.

An adapter is a directory, `data/adapters/ad-<utc time>-<first 8 of its
weights' sha256>/`, holding what PEFT saved plus `manifest.json`: the dataset
it was trained on (name and hash), the base model, every hyperparameter, and
what the run measured. Nothing here deletes or overwrites an adapter.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ADAPTERS_DIR = "adapters"
WEIGHTS = "adapter_model.safetensors"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class TrainConfig:
    base_model: str
    # 4-bit NF4 base weights (QLoRA). Off only for the CPU smoke run.
    quantize: bool = True
    epochs: float = 3.0
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"
    batch_size: int = 4
    grad_accum: int = 1
    max_length: int = 1024
    seed: int = 42

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> TrainConfig:
        base_model = env.get("TRAIN_BASE_MODEL", "").strip()
        if not base_model:
            raise ConfigError("TRAIN_BASE_MODEL is not set")
        fields: dict[str, Any] = {"base_model": base_model}
        for name, kind in _ENV.items():
            raw = env.get(f"TRAIN_{name.upper()}", "").strip()
            if not raw:
                continue
            try:
                fields[name] = _flag(raw) if kind is bool else kind(raw)
            except ValueError as exc:
                raise ConfigError(
                    f"TRAIN_{name.upper()}={raw!r} is not a valid {kind.__name__}"
                ) from exc
        config = cls(**fields)
        config.check()
        return config

    def check(self) -> None:
        positive = (
            "epochs",
            "learning_rate",
            "lora_r",
            "lora_alpha",
            "batch_size",
            "grad_accum",
            "max_length",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ConfigError(f"{name} must be greater than 0")
        if not 0 <= self.lora_dropout < 1:
            raise ConfigError("lora_dropout must be in [0, 1)")

    def hyperparameters(self) -> dict[str, Any]:
        """Everything that shapes the adapter, as recorded in the manifest and
        the registry. The base model is recorded beside it, not inside."""
        values = asdict(self)
        del values["base_model"]
        return values


_ENV: dict[str, type] = {
    "quantize": bool,
    "epochs": float,
    "learning_rate": float,
    "lora_r": int,
    "lora_alpha": int,
    "lora_dropout": float,
    "target_modules": str,
    "batch_size": int,
    "grad_accum": int,
    "max_length": int,
    "seed": int,
}


def _flag(raw: str) -> bool:
    value = raw.lower()
    if value in ("1", "true", "on", "yes"):
        return True
    if value in ("0", "false", "off", "no"):
        return False
    raise ValueError(raw)


def target_modules(spec: str) -> str | list[str]:
    """`all-linear` is passed to PEFT as is. Anything else is a comma list of
    module names."""
    return spec if spec == "all-linear" else [m.strip() for m in spec.split(",") if m.strip()]


def to_chat(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dataset rows as the trainer wants them: the messages and nothing else.
    `meta` stays in the dataset file."""
    return [{"messages": e["messages"]} for e in examples]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def publish(
    staging: Path,
    adapters_dir: Path,
    dataset_manifest: dict[str, Any],
    config: TrainConfig,
    metrics: dict[str, Any],
    now: datetime,
    run_id: int | None = None,
) -> dict[str, Any]:
    """Name a finished adapter after its weights, write its manifest and move
    it into place. `staging` must be inside `adapters_dir`, so the move is a
    rename and a half-written directory never looks like an adapter."""
    weights = staging / WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(f"{weights}: training left no adapter weights")
    digest = sha256_file(weights)
    name = f"ad-{now.strftime('%Y%m%dT%H%M%SZ')}-{digest[:8]}"
    final = adapters_dir / name
    if final.exists():
        raise FileExistsError(f"{final} already exists; adapters are never overwritten")
    manifest = {
        "name": name,
        "created_at": now.isoformat(timespec="seconds"),
        "sha256": digest,
        # The training_runs row in the registry.
        "run_id": run_id,
        "base_model": config.base_model,
        "dataset": {
            "name": dataset_manifest["name"],
            "train_sha256": dataset_manifest["train_sha256"],
            "examples": dataset_manifest["examples"],
        },
        "hyperparameters": config.hyperparameters(),
        "metrics": metrics,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Read later by vLLM and the gate, which run as other users. safetensors
    # writes the weights private to their creator.
    for path in staging.iterdir():
        path.chmod(0o644)
    staging.chmod(0o755)
    staging.rename(final)
    return manifest
