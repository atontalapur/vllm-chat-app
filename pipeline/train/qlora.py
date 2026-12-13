"""Stage 3: train a LoRA adapter on the newest dataset.

    make train

Reads `data/datasets/<newest>/train.jsonl` after checking it against its
manifest hash, trains with TRL's SFTTrainer and a PEFT LoraConfig, and writes
`data/adapters/ad-<time>-<sha8>/` (see config.py for the layout).

**QLoRA.** The base model is loaded in 4-bit NF4 with bfloat16 compute, which
is what lets a 7B model train on a 24 GB card. `TRAIN_QUANTIZE=0` loads it
unquantised. That exists for the CPU smoke run with a tiny model, where
bitsandbytes has nothing to do.

**Only when there is enough new data.** `trigger.py` decides. Below
`TRAIN_MIN_EXAMPLES` the job prints why and exits 0. `TRAIN_FORCE=1` trains
anyway.

**Always from the base model.** Datasets are cumulative, so each adapter is
trained from scratch on everything so far, never stacked on the last adapter.

**Loss is over the whole conversation**, prompt included. Assistant-only loss
needs generation markers in the chat template, and Qwen2.5's has none.

**Recorded in the registry.** A `training_runs` row is opened before the
model loads and closed when the run ends, as succeeded with its `adapters`
row or as failed with the error. `GPU_USD_PER_HOUR` turns wall clock into a
cost; unset, the cost stays empty.

**What it measures.** Wall clock, final training loss, and peak GPU memory as
torch saw it. The peak is the number that decides whether training can share
the card with serving.

Runs in the `trainer` image. torch and friends are imported inside `train`,
so `--help` and the config errors work without them.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline import registry  # noqa: E402
from pipeline.curate import export  # noqa: E402
from pipeline.train import config as cfg  # noqa: E402
from pipeline.train import trigger  # noqa: E402


def train(config: cfg.TrainConfig, examples: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Train and save the adapter into `out_dir`. Returns what was measured."""
    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset

    cuda = torch.cuda.is_available()
    quantization = None
    if config.quantize:
        quantization = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    lora = peft.LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=cfg.target_modules(config.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    args = trl.SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.grad_accum,
        max_length=config.max_length,
        seed=config.seed,
        lr_scheduler_type="cosine",
        # A float below 1 is a share of the total steps.
        warmup_steps=0.1,
        logging_steps=1,
        # One adapter per run, written once at the end. No checkpoints, no
        # tracker: the manifest and the registry are the record.
        save_strategy="no",
        report_to="none",
        bf16=cuda,
        use_cpu=not cuda,
    )
    trainer = trl.SFTTrainer(
        model=config.base_model,
        args=args,
        train_dataset=Dataset.from_list(cfg.to_chat(examples)),
        peft_config=lora,
        quantization_config=quantization,
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    result = trainer.train()
    wall_clock_s = time.monotonic() - started
    trainer.model.save_pretrained(str(out_dir))

    return {
        "train_loss": round(float(result.training_loss), 4),
        "steps": int(result.global_step),
        "wall_clock_s": round(wall_clock_s, 1),
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
        },
    }


def run(
    config: cfg.TrainConfig,
    data_dir: Path,
    conn: Any,
    usd_per_hour: float | None = None,
    train_fn: Any = train,
) -> dict[str, Any]:
    """One training run, recorded in the registry from start to finish.

    `conn` is an autocommit connection: the run row has to be visible while
    training is still going, and must survive the job being killed.
    """
    dataset = export.latest_dataset(data_dir)
    if dataset is None:
        raise FileNotFoundError(
            f"no dataset under {data_dir / export.DATASETS_DIR}; run make curate"
        )
    examples = export.read_examples(dataset)
    dataset_manifest = json.loads((dataset / "manifest.json").read_text())

    registry.register_datasets(conn, data_dir / export.DATASETS_DIR)
    run_id = registry.start_run(conn, dataset.name, config.base_model, config.hyperparameters())

    adapters = data_dir / cfg.ADAPTERS_DIR
    adapters.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=adapters))
    try:
        metrics = train_fn(config, examples, staging)
        metrics["gpu_cost_usd"] = registry.gpu_cost(metrics["wall_clock_s"], usd_per_hour)
        manifest = cfg.publish(
            staging, adapters, dataset_manifest, config, metrics, datetime.now(UTC), run_id
        )
    except BaseException as exc:
        # A failed run leaves nothing behind. This is the run's own scratch
        # directory, never a published adapter.
        shutil.rmtree(staging, ignore_errors=True)
        with contextlib.suppress(Exception):
            registry.fail_run(conn, run_id, f"{type(exc).__name__}: {exc}")
        raise
    registry.finish_run(conn, run_id, manifest, f"{cfg.ADAPTERS_DIR}/{manifest['name']}")
    return manifest


def price(env: Any) -> float | None:
    raw = env.get("GPU_USD_PER_HOUR", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise cfg.ConfigError(f"GPU_USD_PER_HOUR={raw!r} is not a number") from exc
    if value < 0:
        raise cfg.ConfigError("GPU_USD_PER_HOUR must not be negative")
    return value


def main() -> int:
    data_dir = Path(os.environ.get("DATA_DIR", "/data"))
    dsn = os.environ.get("TRAIN_DB_URL", "")
    if not dsn:
        print("error: TRAIN_DB_URL is not set", file=sys.stderr)
        return 2
    try:
        config = cfg.TrainConfig.from_env(os.environ)
        usd_per_hour = price(os.environ)
        decision = trigger.from_env(os.environ, data_dir)
        if not decision.train:
            # Not an error: most checks find too little new data.
            print(json.dumps({"stage": "train", "trained": False, **asdict(decision)}, indent=2))
            return 0
        import psycopg

        with psycopg.connect(dsn, autocommit=True) as conn:
            manifest = run(config, data_dir, conn, usd_per_hour)
    except (cfg.ConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {"stage": "train", "trained": True, "trigger": decision.reason, **manifest}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
