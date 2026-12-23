# Train

Stage 3 of the loop. The newest dataset goes in, a LoRA adapter comes out.

```
make train
```

On the GPU box this stops vLLM for the length of the run and starts it again after. See
[GPU handoff](../../docs/gpu-handoff.md).

| File | Does |
|---|---|
| `config.py` | Settings from `TRAIN_*`, and the adapter directory layout. Standard library, unit-tested |
| `trigger.py` | Whether enough new examples are waiting. Standard library, unit-tested |
| `qlora.py` | The job: TRL `SFTTrainer` with a PEFT `LoraConfig` over a 4-bit base model |
| `Dockerfile`, `pyproject.toml`, `uv.lock` | The `trainer` image. Separate from the pipeline image, which pins CPU-only torch |

## What it does

1. Finds the newest dataset under `data/datasets/` and checks `train.jsonl` against the hash
   in its manifest. A mismatch stops the run.
2. Loads the base model in 4-bit NF4 (QLoRA) and trains a LoRA adapter on the `messages` of
   every example. `meta` is not shown to the model.
3. Writes `data/adapters/ad-<utc time>-<first 8 of the weights' sha256>/`.

Each adapter is trained from the base model on the whole cumulative dataset. Adapters are
never stacked.

## When it trains

`make train` trains only when at least `TRAIN_MIN_EXAMPLES` (default 20) examples have been
exported since the newest adapter. Datasets are cumulative, so that is the newest dataset's
count minus the count the newest adapter was trained on. Otherwise it prints the reason and
exits 0:

```
"trained": false,
"reason": "below threshold: 0 new examples, need 20"
```

`FORCE=1 make train` trains regardless. There is no scheduler. A cron line that runs
`make train` is enough, because a run with nothing to do is cheap and exits 0.

`python -m pipeline.train.trigger` answers the same question on its own, exiting 0 for
train and 3 for not, for scripts that need to know before stopping anything.

## The adapter directory

```
data/adapters/ad-20261210T204757Z-70068ce3/
  adapter_model.safetensors   the weights; the name ends in the start of their hash
  adapter_config.json         PEFT's own config, which vLLM reads
  manifest.json               lineage and measurements
```

`manifest.json` records the dataset's name and hash, the base model, every hyperparameter,
and what the run measured: final training loss, steps, wall clock, device, peak GPU memory
and library versions. It is written into a scratch directory that is renamed into place at
the end, so a half-trained adapter never appears under an adapter name. A failed run removes
its own scratch directory. Nothing deletes or overwrites a published adapter.

## In the registry

Every run is a `training_runs` row ([run registry](../../docs/run-registry.md)), opened
before the model loads so a run that is killed still shows as started. It closes as
`succeeded` together with its `adapters` row, or as `failed` with the error. The run's id is
in the adapter's manifest as `run_id`. From the local runs on 2026-12-10, one forced run and
one pointed at a model that does not exist:

```
 id |           dataset            |  status   | wall_clock_s | gpu_cost_usd | error
----+------------------------------+-----------+--------------+--------------+----------------------------------
  1 | ds-20261209T180800Z-2f2eec28 | succeeded |         87.5 |       0.0073 |
  2 | ds-20261209T180800Z-2f2eec28 | failed    |              |              | OSError: no-such-org/no-such-mod…

             name             | run_id |                 path
------------------------------+--------+---------------------------------------
 ad-20261210T210222Z-41eb1f2f |      1 | adapters/ad-20261210T210222Z-41eb1f2f
```

`GPU_USD_PER_HOUR` is the box's hourly price. With it set, each run records wall clock
times that price (the 0.0073 above is 87.5 s at a made-up 0.30, to exercise the column).
Unset, the cost stays empty.
`.env.example` sets it to run 1's 0.249, so change it to the price of the box you rent.
`LOCAL=1` runs record no cost.

One gap: if the database write fails after the adapter is on disk, the adapter has no row
and the run stays `running`. The job exits non-zero and says so. Nothing repairs it yet.

## Settings

All optional. Defaults are in `config.py` and listed in `.env.example`. The values chosen for
loop runs 2 and 3 are in [docs/loop-runs.md](../../docs/loop-runs.md).

| Variable | Default | |
|---|---|---|
| `TRAIN_BASE_MODEL` | `MODEL_ID` | Train on the model that is served |
| `TRAIN_EPOCHS` | 3 | |
| `TRAIN_LEARNING_RATE` | 2e-4 | Cosine schedule, 10% warmup |
| `TRAIN_LORA_R` / `TRAIN_LORA_ALPHA` / `TRAIN_LORA_DROPOUT` | 16 / 32 / 0.05 | |
| `TRAIN_TARGET_MODULES` | `all-linear` | Or a comma list such as `q_proj,v_proj` |
| `TRAIN_BATCH_SIZE` / `TRAIN_GRAD_ACCUM` | 4 / 1 | |
| `TRAIN_MAX_LENGTH` | 1024 | Tokens. Longer examples are truncated |
| `TRAIN_SEED` | 42 | |
| `GPU_USD_PER_HOUR` | unset (0.249 in `.env.example`) | Price used for a run's recorded cost |
| `TRAIN_QUANTIZE` | 1 | 0 only for the CPU smoke run |

## Choices

- **Loss covers the whole conversation**, prompt included. Assistant-only loss needs
  generation markers in the chat template and Qwen2.5's has none.
- **No checkpoints and no tracker.** One adapter per run, saved once. The manifest is the
  record.
- **Offline on the box.** The trainer mounts vLLM's weight cache read-only with
  `HF_HUB_OFFLINE=1`, so it trains on the weights being served and cannot fetch others.
- **The image is large** (9.6 GB on arm64) because torch's CUDA build ships its own CUDA
  libraries. CI validates the compose file but does not build this image.

## Smoke run on a laptop

`LOCAL=1 make train` runs the same code on CPU with `HuggingFaceTB/SmolLM2-135M-Instruct`,
unquantised. It proves the plumbing, not the result. From the run on 2026-12-10, on the
29-example dataset `ds-20261209T180800Z-2f2eec28`:

```
$ DATA_PATH=<scratch dir> LOCAL=1 make train
  "name": "ad-20261210T204757Z-70068ce3",
  "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "metrics": { "train_loss": 2.3107, "steps": 24, "wall_clock_s": 234.8, "device": "cpu" }
```

## Not yet measured

The 7B QLoRA run on the 3090 with these settings: training time and peak VRAM.
That needs a session on the GPU box. Until then no number for it appears anywhere.
