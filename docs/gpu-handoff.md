# GPU handoff

Training and serving do not share the card. `make train` stops vLLM, trains, and starts
vLLM again. The script is `scripts/train-handoff.sh`.

## Why not side by side

Measured on the RTX 3090 on 2026-09-16, commands and output in
[spike S0-2](spikes/s0-2-gpu-coresidency.md):

| Measurement | GB |
|---|---|
| Serving, default settings | 21.0 |
| Serving, shrunk (1 sequence, 2048 context, 0.72 utilisation) | 16.7 |
| QLoRA, one step, peak, serving stopped | 13.2 |
| Shrunk serving and QLoRA together | out of memory |

Each process needs its own copy of the base weights, and two copies do not fit in 24 GB at
any setting. So the loop is batched: serve and collect, stop, train, serve again.

## What the script does

1. Asks the trigger whether enough new examples are waiting. No GPU involved. If not, it
   exits 0 and serving is never touched.
2. Notes which services are running and the card's memory in use, then stops `vllm`.
3. Runs the trainer.
4. Brings back every service that was running and waits for vLLM's health check. This runs
   whether training succeeded, failed or was interrupted.
5. Prints a report as its last line and exits with the trainer's status:

```
{"stage": "handoff", "serving_stopped": "yes", "train_exit": 0, "serving_downtime_s": ..., "vram_mib_serving": ..., "vram_mib_after_stop": ...}
```

If vLLM was not running, it is left that way. On a stack with no vllm service (`LOCAL=1`)
steps 2 and 4 are skipped.

## What users see

While vLLM is down the api and ui stay up. Chat requests fail with an upstream error until
vLLM is healthy again. Downtime is training time plus vLLM's cold start, which is weight
loading from the local cache, not a download.

## If it goes wrong

| Symptom | State | Do |
|---|---|---|
| Training failed | Serving restored, run recorded as `failed`, no adapter | Read the error in `training_runs.error` |
| Script killed with Ctrl-C or TERM | Serving restored by the exit trap | Nothing |
| Machine lost power mid-run | vLLM stopped, run still `running` | `make up`. The stale run row stays as a record |
| vLLM does not come back healthy | Script exits non-zero | `docker compose logs vllm`, then `make up` |

## Tested

`pipeline/tests/test_handoff.py` runs the script against a stand-in for `docker compose` and
checks the order of operations: trigger before stop, stop before train, restart after
train, restart after a failed train, nothing touched when there is nothing to train on.

## Not yet measured

The handoff on the box itself: real downtime, memory freed by the stop, and the trainer's
peak with this project's settings (batch 4, no gradient checkpointing). The spike's 13.2 GB
was one step at batch 1. These get filled in from the first box run.
