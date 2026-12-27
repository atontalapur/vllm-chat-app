# Settings for loop runs 2 and 3

Set on 2026-12-21, before either run, so the settings cannot be picked to suit the result.
All three runs' results are in the [README](../README.md).

Both runs were done on 2026-12-23. Run 2 was rejected for a target set drop of 0.053, so run 3
used the exception below: 6 epochs at 1e-4. It was promoted. [What happened](#what-happened)
has the details.

| | Run 1 (done) | Run 2 | Run 3 |
|---|---|---|---|
| Bank | `worldcup-bank-v1` | `worldcup-bank-v2` | `worldcup-bank-v2` |
| `TRAIN_EPOCHS` | 3 | **6** | **10** |
| `TRAIN_LEARNING_RATE` | 2e-4 | 2e-4 | 2e-4 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | same | same |
| Batch size, seed | 4, 42 | same | same |
| Gate | defaults | same | same |

**One exception.** If run 2 is rejected because the regression or target set dropped past the
tolerance, run 3 uses 6 epochs at `TRAIN_LEARNING_RATE=1e-4` instead. More epochs would push
the same way. If a run stops on an error, fix it and resume with the same settings.

## Why more epochs

Run 1 learned the form of the answers but often not the fact. Its wrong answers are short and
confident, like the gold answers, with the wrong name or margin in them. How much it improved
on a held-out prompt went with how many other phrasings of that fact it trained on:

| Other phrasings trained on | Held-out items | Base | Adapter |
|---|---|---|---|
| 0 | 3 | 0.417 | 0.250 |
| 1 | 20 | 0.175 | 0.225 |
| 2 | 9 | 0.139 | 0.472 |

These are small groups, so this is a reason to try more exposure per fact, not proof that it
works. Training loss was also still falling in the last epoch.

The risk is the target set, which holds facts the adapter never trains on. It fell 0.048 in
run 1 against a tolerance of 0.05, and more epochs could push it over. The gate rejects the
adapter if so.

## Commands

Run these inside `tmux`, through `scripts/run-then-stop.sh` so that the box does not bill for
hours after the run ends (`docs/commands.md`, section 7).

On the box, with `worldcup-bank-v2` merged and run 1's `datasets/`, `holdout/` and `adapters/`
copied into `data/`. Without them, prompts that run 1 held out could be trained on.

Set `GPU_USD_PER_HOUR` in `.env` to the price of the box you rented. `.env.example` has run 1's
price, 0.249.

```bash
# Run 2
TRAIN_EPOCHS=6 scripts/run-then-stop.sh make loop

# Run 3
FORCE=1 TRAIN_EPOCHS=10 scripts/run-then-stop.sh make loop

# Run 3, if run 2 dropped the regression or target set past the tolerance
FORCE=1 TRAIN_EPOCHS=6 TRAIN_LEARNING_RATE=1e-4 scripts/run-then-stop.sh make loop
```

Run 3 needs `FORCE=1`. Run 2 will have used nearly every bank prompt, so fewer than
`TRAIN_MIN_EXAMPLES` will be new and `make train` would skip.

If the loop stops partway, repeat the same variables on the resumed command, for example
`TRAIN_EPOCHS=6 make train gate promote`. Without them training falls back to 3 epochs. The
adapter's `manifest.json` and its `training_runs` row record the values used.

## Restoring run 1's registry

A new box starts with an empty database, so the registry would show runs 2 and 3 but not
run 1. To keep all three, load run 1's dump before the first `make up`, with `.env` filled in
and the dump copied to the box:

```bash
docker compose up -d --wait postgres

# The dump has the grants but not the roles they name. Create the roles first.
docker compose run --rm -T --entrypoint sh db-migrate -c \
  'psql -v ON_ERROR_STOP=1 -v api="$API_DB_PASSWORD" -v curator="$CURATOR_DB_PASSWORD"' <<'SQL'
CREATE ROLE api_writer LOGIN PASSWORD :'api';
CREATE ROLE curator LOGIN PASSWORD :'curator';
SQL

gunzip -c traces-dump.sql.gz | docker compose exec -T postgres \
  psql -U traces -d traces -q -1 -v ON_ERROR_STOP=1

make up
```

Do not skip the roles. The dump marks every migration as applied, so `db-migrate` would report
success without creating them, and the api and the curation job could not log in.

The restore is one transaction. On a database that already has tables it fails and changes
nothing.

## Expected size

Estimates, from run 1's 1.0 s per step and at most 354 training examples (run 1's 106 plus up
to 248 from `v2`):

| | Steps | Training time | Training cost at $0.249/hr |
|---|---|---|---|
| Run 2 | 534 | 9 min | $0.04 |
| Run 3 | 890 | 15 min | $0.06 |

The recorded cost covers training only. Capture, the gate and the downloads are billed too.

## Reading the results

- Run 2 changes the data and the epochs together. If it passes, the run does not say which
  one did it.
- If run 2 is promoted, run 3 is compared with run 2's adapter, not the base model.
- Both runs are gated on largely the same held-out prompts. Two tries give chance two
  openings, so report both results, not just the better one.

## What happened

| | Run 2 | Run 3 |
|---|---|---|
| Rated down and selected | 421 | 418 |
| Rejected as near a training or held-out prompt | 139 | 411 |
| Rejected as truncated / too close to the eval sets | 2 / 5 | 2 / 5 |
| Corrections verified | 275 | 0 |
| New training examples / held-out items | 207 / 68 | 0 / 0 |
| Dataset | `ds-20261223T062038Z-fcd7fba6` | the same one |
| Steps, mean training loss | 474, 0.318 | 474, 0.358 |
| Peak training memory | 8.73 GB | 8.73 GB |
| Without serving | not comparable, see below | 570 s |

Run 3 found nothing new, as expected, and `FORCE=1` made it train on run 2's dataset. The two
runs therefore differ only in learning rate.

**Run 2 stopped once.** Training finished, then vLLM could not start again. Ubuntu's automatic
updates had replaced the NVIDIA driver during the run (580.95.05 to 580.196.07), so the loaded
kernel module no longer matched the libraries. The updates were turned off, the module was
reloaded, and the run resumed with `make gate promote`. The adapter was not retrained.

**The box needed the NVIDIA container toolkit.** `daemon.json` already listed the `nvidia`
runtime, but the toolkit was not installed and `make up` failed.

**The box sat idle for about 18.5 hours after run 3**, because nothing stopped it. It was up for
about 23.7 hours, or about $5.40 at $0.228/hr before storage and bandwidth. About $4.20 of that
was idle time. `scripts/run-then-stop.sh` was written because of this.

The setup steps for the first two problems are in [commands.md](commands.md), section 2.

## Before run 4

The target set is now `worldcup-v2`, with its own limit of 0.03. The limit was set on 2026-12-25,
before any adapter was scored on the set.

The base model on `worldcup-v2`, answered and judged by the laptop's compressed
`qwen2.5:7b-instruct` with rubric-v2. **Provisional:** run 4's gate scores it with the real model.

Corrected on 2026-12-27: that was not true when it was written. Once run 3's registry is
restored, the gate compares with run 3's adapter, not the base model. The gate now scores the
base model on this set as well.

| Items | Score | Full marks |
|---|---|---|
| 52 from `worldcup-v1` | 0.062 | 1 |
| 103 new | 0.553 | 57 |
| All 155 | 0.389 | 58 |

How the limit was chosen, assuming single answers move as much as they did on `worldcup-v1` in
runs 1 to 3 (standard deviation 0.215):

| Limit | Rejects a harmless adapter | Catches a true 0.05 drop |
|---|---|---|
| 0.05 | under 1% | 50% |
| **0.03** | 4% | 88% |
| 0.02 | 12% | 96% |

- An adapter whose true drop is 0.03 passes about half the time. Runs 1 to 3 fell 0.014 to 0.034
  on `worldcup-v1`.
- The assumption is untested. The base model gets far more of the new items right, so answers may
  move by a different amount.

### Run 4

Set on 2026-12-27, before the run.

| | Run 3 | Run 4 |
|---|---|---|
| Bank | `worldcup-bank-v2`, 3 phrasings per fact | `worldcup-bank-v3`, 5 per fact and 60 new facts |
| `TRAIN_EPOCHS`, `TRAIN_LEARNING_RATE` | 6, 1e-4 | same |
| LoRA, batch size, seed | 16 / 32 / 0.05, 4, 42 | same |
| Compared with | base model | run 3's adapter |
| Regression, target tolerance | 0.05, 0.05 (`worldcup-v1`) | 0.05, 0.03 (`worldcup-v2`) |
| Target against the base model | not checked | at most 0.05 below |

Only the data changes. Per phrasing, though, the model sees each fact more often, because a fact
has more phrasings and the epochs stay the same.

**What to look at.** The 100 old held-out prompts show what more phrasings per fact do. The new
held-out prompts show how well new facts are learned. The gate scores them together, so report
them apart as well.

**Before `make loop`:** copy run 3's `datasets/`, `holdout/` and `adapters/` from
`data/gpu-run-20261223/` into `data/`, and restore `run3/traces-dump-final.sql.gz` as in
[Restoring run 1's registry](#restoring-run-1s-registry). Then:

```bash
TRAIN_EPOCHS=6 TRAIN_LEARNING_RATE=1e-4 MAX_HOURS=8 scripts/run-then-stop.sh make loop
```

**Expected time**, scaled from runs 2 and 3, if the served adapter fails every new prompt:

| Step | |
|---|---|
| Capture, 1,085 prompts | 1 h 30 min |
| Curation, up to 614 corrections | 45 min |
| Training, up to 772 examples, and restarting the server | 25 min |
| Gate, up to 255 held-out items | 1 h 15 min |
| **`make loop`** | **about 4 h** |

Setting up the box, copying the results and destroying it add about 1.5 h. At $0.25/hr that is
about $1.40 before storage and bandwidth.
