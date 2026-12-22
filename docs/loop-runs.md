# Settings for loop runs 2 and 3

Set on 2026-12-21, before either run, so the settings cannot be picked to suit the result.
Run 1 is in the [README](../README.md).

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

On the box, with `worldcup-bank-v2` merged and run 1's `datasets/`, `holdout/` and `adapters/`
copied into `data/`. Without them, prompts that run 1 held out could be trained on.

Set `GPU_USD_PER_HOUR` in `.env` to the price of the box you rented. `.env.example` has run 1's
price, 0.249.

```bash
# Run 2
TRAIN_EPOCHS=6 make loop

# Run 3
FORCE=1 TRAIN_EPOCHS=10 make loop

# Run 3, if run 2 dropped the regression or target set past the tolerance
FORCE=1 TRAIN_EPOCHS=6 TRAIN_LEARNING_RATE=1e-4 make loop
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
