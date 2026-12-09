# Curation

Turns traces into a training set. Built up one story at a time; this file lists what
exists.

```bash
make curate
```

| Step | Module | State |
|---|---|---|
| Select failed traces | `select.py` | done (S3-1) |
| Quality filters | `quality.py` | done (S3-4) |
| Attach corrected targets from the bank | `correct.py` | done (S3-6) |
| Corrected targets from a teacher model | | S3-9 |
| Near-duplicate removal | | S3-2 |
| Contamination check against the eval set | | S3-3 |
| PII scrub | | S3-7 |
| Held-out split | | S3-8 |
| Export with a content hash | | S3-5 |

## Selection

A trace is selected when at least one reason applies. Each is a variable in `.env`, read
when the job runs. An empty value switches that reason off.

| Reason | Applies when | Variable | Default |
|---|---|---|---|
| `low_logprob` | `mean_logprob` is below the threshold | `CURATE_MAX_MEAN_LOGPROB` | `-0.7` |
| `low_judge_score` | `judge_score` is below the threshold | `CURATE_MAX_JUDGE_SCORE` | `1.0` |
| `regenerated` | the same conversation was sent again within the window | `CURATE_REGENERATE_WINDOW_S` | `300` |
| a signal kind | a `failure_signals` row of a listed kind exists | `CURATE_SIGNALS` | `thumbs_down` |

The defaults are starting points, not measurements. S6-4 sets them from observed runs.

`upstream_error` cannot be listed in `CURATE_SIGNALS`: a request that never reached the
model left no trace to correct.

Selected traces get `curation_status = 'selected'` and their reasons in
`selection_reasons`. A trace that matches nothing stays unprocessed and is looked at again
next run, so a rating that arrives late still counts.

The job prints its funnel:

```json
{
  "stage": "select",
  "examined": 12,
  "selected": 5,
  "left_unprocessed": 7,
  "by_reason": {"low_judge_score": 1, "low_logprob": 2, "regenerated": 1, "thumbs_down": 2}
}
```

A trace with two reasons counts under both.

## Quality filters

Runs after selection and before corrections, so no judge call is spent on a trace that is
about to be dropped. A selected trace is rejected when:

| Reason | Applies when |
|---|---|
| `empty_response` | the model returned nothing |
| `truncated` | generation stopped on `max_tokens` (`finish_reason: length`) |
| `no_finish_reason` | the stream ended without one, which a connection lost mid-answer leaves behind |
| `prompt_too_long` | the conversation is over `CURATE_MAX_PROMPT_CHARS` (default 4000) |

For the first three, the likeliest reason the answer was rated bad is that it was cut off,
not that the model was wrong. Correcting it would teach a fact the model may already have.

Rejected traces get `curation_status = 'rejected_quality'` and the reason in
`rejection_reason`. Nothing is deleted. The job prints counts per reason.

## Corrections

Training on a failed response would teach the failure, so each selected trace needs the
answer it should have had. `correct.py` gets it from the prompt bank
(`pipeline/bank/README.md`):

1. Take the trace's prompt. Only single-question conversations are handled. A multi-turn
   trace cannot match a bank item and waits for the teacher source (S3-9).
2. Look it up in the bank, ignoring case and spacing. The item's `gold` is the target.
3. Have the judge score `gold` against the item's own claims, once per fact. Gold that
   fails is a broken bank item: the job reports it, writes no correction for its traces, and
   exits 1.
4. Have the judge score the trace's original response and store it in `traces.judge_score`.

Rows land in `corrections` (`pipeline/db/migrations/0005_corrections.sql`) with
`source = 'bank'` and `verified = true`. The curator can insert a correction and mark one
verified. It cannot change a target or delete a row.

```json
{
  "stage": "correct",
  "verify": true,
  "pending": 7,
  "corrected": 7,
  "verified": 7,
  "no_bank_match": 0,
  "skipped_bad_gold": 0
}
```

The judge is the base model, pinned by name, the same ruler the eval uses
(`JUDGE_URL`, `JUDGE_MODEL`, taken from `VLLM_BASE_URL` and `MODEL_ID`). So `make curate`
needs the model server up.

`CORRECT_VERIFY=off` skips steps 3 and 4 and stores corrections with `verified = false`.
It exists so CI can check the database half without a model. Export takes verified rows
only.

## Where it runs

In the `pipeline` job image (`pipeline/Dockerfile`), behind the `pipeline` Compose profile,
so `docker compose up` never starts it. It connects as `curator`
(`pipeline/db/migrations/0004_curator_role.sql`), which can read traces and signals and
update `curation_status`, `selection_reasons` and `judge_score`. It cannot change a prompt
or a response, insert a trace, or delete one.

`pipeline/eval`, `pipeline/bank` and `pipeline/capture` stay standard library only and run
in the api image. Curation has dependencies, starting with psycopg, so it has its own.

## Checking it

```bash
scripts/check-curation.sh
```

Loads fixture traces into a migrated database, runs the real job, and asserts which rows
were selected and why. It empties `traces` and `failure_signals`, so it is for CI and
throwaway stacks only.
