# Curation

Turns traces into a training set. Built up one story at a time; this file lists what
exists.

```bash
make curate
```

| Step | Module | State |
|---|---|---|
| Select failed traces | `select.py` | done (S3-1) |
| Attach corrected targets | | S3-6 |
| Quality filters | | S3-4 |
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
