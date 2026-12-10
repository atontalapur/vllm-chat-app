# Run registry

What was trained on what, what the gate decided, and what is being served. Five tables in
the Postgres that already holds the traces (`pipeline/db/migrations/0007_run_registry.sql`).
No tracking server.

| Table | One row per | Written by |
|---|---|---|
| `datasets` | exported dataset directory | `make curate` (export) |
| `training_runs` | attempt to train | `make train` |
| `adapters` | adapter a successful run produced | `make train` |
| `gate_decisions` | gate run, with the scores it decided from | `make gate` |
| `promotions` | change to what is served | the serve step, `make rollback` |

Every table has a writer.

## What the schema refuses

The constraints do the work a reviewer would otherwise do by hand.

- A training run names a registered dataset, or it cannot be recorded.
- A run is `running` with no finish time, or finished with one. Nothing in between.
- One run produces at most one adapter.
- A promotion names the gate decision that allowed it. A rollback names none.
- The batch role can add rows and close a run it started. It cannot update or delete
  anything else, so a result cannot be edited after the fact.

`scripts/check-curation.sh` tries each of these as the batch role and fails if one is
allowed. It runs in CI.

## What is served

The newest `promotions` row. Its `adapter` is what vLLM serves; null means the base model.

```sql
SELECT kind, coalesce(adapter, 'base model') AS serving, created_at
FROM promotions ORDER BY id DESC LIMIT 1;
```

## Lineage of an adapter

```sql
SELECT a.name, a.sha256, r.base_model, r.hyperparameters, r.wall_clock_s,
       d.name AS dataset, d.train_sha256, d.examples, d.holdout_sha256
FROM adapters a
JOIN training_runs r ON r.id = a.run_id
JOIN datasets d ON d.name = r.dataset
WHERE a.name = '<adapter>';
```

## Roles

All batch jobs connect as `curator`, the role curation already uses. A separate role per
job would mean another password to set, for jobs that run from one Makefile on one box.
The api role (`api_writer`) can read these tables (migration 0008): it needs the newest
`promotions` row to know what to serve. It cannot write to them, and it still cannot read
`traces`. The plan called for a separate reader role. One role is used instead, because a
second would mean a second password for tables that hold nothing private.

## Files and rows

The files under `data/` are the source of truth for a dataset or an adapter. Each carries
its own hash. The registry indexes them and holds what is not a file: runs, decisions and
what is served. Nothing in the pipeline deletes a dataset, an adapter or a registry row.
