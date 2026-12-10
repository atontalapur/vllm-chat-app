-- The run registry: what was trained on what, what the gate said, and what
-- is being served. Five tables in the database that already exists, in place
-- of a tracking server.
--
-- Rows are history. The batch role may add them and may finish a training
-- run it started; it may not rewrite or delete anything else. A number in
-- the README has to be traceable to rows nobody could have edited afterwards.
--
-- No conversation text lives here, only names, hashes, scores and times.

-- One row per exported dataset directory (data/datasets/<name>).
CREATE TABLE datasets (
    name           text PRIMARY KEY,
    train_sha256   text NOT NULL UNIQUE CHECK (train_sha256 ~ '^[0-9a-f]{64}$'),
    parent         text REFERENCES datasets (name),
    examples       integer NOT NULL CHECK (examples > 0),
    new_examples   integer NOT NULL CHECK (new_examples >= 0),
    holdout_items  integer NOT NULL CHECK (holdout_items >= 0),
    holdout_sha256 text,
    created_at     timestamptz NOT NULL
);

-- One row per attempt to train. `dataset` is NOT NULL with a foreign key, so
-- a run that cannot name a registered dataset cannot be recorded at all.
CREATE TABLE training_runs (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset         text NOT NULL REFERENCES datasets (name),
    base_model      text NOT NULL,
    hyperparameters jsonb NOT NULL,
    status          text NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'succeeded', 'failed')),
    started_at      timestamptz NOT NULL DEFAULT now(),
    finished_at     timestamptz,
    wall_clock_s    double precision,
    gpu_cost_usd    double precision,
    error           text,
    -- A finished run says when it finished; a running one does not.
    CHECK ((status = 'running') = (finished_at IS NULL))
);

-- One row per adapter a successful run produced (data/adapters/<name>).
CREATE TABLE adapters (
    name       text PRIMARY KEY,
    run_id     bigint NOT NULL UNIQUE REFERENCES training_runs (id),
    path       text NOT NULL,
    sha256     text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One row per gate run. `baseline` is the adapter the candidate was compared
-- with, null when that was the bare base model. The jsonb columns hold the
-- scores and intervals the decision was made from.
CREATE TABLE gate_decisions (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    adapter    text NOT NULL REFERENCES adapters (name),
    baseline   text REFERENCES adapters (name),
    decision   text NOT NULL CHECK (decision IN ('promote', 'reject')),
    reason     text NOT NULL,
    heldout    jsonb NOT NULL,
    regression jsonb NOT NULL,
    target     jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One row each time what is served changes. The newest row is what is
-- served: `adapter`, or the base model when it is null. A promotion has to
-- name the gate decision that allowed it. A rollback names none.
CREATE TABLE promotions (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    kind          text NOT NULL CHECK (kind IN ('promote', 'rollback')),
    adapter       text REFERENCES adapters (name),
    previous      text REFERENCES adapters (name),
    gate_decision bigint REFERENCES gate_decisions (id),
    created_at    timestamptz NOT NULL DEFAULT now(),
    CHECK (kind <> 'promote' OR (adapter IS NOT NULL AND gate_decision IS NOT NULL))
);

-- The batch jobs all connect as curator (0004). A second batch role would
-- mean a third password for one operator to set, to separate jobs that run
-- from the same Makefile on the same box.
GRANT SELECT, INSERT ON TABLE datasets, training_runs, adapters, gate_decisions, promotions
    TO curator;

-- The one permitted rewrite: closing a run.
GRANT UPDATE (status, finished_at, wall_clock_s, gpu_cost_usd, error)
    ON TABLE training_runs TO curator;
