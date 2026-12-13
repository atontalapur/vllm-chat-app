-- The api may read the run registry, and still nothing else.
--
-- It needs the newest `promotions` row to know which adapter to serve, and
-- the other four tables to export the loop's metrics. All five hold names,
-- hashes, scores and times. No conversation text.
--
-- The api's role stays unable to read `traces`, `failure_signals` or
-- `corrections`, and unable to write to the registry: a bug in the serving
-- path cannot promote an adapter or rewrite a gate decision.
--
-- Granted to the existing role, not a new reader role. A second role would
-- be a second password and a second connection pool in the api, to separate
-- two kinds of read access to tables that hold nothing private.
GRANT SELECT ON TABLE datasets, training_runs, adapters, gate_decisions, promotions
    TO api_writer;
