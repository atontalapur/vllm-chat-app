-- Curation: a role for the job that turns traces into training data, and a
-- column recording why each trace was picked.
--
-- The curator is the first reader of conversations. It runs as a batch job
-- outside the serving path, never inside the api, so the rule from 0002 still
-- holds: nothing that answers a user can read a conversation back.

-- Why a trace was selected, as a set of short tags: 'low_logprob',
-- 'low_judge_score', 'regenerated', or a failure_signals kind such as
-- 'thumbs_down'. Null until the trace is selected. Kept on the row so the
-- funnel can be rebuilt from the table and a threshold change can be judged
-- by what it would have picked.
ALTER TABLE traces ADD COLUMN selection_reasons text[];

-- The password comes from CURATOR_DB_PASSWORD in .env, substituted by
-- migrate.sh, the same way as api_writer's.
CREATE ROLE curator LOGIN PASSWORD :'curator_db_password';

GRANT CONNECT ON DATABASE traces TO curator;
GRANT USAGE ON SCHEMA public TO curator;

-- Reads everything curation selects on.
GRANT SELECT ON TABLE traces, failure_signals TO curator;

-- Writes only its own bookkeeping, column by column. It cannot rewrite a
-- prompt or a response, insert a trace that never happened, or delete one:
-- a dataset has to be explainable from rows the serving path wrote.
GRANT UPDATE (curation_status, selection_reasons, judge_score) ON TABLE traces TO curator;
