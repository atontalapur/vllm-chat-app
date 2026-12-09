#!/bin/sh
# End-to-end check of the curation job against a real Postgres.
#
#   scripts/check-curation.sh
#
# Needs a migrated database (`docker compose up db-migrate`) that this script
# may write fixture rows into. It is for CI and throwaway local stacks: never
# point it at a database holding real traces.
#
# The selection logic is one SQL statement, so a mocked test would only check
# that the mock agrees with itself. This runs the statement.
set -eu

COMPOSE="${COMPOSE:-docker compose}"
admin() { $COMPOSE run --rm -T --entrypoint psql db-migrate -v ON_ERROR_STOP=1 -tAq "$@"; }
as_curator() {
  $COMPOSE run --rm -T --entrypoint psql -e PGPASSWORD="$CURATOR_DB_PASSWORD" db-migrate \
    "postgresql://curator@postgres:5432/traces" -v ON_ERROR_STOP=1 -tAq -c "$1"
}
job() { $COMPOSE --profile pipeline run --rm -T "$@" pipeline python -m pipeline.curate.select; }
field() { python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps(d$1, sort_keys=True))"; }
expect() {
  if [ "$2" != "$3" ]; then
    echo "FAIL $1: expected $3, got $2" >&2
    exit 1
  fi
  echo "ok   $1"
}

: "${CURATOR_DB_PASSWORD:?export CURATOR_DB_PASSWORD, the same value the stack was migrated with}"

# Build first, with the output thrown away. `compose run` builds a missing
# image itself and prints the build log to stdout, in front of the JSON the
# checks below parse.
$COMPOSE --profile pipeline build -q pipeline >/dev/null

admin <<'SQL'
TRUNCATE failure_signals, traces;
INSERT INTO traces (request_id, model, messages, response, mean_logprob, judge_score, curation_status, created_at) VALUES
  ('low-logprob', 'm', '[{"role":"user","content":"a"}]', 'r', -1.5, NULL, NULL, now()),
  ('confident',   'm', '[{"role":"user","content":"b"}]', 'r', -0.1, NULL, NULL, now()),
  ('thumbs',      'm', '[{"role":"user","content":"c"}]', 'r', -0.1, NULL, NULL, now()),
  ('both',        'm', '[{"role":"user","content":"d"}]', 'r', -2.0, NULL, NULL, now()),
  ('judged-low',  'm', '[{"role":"user","content":"e"}]', 'r', -0.1, 0.5,  NULL, now()),
  ('judged-full', 'm', '[{"role":"user","content":"f"}]', 'r', -0.1, 1.0,  NULL, now()),
  ('asked-first', 'm', '[{"role":"user","content":"g"}]', 'r', -0.1, NULL, NULL, now() - interval '60 seconds'),
  ('asked-again', 'm', '[{"role":"user","content":"g"}]', 'r', -0.1, NULL, NULL, now()),
  ('asked-early', 'm', '[{"role":"user","content":"h"}]', 'r', -0.1, NULL, NULL, now() - interval '1 hour'),
  ('asked-later', 'm', '[{"role":"user","content":"h"}]', 'r', -0.1, NULL, NULL, now()),
  ('cut-short',   'm', '[{"role":"user","content":"i"}]', 'r', -0.1, NULL, NULL, now()),
  ('no-logprob',  'm', '[{"role":"user","content":"j"}]', 'r', NULL, NULL, NULL, now()),
  ('already-out', 'm', '[{"role":"user","content":"k"}]', 'r', -3.0, NULL, 'exported', now());
INSERT INTO failure_signals (request_id, kind) VALUES
  ('thumbs', 'thumbs_down'), ('both', 'thumbs_down'),
  ('cut-short', 'truncated'), ('no-such-trace', 'thumbs_down');
SQL

picked() {
  admin -c "SELECT COALESCE(string_agg(request_id || '=' || array_to_string(selection_reasons, '+'), ' ' ORDER BY request_id), '')
            FROM traces WHERE curation_status = 'selected'"
}

out=$(job)
expect "first run examines every unprocessed trace" "$(echo "$out" | field "['examined']")" "12"
expect "first run funnel" "$(echo "$out" | field "['by_reason']")" \
  '{"low_judge_score": 1, "low_logprob": 2, "regenerated": 1, "thumbs_down": 2}'
expect "selected rows and reasons" "$(picked)" \
  "asked-first=regenerated both=low_logprob+thumbs_down judged-low=low_judge_score low-logprob=low_logprob thumbs=thumbs_down"
expect "a processed trace is left alone" \
  "$(admin -c "SELECT curation_status FROM traces WHERE request_id = 'already-out'")" "exported"

expect "second run selects nothing new" "$(job | field "['selected']")" "0"

out=$(job -e CURATE_SIGNALS=thumbs_down,truncated)
expect "a signal kind switched on is picked up later" "$(echo "$out" | field "['by_reason']")" '{"truncated": 1}'

admin -c "UPDATE traces SET curation_status = NULL, selection_reasons = NULL WHERE request_id <> 'already-out'"
out=$(job -e CURATE_MAX_MEAN_LOGPROB= -e CURATE_REGENERATE_WINDOW_S=0)
expect "empty thresholds switch their reasons off" "$(echo "$out" | field "['by_reason']")" \
  '{"low_judge_score": 1, "thumbs_down": 2}'

if job -e CURATE_SIGNALS=upstream_error >/dev/null 2>&1; then
  echo "FAIL an unselectable signal kind was accepted" >&2
  exit 1
fi
echo "ok   an unselectable signal kind is refused"

# The role: bookkeeping columns only.
as_curator "UPDATE traces SET judge_score = 0.25 WHERE request_id = 'confident'"
echo "ok   curator may write judge_score"
for forbidden in \
  "UPDATE traces SET response = 'rewritten' WHERE request_id = 'confident'" \
  "DELETE FROM traces WHERE request_id = 'confident'" \
  "INSERT INTO traces (request_id, model, messages, response) VALUES ('made-up', 'm', '[]', 'r')" \
  "DELETE FROM failure_signals"; do
  if as_curator "$forbidden" >/dev/null 2>&1; then
    echo "FAIL curator was allowed: $forbidden" >&2
    exit 1
  fi
done
echo "ok   curator cannot rewrite, delete or invent a trace"

admin -c "TRUNCATE failure_signals, traces"
echo "curation checks passed"
