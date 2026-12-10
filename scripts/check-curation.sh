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
run_job() {
  module="$1"
  shift
  # As the calling user, like `make curate`, so files a job writes to a
  # mounted directory can be read and removed by this script.
  $COMPOSE --profile pipeline run --rm -T --user "$(id -u):$(id -g)" "$@" pipeline \
    python -m "pipeline.curate.$module"
}
job() { run_job select "$@"; }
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
TRUNCATE corrections, failure_signals, traces;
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

# Quality filters (S3-4).
admin <<'SQL'
TRUNCATE corrections, failure_signals, traces;
INSERT INTO traces (request_id, model, messages, response, finish_reason, curation_status) VALUES
  ('sound',       'm', '[{"role":"user","content":"q"}]', 'an answer', 'stop',   'selected'),
  ('cut',         'm', '[{"role":"user","content":"q"}]', 'half an',   'length', 'selected'),
  ('dropped',     'm', '[{"role":"user","content":"q"}]', 'half',      NULL,     'selected'),
  ('blank',       'm', '[{"role":"user","content":"q"}]', '   ',       NULL,     'selected'),
  ('pasted',      'm', jsonb_build_array(jsonb_build_object('role','user','content', repeat('x', 5000))), 'ok', 'stop', 'selected'),
  ('cut-unpicked','m', '[{"role":"user","content":"q"}]', 'half an',   'length', NULL);
SQL
out=$(run_job quality)
expect "quality funnel" "$(echo "$out" | field "['by_reason']")" \
  '{"empty_response": 1, "no_finish_reason": 1, "prompt_too_long": 1, "truncated": 1}'
expect "quality keeps the sound trace" "$(echo "$out" | field "['kept']")" "1"
expect "rejected rows carry their reason" \
  "$(admin -c "SELECT string_agg(request_id || '=' || rejection_reason, ' ' ORDER BY request_id) FROM traces WHERE curation_status = 'rejected_quality'")" \
  "blank=empty_response cut=truncated dropped=no_finish_reason pasted=prompt_too_long"
expect "an unselected trace is not judged" \
  "$(admin -c "SELECT curation_status IS NULL FROM traces WHERE request_id = 'cut-unpicked'")" "t"
expect "a raised limit lets a long prompt through" \
  "$(admin -c "UPDATE traces SET curation_status = 'selected', rejection_reason = NULL WHERE request_id = 'pasted'" >/dev/null; run_job quality -e CURATE_MAX_PROMPT_CHARS=6000 | field "['rejected']")" "0"

# Near-duplicates (S3-2). The real embedding model, on the image's CPU.
dup_dir=$(mktemp -d)
chmod 777 "$dup_dir"
trap 'rm -rf "$dup_dir"' EXIT
mkdir -p "$dup_dir/holdout"
echo '{"id": "held-1", "prompt": "Who took the most wickets at the 2023 Cricket World Cup?", "gold": "g"}' \
  > "$dup_dir/holdout/failures-v1.jsonl"
admin <<'SQL'
TRUNCATE corrections, failure_signals, traces;
INSERT INTO traces (request_id, model, messages, response, finish_reason, curation_status, created_at) VALUES
  ('first',     'm', '[{"role":"user","content":"Who won the 1983 World Cup final?"}]', 'x', 'stop', 'selected', now() - interval '6 minutes'),
  ('reworded',  'm', '[{"role":"user","content":"hey, who won the 1983 World Cup final??"}]', 'x', 'stop', 'selected', now() - interval '5 minutes'),
  ('reordered', 'm', '[{"role":"user","content":"Which team won the final of the 1983 World Cup?"}]', 'x', 'stop', 'selected', now() - interval '4 minutes'),
  ('next-cup',  'm', '[{"role":"user","content":"Who won the 1987 World Cup final?"}]', 'x', 'stop', 'selected', now() - interval '3 minutes'),
  ('held',      'm', '[{"role":"user","content":"Who took the most wickets at the 2023 Cricket World Cup"}]', 'x', 'stop', 'selected', now() - interval '2 minutes'),
  ('unrelated', 'm', '[{"role":"user","content":"Where was the 2011 World Cup final played?"}]', 'x', 'stop', 'selected', now());
SQL
out=$(run_job dedupe -v "$dup_dir:/data")
expect "embeddings run on the cpu" "$(echo "$out" | field "['device']")" '"cpu"'
expect "dedupe funnel" "$(echo "$out" | field "['by_reason']")" '{"near_held_out": 1, "near_trace": 2}'
expect "rewordings collapse onto the oldest, another year does not" \
  "$(admin -c "SELECT string_agg(request_id || '=' || COALESCE(rejection_reason, 'kept'), ' ' ORDER BY request_id) FROM traces")" \
  "first=kept held=near_held_out:held-1 next-cup=kept reordered=near_trace:first reworded=near_trace:first unrelated=kept"
expect "a second run finds nothing more" "$(run_job dedupe -v "$dup_dir:/data" | field "['rejected']")" "0"

# Contamination (S3-3). wc-001 asks "Who won the 2011 Cricket World Cup final,
# and by what margin?". The planted trace asks it in other words.
# 'other-year' scores 0.947 against the eval set's 2022 T20 final question and
# is a different fact, so it must be kept.
admin <<'SQL'
TRUNCATE corrections, failure_signals, traces;
INSERT INTO traces (request_id, model, messages, response, finish_reason, curation_status, created_at) VALUES
  ('paraphrase', 'm', '[{"role":"user","content":"Which side lifted the 2011 Cricket World Cup, and how big was the win in the final?"}]', 'x', 'stop', 'selected', now() - interval '3 minutes'),
  ('other-year', 'm', '[{"role":"user","content":"Who won the 2021 T20 World Cup final, and by what margin?"}]', 'x', 'stop', 'selected', now() - interval '2 minutes'),
  ('clean',      'm', '[{"role":"user","content":"Who took the first hat-trick in a World Cup?"}]', 'x', 'stop', 'selected', now());
SQL
out=$(run_job contaminate -v "$dup_dir:/data")
expect "the paraphrase of an eval prompt is caught, by item" \
  "$(echo "$out" | field "['matches']['paraphrase']['eval_item']")" '"wc-001"'
expect "only the paraphrase is rejected" \
  "$(admin -c "SELECT string_agg(request_id || '=' || COALESCE(rejection_reason, 'kept'), ' ' ORDER BY request_id) FROM traces")" \
  "clean=kept other-year=kept paraphrase=near_eval:wc-001"
expect "its status says why" \
  "$(admin -c "SELECT curation_status FROM traces WHERE request_id = 'paraphrase'")" "rejected_contaminated"

# The audit: a dataset already on disk that holds an eval question.
audit_dir=$(mktemp -d)
chmod 777 "$audit_dir"
trap 'rm -rf "$dup_dir" "$audit_dir"' EXIT
python3 - "$audit_dir" <<'AUDIT'
import hashlib, json, pathlib, sys
d = pathlib.Path(sys.argv[1]) / "datasets" / "ds-20260101T000000Z-planted0"
d.mkdir(parents=True)
row = {"messages": [{"role": "user", "content": "By what margin was the 2011 Cricket World Cup final won, and which team won it?"},
                    {"role": "assistant", "content": "India, by 6 wickets."}],
       "meta": {"prompt_hash": "0" * 64, "request_id": "r", "item_id": None, "source": "bank"}}
raw = (json.dumps(row, sort_keys=True) + "\n").encode()
(d / "train.jsonl").write_bytes(raw)
(d / "manifest.json").write_text(json.dumps({"train_sha256": hashlib.sha256(raw).hexdigest()}))
AUDIT
if run_job contaminate -v "$audit_dir:/data" >/dev/null 2>&1; then
  echo "FAIL the audit passed a dataset that holds an eval question" >&2
  exit 1
fi
echo "ok   a dataset holding an eval question fails the audit"

# Corrections (S3-6). No model server here, so verification is off and the
# rows must come out unverified. The judged path is covered by unit tests
# with a stub judge.
admin <<'SQL'
TRUNCATE corrections, failure_signals, traces;
INSERT INTO traces (request_id, model, messages, response, curation_status) VALUES
  ('banked',      'm', '[{"role":"user","content":"Who was player of the match in the 1983 World Cup final?"}]', 'Kapil Dev.', 'selected'),
  ('banked-loud', 'm', '[{"role":"system","content":"Be brief."},{"role":"user","content":"  WHO WAS PLAYER OF THE MATCH in the 1983 world cup final? "}]', 'Kapil Dev.', 'selected'),
  ('unbanked',    'm', '[{"role":"user","content":"What is the capital of France?"}]', 'Lyon.', 'selected'),
  ('multi-turn',  'm', '[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},{"role":"user","content":"Who was player of the match in the 1983 World Cup final?"}]', 'Kapil Dev.', 'selected'),
  ('not-picked',  'm', '[{"role":"user","content":"Who was player of the match in the 1983 World Cup final?"}]', 'Mohinder Amarnath.', NULL);
SQL

out=$(run_job correct -e CORRECT_VERIFY=off)
expect "corrections funnel" \
  "$(echo "$out" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['pending'], d['corrected'], d['verified'], d['no_bank_match'])")" \
  "4 2 0 2"
expect "matched traces get the bank's gold, unverified" \
  "$(admin -c "SELECT string_agg(request_id || ':' || item_id || ':' || source || ':' || verified || ':' || (target LIKE 'Mohinder Amarnath%'), ' ' ORDER BY request_id) FROM corrections")" \
  "banked:wb-004-a:bank:false:true banked-loud:wb-004-a:bank:false:true"
expect "a second run corrects nothing twice" \
  "$(run_job correct -e CORRECT_VERIFY=off | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['pending'], d['corrected'])")" "2 0"

for forbidden in \
  "UPDATE corrections SET target = 'rewritten'" \
  "DELETE FROM corrections"; do
  if as_curator "$forbidden" >/dev/null 2>&1; then
    echo "FAIL curator was allowed: $forbidden" >&2
    exit 1
  fi
done
as_curator "UPDATE corrections SET verified = true WHERE request_id = 'banked'"
echo "ok   curator can verify a correction but not rewrite or delete one"

# Export (S3-5). Verified corrections are planted directly: there is no judge
# here to verify them. Files go to a throwaway directory, never ./data.
out_dir=$(mktemp -d)
chmod 777 "$out_dir"
trap 'rm -rf "$dup_dir" "$audit_dir" "$out_dir"' EXIT
admin <<'SQL'
TRUNCATE corrections, failure_signals, traces;
TRUNCATE promotions, gate_decisions, adapters, training_runs, datasets;
INSERT INTO traces (request_id, model, messages, response, finish_reason, curation_status, created_at) VALUES
  ('e1', 'm', '[{"role":"user","content":"Who was player of the match in the 1983 World Cup final?"}]', 'x', 'stop', 'selected', now() - interval '5 minutes'),
  ('e2', 'm', '[{"role":"user","content":"Who captained Pakistan to the 1992 World Cup title?"}]', 'x', 'stop', 'selected', now() - interval '4 minutes'),
  ('e3', 'm', '[{"role":"user","content":"who captained pakistan to the 1992 world cup title?"}]', 'x', 'stop', 'selected', now() - interval '3 minutes'),
  ('e4', 'm', '[{"role":"user","content":"Where was the 2023 Cricket World Cup final played?"}]', 'x', 'stop', 'selected', now() - interval '2 minutes'),
  ('e5', 'm', '[{"role":"user","content":"Which captain lifted the 1992 Cricket World Cup?"}]', 'x', 'stop', 'rejected_quality', now());
INSERT INTO corrections (request_id, target, source, item_id, verified) VALUES
  ('e1', 'Mohinder Amarnath. Write to fan@example.com.', 'bank', 'wb-004-a', true),
  ('e2', 'Imran Khan captained Pakistan.', 'bank', 'wb-009-a', true),
  ('e3', 'Imran Khan captained Pakistan.', 'bank', 'wb-009-a', true),
  ('e4', 'Unverified target.', 'bank', 'wb-034-a', false),
  ('e5', 'Imran Khan.', 'bank', 'wb-009-b', true);
SQL
out=$(run_job export -e HOLDOUT_FRACTION=0 -v "$out_dir:/data")
expect "export takes verified corrections of selected traces only" \
  "$(echo "$out" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['exportable'], d['new_train_examples'], d['skipped'], d['pii_scrubbed'])")" \
  "3 2 {'prompt_already_exported': 1} {'email': 1}"
dataset=$(echo "$out" | python3 -c "import json,sys; print(json.load(sys.stdin)['dataset'])")
expect "the dataset's recorded hash is the file's hash" \
  "$(python3 -c "import hashlib,json,sys; d='$out_dir/datasets/$dataset'; print(hashlib.sha256(open(d+'/train.jsonl','rb').read()).hexdigest() == json.load(open(d+'/manifest.json'))['train_sha256'])")" "True"
expect "the email is gone from the dataset" "$(grep -c 'fan@example.com' "$out_dir/datasets/$dataset/train.jsonl" || true)" "0"
expect "exported traces are marked, the others are not" \
  "$(admin -c "SELECT string_agg(request_id || '=' || curation_status, ' ' ORDER BY request_id) FROM traces")" \
  "e1=exported e2=exported e3=exported e4=selected e5=rejected_quality"
expect "the dataset is in the registry with its manifest's hash" \
  "$(admin -c "SELECT name || ' ' || examples || ' ' || train_sha256 FROM datasets")" \
  "$dataset 2 $(python3 -c "import json; print(json.load(open('$out_dir/datasets/$dataset/manifest.json'))['train_sha256'])")"
expect "a second export has nothing to do" \
  "$(run_job export -e HOLDOUT_FRACTION=0 -v "$out_dir:/data" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['exportable'], d['dataset'])")" "0 None"

# The planted overlap: a held-out file naming a prompt that is about to be
# exported for training. The job must exit non-zero and change nothing.
admin -c "UPDATE corrections SET verified = true WHERE request_id = 'e4'"
mkdir -p "$out_dir/holdout"
first_prompt=$(python3 -c "import json; print(json.loads(open('$out_dir/datasets/$dataset/train.jsonl').readline())['messages'][0]['content'])")
python3 -c "import json,sys; print(json.dumps({'id': 'planted', 'prompt': sys.argv[1], 'gold': 'g'}))" "$first_prompt" > "$out_dir/holdout/failures-v1.jsonl"
if run_job export -e HOLDOUT_FRACTION=0 -v "$out_dir:/data" >/dev/null 2>&1; then
  echo "FAIL export accepted a training set that overlaps the held-out set" >&2
  exit 1
fi
expect "a refused export writes no dataset and marks no trace" \
  "$(ls "$out_dir/datasets" | wc -l | tr -d ' ') $(admin -c "SELECT curation_status FROM traces WHERE request_id = 'e4'")" "1 selected"

# Run registry (S4-1). The constraints are the feature, so each one is tried
# as the batch role and has to be refused.
denied() {
  if as_curator "$2" >/dev/null 2>&1; then
    echo "FAIL $1" >&2
    exit 1
  fi
  echo "ok   $1"
}
hex=$(printf '%064d' 0)
denied "a registered dataset cannot be rewritten" "UPDATE datasets SET examples = 99"
denied "a registered dataset cannot be deleted" "DELETE FROM datasets"
denied "a run cannot name a dataset that is not registered" \
  "INSERT INTO training_runs (dataset, base_model, hyperparameters) VALUES ('ds-missing', 'm', '{}')"
run_id=$(as_curator "INSERT INTO training_runs (dataset, base_model, hyperparameters) VALUES ('$dataset', 'm', '{\"r\": 16}') RETURNING id")
denied "a run cannot finish without a finish time" \
  "UPDATE training_runs SET status = 'succeeded' WHERE id = $run_id"
denied "a run cannot be pointed at another dataset afterwards" \
  "UPDATE training_runs SET dataset = '$dataset' WHERE id = $run_id"
as_curator "UPDATE training_runs SET status = 'succeeded', finished_at = now(), wall_clock_s = 1.5 WHERE id = $run_id"
as_curator "INSERT INTO adapters (name, run_id, path, sha256) VALUES ('ad-1', $run_id, 'adapters/ad-1', '$hex')"
denied "one run cannot produce two adapters" \
  "INSERT INTO adapters (name, run_id, path, sha256) VALUES ('ad-2', $run_id, 'adapters/ad-2', '$hex')"
denied "a promotion needs a gate decision" \
  "INSERT INTO promotions (kind, adapter) VALUES ('promote', 'ad-1')"
gate_id=$(as_curator "INSERT INTO gate_decisions (adapter, decision, reason, heldout, regression) VALUES ('ad-1', 'promote', 'fixture', '{}', '{}') RETURNING id")
as_curator "INSERT INTO promotions (kind, adapter, gate_decision) VALUES ('promote', 'ad-1', $gate_id)"
as_curator "INSERT INTO promotions (kind, adapter, previous) VALUES ('rollback', NULL, 'ad-1')"
expect "the newest promotion row is what is served" \
  "$(as_curator "SELECT kind || ':' || coalesce(adapter, 'base') FROM promotions ORDER BY id DESC LIMIT 1")" \
  "rollback:base"
denied "a gate decision cannot be rewritten" "UPDATE gate_decisions SET decision = 'reject'"
denied "a promotion cannot be deleted" "DELETE FROM promotions"
# The api reads the registry (0008) to know what to serve. It writes nothing
# there and still reads no conversation.
expect "the api role can read what is served" \
  "$(admin -c "SELECT has_table_privilege('api_writer', 'promotions', 'SELECT')")" "t"
expect "the api role cannot write to the registry" \
  "$(admin -c "SELECT has_table_privilege('api_writer', 'promotions', 'INSERT') OR has_table_privilege('api_writer', 'gate_decisions', 'INSERT, UPDATE, DELETE')")" "f"
expect "the api role still cannot read traces" \
  "$(admin -c "SELECT has_table_privilege('api_writer', 'traces', 'SELECT')")" "f"

admin -c "TRUNCATE corrections, failure_signals, traces"
admin -c "TRUNCATE promotions, gate_decisions, adapters, training_runs, datasets"
echo "curation checks passed"
