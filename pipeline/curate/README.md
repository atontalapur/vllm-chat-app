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
| Near-duplicate removal | `dedupe.py`, `embed.py` | done (S3-2) |
| Contamination check against the eval set | `contaminate.py` | done (S3-3) |
| PII scrub | `pii.py` | done (S3-7) |
| Held-out split | `split.py` | done (S3-8) |
| Export with a content hash | `export.py` | done (S3-5) |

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

## Near-duplicates

Runs after the quality filters and before corrections. A selected trace is dropped when its
prompt is almost the same text as an older selected trace (`near_trace`), a prompt in the
latest dataset (`near_exported`), or a prompt in the held-out set (`near_held_out`). The
last one protects the gate: a training prompt that lightly rewords a held-out prompt would
turn the held-out score into a memory test.

Two prompts are near-duplicates when either holds:

1. they are the same text once case, punctuation and spacing are removed
2. their embeddings have cosine similarity of at least `CURATE_DUPLICATE_SIMILARITY`
   (default 0.93) and they name the same numbers

Embeddings are `sentence-transformers/all-MiniLM-L6-v2`, pinned to a commit in `embed.py`,
baked into the image, and run on the CPU. The image installs CPU-only torch on x86 Linux and
its compose service reserves no GPU. `HF_HUB_OFFLINE=1` is set, so a run downloads nothing.

The numbers below were measured with that model on the prompt bank, and they are why the
rule has two parts and the threshold is where it is:

| Pair | Cosine |
|---|---|
| "Who won the 2021 T20 World Cup final, and by what margin?" and the same about 2022 | 0.947 |
| "Who won the 1983 World Cup final?" and "hey, who won the 1983 World Cup final??" | 0.961 |
| same, and "Which team won the final of the 1983 World Cup?" | 0.970 |
| same, without the question mark | 0.906 |
| closest two deliberately different phrasings of one bank fact | 0.928 |

The first row is two different facts scoring as high as a true repeat, so similarity alone
cannot decide and the numbers must match. The last row sets the floor: the held-out split
needs a fact to keep several phrasings, so the threshold sits just above it. The fourth row
is why rule 1 exists. Stripping punctuation before embedding was tried and made distinct
phrasings score higher (0.963) than real rewordings (0.912).

What this does not do: recognise a paraphrase. "Tell me the winner of the 1983 cricket world
cup" scores 0.772 against the first question and is kept as a separate example. That is
intended. It is a different way of asking, and the model should answer both.

The oldest trace of a group is kept. The rest get `curation_status = 'rejected_duplicate'`
and what they resembled in `rejection_reason`.

## Contamination

The gate trusts the eval set because the model has never trained on it. `contaminate.py`
rejects a selected trace whose prompt has cosine similarity of at least
`CURATE_CONTAMINATION_SIMILARITY` (default 0.80) to any prompt in `CURATE_EVAL_SETS`, unless
both prompts name numbers and share none. Same model as near-duplicate removal.

It is stricter than dedupe on purpose. Dedupe keeps paraphrases because a second way of
asking is a useful example. Here the paraphrase is the leak, and a wrongly kept trace costs
an eval score nobody can trust, where a wrongly rejected one costs a single example.

Measured against the eval prompt "Who won the 2011 Cricket World Cup final, and by what
margin?":

| Prompt | Cosine | Caught |
|---|---|---|
| By what margin was the 2011 Cricket World Cup final won, and which team won it? | 0.981 | yes |
| Tell me who won the Cricket World Cup final in 2011 and the margin of victory. | 0.942 | yes |
| Which side lifted the 2011 Cricket World Cup, and how big was the win in the final? | 0.845 | yes |
| The 2011 World Cup final: winner and margin? | 0.781 | no |
| India played Sri Lanka in the 2011 final. Who won and by how much? | 0.746 | no |

The third row shares a quarter of its words with the eval prompt, so the bank's word-overlap
check passes it. The last two are the limit: a paraphrase that far from the original wording
gets through.

The cost: 5 of the 162 bank prompts are within 0.80 of an eval prompt and can never be
trained on. Each asks a different fact about a match the eval set also asks about. They are
refused anyway, since a target about the same match can carry the eval answer in passing.

The job also audits the latest dataset on disk against the eval sets. That passes unless an
eval set gained items after examples were exported. When it fails the job exits 1 and names
the examples. Nothing is deleted. What happens to a contaminated dataset is a person's call.

Rejected traces get `curation_status = 'rejected_contaminated'` and
`rejection_reason = 'near_eval:<item id>'`.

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

## PII scrub

`pii.scrub(text)` replaces personal data with a placeholder and returns a count per kind.
Export runs it on every prompt and target. The trace in Postgres is not changed: the store
keeps what the user sent, and the dataset is the copy that leaves the box.

| Kind | Placeholder | Caught by |
|---|---|---|
| email | `[EMAIL]` | `local@domain.tld` shape |
| phone | `[PHONE]` | 10 to 15 digits written as a phone number: a leading `+`, or groups joined by spaces, dots, dashes or brackets |
| card | `[CARD]` | 13 to 19 digits that pass the Luhn check |
| ip | `[IP]` | IPv4 with every part 0-255, and IPv6 |
| key | `[KEY]` | known credential prefixes (`sk-`, `ghp_`, `AKIA`, `xoxb-`, `AIza`, `Bearer`), and any run of 32+ letters and digits containing both |

It does not catch names, street addresses or dates of birth. Those cannot be recognised by
shape, and this has to run on the box with no model and no install. Read the output as
scrubbed of the obvious, not as anonymous.

The number patterns are deliberately narrow, because the domain is made of numbers.
`pipeline/tests/test_pii.py` pins both directions: 21 planted secrets must go, and scores,
years, margins and every prompt and gold answer in the bank must come through unchanged.

## Held-out split

Some failures are set aside before training and stay set aside, so the gate can ask
whether a candidate fixes failures it never trained on. `split.py` decides which.

A prompt's side comes from a hash of its normalised text against `HOLDOUT_FRACTION`
(default 0.25). No random number and no state, so it is the same on every machine and in
every run. History outranks the hash, so changing the fraction cannot move a prompt:

1. a prompt already in the held-out manifest is held out, always
2. a prompt already exported for training stays in training, always
3. only a new prompt is decided by the hash

The manifest, `data/holdout/failures-v1.jsonl`, is opened for append and never rewritten.
Its items are in the eval-set schema, so `pipeline/eval/run.py --set` scores it directly. A
manifest that fails to parse stops the run: reading it as empty would release every
held-out prompt into training.

Export calls `refuse_overlap` on the final training set and writes nothing if a training
prompt is held out.

At the default fraction the current bank splits 37 held out to 125 trainable, and every
held-out prompt has another phrasing of its fact on the training side. That is the design:
the held-out score measures whether a correction carries over to new wording, not whether
the model learned facts it was never shown (`pipeline/bank/README.md`).

## Export

`export.py` takes every selected trace with a verified correction and writes two things
under `data/`:

```
data/
  holdout/failures-v1.jsonl            the frozen held-out set, append-only
  datasets/ds-20261209T120000Z-3fa9c1d2/
    train.jsonl                        one chat pair per line
    manifest.json                      hash, parent, counts, PII found
```

A training example is the scrubbed prompt and the corrected target:

```json
{"messages": [{"role": "user", "content": "Who was player of the match in the 1983 World Cup final?"},
              {"role": "assistant", "content": "Mohinder Amarnath was player of the match ..."}],
 "meta": {"prompt_hash": "...", "request_id": "...", "item_id": "wb-004-a", "source": "bank"}}
```

**Cumulative.** Each dataset holds every training example so far: its parent's examples plus
the new ones. Adapters are trained from the base model each time, so the trainer wants the
whole set. `new_examples` in the manifest is what the training trigger reads (S4-5). A run
with nothing new for training writes no dataset.

**Never changed.** The directory name ends in the first 8 characters of
`sha256(train.jsonl)`, and the manifest holds the full hash. Export refuses to build on a
parent whose file no longer matches its recorded hash. Nothing deletes or overwrites a
dataset.

**Refuses an overlap.** The check runs before anything is written. If a training prompt is
in the held-out set the job exits 1, with no file written and no trace marked.

Exported traces get `curation_status = 'exported'`. A second trace of a prompt that is
already on disk is marked too and counted under `skipped.prompt_already_exported`.

`data/` is gitignored. A dataset is identified by its name and hash, not by a commit.

**Registered.** Each dataset also gets a row in the `datasets` table, written in the same
transaction that marks the traces. A training run can only name a dataset that has a row.
The files stay the source of truth: a dataset whose run died before the database step is
registered by the next export. See [the run registry](../../docs/run-registry.md).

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
