# Closed-loop fine-tuning pipeline: delivery plan

Six one-week sprints plus a de-risking Sprint 0, sized for one person working part-time.
Built on top of the existing four-service stack (`docs/architecture.md`), not beside it.

## Ground rules

**Sprint length:** 1 week. **Capacity:** ~10-13 points, Fibonacci scale, where 1 point is
roughly a focused evening. The 2026-12-08 amendment goes over this, see its capacity note.

**Definition of Ready.** A story enters a sprint only when it has acceptance criteria that
can be checked without judgement calls, and any dependency on a spike is already resolved.

**Definition of Done.** Per story, all of:

- `uvx ruff check .` and `uvx ruff format --check .` clean
- `uv run mypy` clean on any touched service
- tests written and passing, upstream mocked (the CI pattern in `.github/workflows/ci.yml`)
- docs updated in the same commit when behaviour changes
- one story, one commit, one PR off a `feat/` branch. Never a bulk commit.

**Sprint review.** Demo the loop as it stands to yourself and write down what surprised you.
The threshold decisions in Sprint 6 are made out of those notes, not out of a textbook.

---

## Epics

| ID | Epic | Sprints |
|---|---|---|
| E1 | Signal capture in the serving path | 1 |
| E2 | Held-out eval harness | 2 |
| E3 | Curation pipeline | 3 |
| E4 | LoRA training and experiment tracking | 4 |
| E5 | Eval gate, promotion, rollback | 5 |
| E6 | Loop operation and threshold tuning | 6 |

---

## Sprint 0: spikes (3 days, timeboxed, no points)

Three assumptions the whole plan rests on. If any is wrong, the plan changes shape, so
prove them before committing story points to anything downstream. Spikes produce a written
finding in `docs/`, not production code.

**S0-1: runtime LoRA loading.** Confirm the vLLM version pinned in `.env.example`
(`v0.28.0-cu129`) supports `--enable-lora` plus runtime adapter loading, and confirm the
exact flag and endpoint names against current docs rather than memory.
*Done when:* an adapter loads into a running server and is servable under its own model
name, with the commands recorded.

**S0-2: GPU co-residency.** vLLM claims 0.90 of VRAM (`docker-compose.yml:37`). Measure
whether a 7B LoRA train can run alongside a shrunk vLLM, or whether serving must stop.
*Done when:* you know which, with a number. This decides whether the loop is continuous or
batched.

**S0-3: logprob shape.** Capture one streamed completion with `logprobs` enabled and record
the actual delta structure.
*Done when:* a sample chunk is saved and the confidence proxy formula is written down.

**Risk if skipped:** Sprint 1 and Sprint 5 both get rewritten mid-sprint.

---

## Sprint 1: signal capture — **1.1 to 1.4 delivered**

**Goal:** every chat request leaves a durable trace that can be joined to the operational
log, carrying a confidence proxy, without adding latency to the token path.

| ID | Story | Pts | State |
|---|---|---|---|
| 1.1 | Trace store service and schema | 3 | done, CFT-11 |
| 1.2 | Capture response text and logprobs in the stream | 5 | done, CFT-12 |
| 1.3 | Async trace writer | 3 | done, CFT-13 |
| 1.4 | Trace metrics exported to Prometheus | 2 | done, CFT-14 |

1.5 to 1.8 were added to this sprint by the 2026-12-08 amendment below.

Operator documentation: [docs/trace-store.md](trace-store.md).

**What the sprint changed about the plan.** Three things that were not on the board:

- The api image built its dependency list by hand, so adding a library to
  `pyproject.toml` never reached the container and failed only at runtime. It now
  installs from `pyproject.toml` + `uv.lock`. Any later story adding a dependency would
  have hit the same wall.
- An INSERT-only role cannot use `ON CONFLICT (col)`: naming a conflict target requires
  SELECT on that column. The untargeted form is what the writer runs. Worth knowing
  before S3-x writes back curation status under its own least-privilege role.
- A connection pool opening against an unreachable host ignored its own timeout and took
  5s. Bounded with libpq's `connect_timeout`, whose floor is 2s.

None of the three were visible to a mocked test; all three came from running the real
writer against a real Postgres. S4-x should budget for the same kind of gap.

**1.1** As an operator, I want a durable store for request/response traces, so failures can
be analysed after the fact.
*Acceptance:* Postgres service in `docker-compose.yml`, internal only, no `ports:` (matches
the security boundary in `docs/architecture.md`). Schema holds request_id, timestamp,
messages, response, model name, mean logprob, plus nullable judge_score and curation_status.
Schema is a checked-in migration, not hand-applied SQL.

**1.2** As the pipeline, I want the assistant response and its token logprobs recorded, so
low-confidence outputs can be found later.
*Acceptance:* `_build_payload` (`api/app/vllm_client.py:44`) requests logprobs behind a
config flag. `stream_chat` accumulates text and logprobs while still yielding each line at
line 122 unchanged. Test asserts the first chunk is yielded before any trace work happens.

**1.3** As a user, I want tracing to never slow down my chat, so the streaming experience is
unchanged.
*Acceptance:* trace writes happen after the stream closes, off the request path. A store
that is down or slow drops traces and increments a counter rather than failing or delaying
the request. Test covers the store-unavailable path.

**1.4** As an operator, I want trace volume and failures on the dashboard, so silent data
loss is visible.
*Acceptance:* `traces_written_total` and `trace_write_failures_total` counters, scraped by
the existing `api` job in `metrics/prometheus.yml`, with a Grafana panel.

**Sprint demo:** send ten messages through the UI, show ten rows joined to ten log lines by
`X-Request-ID`, show the latency panel is flat.

---

## Sprint 2: eval harness

**Goal:** a held-out set that nothing downstream may ever touch, and a runner that scores
any model name the server exposes.

| ID | Story | Pts |
|---|---|---|
| 2.1 | Author the held-out eval set | 5 |
| 2.2 | Judge rubric and judge client | 3 |
| 2.3 | Eval runner CLI | 3 |
| 2.4 | Record the base-model baseline | 2 |

**2.1** As the gate, I want a hand-built held-out set, so improvement can be measured
against something the training data has never seen.
*Acceptance:* 50 prompts in versioned JSONL under `pipeline/eval/`, in one narrow domain,
each with the qualities a good answer must have. Checked into git as data. This is written
by hand, not generated. Budget a full evening.

**2.2** As the gate, I want a rubric-based judge, so soft quality has a numeric score.
*Acceptance:* rubric is a versioned file. Judge scores are reproducible enough that
re-running the same set twice moves the mean by less than a documented tolerance.

**2.3** As an operator, I want to score any served model by name, so base and candidate use
the identical code path.
*Acceptance:* `pipeline/eval` CLI takes a model name and an eval set, writes per-prompt
scores. Same command works for base and adapter, no branching.

**2.4** As the gate, I want a recorded baseline, so every later comparison has a reference.
*Acceptance:* base model scored on the full set, results committed. This number appears in
the final resume metric.

**Sprint demo:** score the base model twice, show run-to-run variance. That variance is what
Sprint 5's significance bar has to clear.

---

## Sprint 3: curation

**Goal:** raw traces become a clean training set with a contamination check you actually
trust.

| ID | Story | Pts |
|---|---|---|
| 3.1 | Failure selection | 2 |
| 3.2 | Near-duplicate removal | 3 |
| 3.3 | Contamination check against the eval set | 5 |
| 3.4 | Quality filters | 2 |
| 3.5 | Curated export | 2 |

**3.1** *Acceptance:* a trace is selected when its judge score or its mean logprob is below
threshold, when it has a `failure_signals` row of a kind in `CURATE_SIGNALS` (thumbs-down,
upstream error or timeout), or when it was regenerated: the same conversation sent again
within `CURATE_REGENERATE_WINDOW_S`. Selection is a query, and the thresholds, kinds and
window live in config so Sprint 6 can tune them without a code change.

**3.2** *Acceptance:* sentence-transformers embeddings, cosine similarity above a threshold
collapses to one example. Runs on CPU in the worker, never on the GPU.

**3.3** *Acceptance:* no curated example exceeds the similarity threshold against any eval
prompt. The test suite includes a deliberately planted near-duplicate that the check must
catch, phrased differently enough that exact matching would miss it. This story is pointed
at 5 because the bug it prevents is invisible until your eval scores look too good.

**3.4** *Acceptance:* truncated responses, empty responses, and responses that hit
`max_tokens` are dropped, with counts logged per reason.

**3.5** *Acceptance:* curated examples export to JSONL with a content hash recorded, so a
training run can name exactly which dataset it consumed.

**Sprint demo:** run curation over accumulated traces, show the funnel counts at each stage.

---

## Sprint 4: train and track

**Goal:** one manual fine-tune cycle end to end, fully recorded. Automation comes later.

| ID | Story | Pts |
|---|---|---|
| 4.1 | Run registry in Postgres (was: MLflow service, see the amendment) | 2 |
| 4.2 | LoRA training entrypoint | 5 |
| 4.3 | GPU handoff | 3 |
| 4.4 | Run provenance logged | 2 |

**4.1** *Acceptance:* migration adds `datasets`, `adapters`, `training_runs`,
`gate_decisions` and `promotions` tables to the existing Postgres. No new service. Every
dataset and adapter also gets a `manifest.json` written beside it, carrying its own hash.

**4.2** *Acceptance:* PEFT/TRL LoRA train against the curated JSONL, producing an adapter in
a volume shared with the `vllm` service. Behind a Compose profile so a normal
`docker compose up` never starts it.

**4.3** *Acceptance:* a documented script implementing whichever answer Sprint 0's S0-2
produced. If serving must stop, the script stops it, trains, restarts, and waits for the
health gate. Failure mid-train leaves the serving stack recoverable.

**4.4** *Acceptance:* every run logs dataset hash, hyperparameters, base model, adapter
path, and wall-clock plus GPU cost to the run registry. A run with no dataset hash is a failed run.

**Sprint demo:** one adapter trained from real traces, its `training_runs` row on screen.

---

## Sprint 5: gate, promotion, rollback

**Goal:** the piece that makes this MLOps. Nothing ships on a raw number going up.

| ID | Story | Pts |
|---|---|---|
| 5.1 | Serve base and candidate side by side | 3 |
| 5.2 | Bootstrap comparison and promotion bar | 5 |
| 5.3 | Active adapter as runtime state | 3 |
| 5.4 | Promote and rollback commands | 3 |
| 5.5 | Gate panels in Grafana (absorbed by 5.7, see the amendment) | - |

**5.1** *Acceptance:* both models served concurrently under distinct names, scored by the
same Sprint 2 runner in one pass. No redeploy, no model swap during eval.

**5.2** *Acceptance:* bootstrap confidence interval on the score difference. Promotion
requires the interval to exclude zero at a documented level. The bar is config, and the
reasoning behind the chosen value is written down. A rejection logs why, with the interval.

**5.3** *Acceptance:* the api resolves the active adapter per request from shared state, not
from the import-time `settings` singleton (`api/app/config.py:39`), cached with a short TTL
so a promotion takes effect without a restart and without a DB round trip per message.
Test covers cache expiry and store-unavailable fallback to the last known good adapter.

**5.4** *Acceptance:* promote sets active adapter and records the transition. Rollback
restores the previous adapter. Both are single commands. Rollback is tested by actually
promoting a known-worse adapter and reverting.

**5.5** Absorbed by 5.7. *Was:* Grafana panels for eval score over time, promotion and rejection
history, and failure-signal rate.

**Sprint demo:** promote a winner, then deliberately promote a loser and watch the gate
refuse it. That refusal is the demo.

---

## Sprint 6: operate and tune

**Goal:** run the loop enough times that the thresholds stop being guesses.

| ID | Story | Pts |
|---|---|---|
| 6.1 | Prompt bank for synthetic traffic (absorbed by 1.8, see the amendment) | - |
| 6.2 | Capability-retention eval set (absorbed by 5.6, see the amendment) | - |
| 6.3 | Three full loop runs | 3 |
| 6.4 | Threshold tuning and metrics write-up | 3 |

**6.1** Absorbed by 1.8. *Was:* `scripts/loadtest.py` samples from a prompt bank instead of its single
hardcoded `PROMPT`, covering the target domain with a realistic failure rate.

**6.2** Absorbed by 5.6. *Was:* a second, broader eval set that the training data does not target, run
alongside the main gate. A candidate that wins the target set but regresses here is
rejected. This is the catastrophic-forgetting guard, and it is the classic way this project
fails, so it is pointed accordingly.

**6.3** *Acceptance:* three end-to-end cycles completed, each recorded in the run registry, at least
one of them rejected by the gate.

**6.4** *Acceptance:* thresholds adjusted based on observed results with the reasoning
recorded, and README updated with the captured metrics below.

---

## Amendment, 2026-12-08: closing the gaps to a runnable loop

The plan above was checked against a one-page brief for the finished project: six stages
(capture, curate, train, gate, serve, observe), one `make` target per stage, and a proof
on synthetic failures after each. Most of it was already planned. This section records
what the brief adds, what it changes, and the calls made where it was silent.

### Decisions

| Topic | Decision | Why |
|---|---|---|
| Failure signals | Thumbs-down, upstream error or timeout, regenerated prompt, low logprob, low judge score | The first three are new. A request that fails upstream writes no trace today, so the loop cannot see it. A regenerated prompt needs no new capture: curation derives it from two traces of the same conversation inside `CURATE_REGENERATE_WINDOW_S` (3.1) |
| JSON schema failures | Out | The chat path has no structured output to validate |
| Where signals live | `failure_signals` table in the existing Postgres, INSERT-only for the api role | Same store, same least-privilege rule as `traces` |
| Corrected targets | A `corrections` table with a named source per row. `bank`: the hand-checked gold answer of a prompt-bank item. `teacher`: a stronger model through a paid API, off by default | Training on the failed response teaches the failure. `bank` is free and covers the synthetic loop. `teacher` covers real traffic and costs money, so each run needs an explicit yes |
| Correction quality | A correction trains only if the judge passes it against the item's claims. A teacher answer with no claims to check is stored `unverified` and skipped | A wrong correction is worse than no example |
| PII | Regex scrub before export and before any teacher call: emails, phone numbers, card-like digit runs, IPs, key-shaped tokens. Counts logged per kind | Standard library, no model, runs on the box with no install |
| Frozen held-out set | Split by a hash of the normalised prompt, so a prompt lands on the same side in every run. The held-out manifest is append-only and export refuses an overlap | "Never enters training" has to be enforced by code, not by care |
| Near-duplicate removal | sentence-transformers on CPU, inside a `pipeline` job image behind a Compose profile | `pipeline/eval` stays standard library. Curation gets an image because embeddings need one |
| Run tracking | Tables in Postgres, plus a JSON manifest written next to every dataset and adapter. Replaces MLflow (S4-1) | MLflow is a new service. The registry needs five tables, not a server |
| Pipeline metrics | The api exports them, reading the registry as `api_writer`, which gains SELECT on the five registry tables and none on `traces`, `failure_signals` or `corrections` | Batch jobs cannot be scraped, and a Pushgateway is a new service. The api still cannot read a conversation back. A separate reader role was dropped: it would be a second password and a second connection pool for tables that hold nothing private |
| Training trigger | `make train` exits 0 with "below threshold" until `TRAIN_MIN_EXAMPLES` new examples are queued. A cron line is documented, no scheduler runs | Configurable threshold without an orchestrator |
| GPU sharing | Stop serving, train, restart. Unchanged | Measured in S0-2: co-residency runs out of memory with 50 MiB free |
| Gate | (a) failure-derived held-out set: bootstrap interval on the score difference excludes zero. (b) regression set: drop no larger than `GATE_REGRESSION_TOLERANCE`. `worldcup-v1` is scored and reported as a second target check under the same tolerance | (a) and (b) are the brief's two conditions. S6-2's retention set moves into Sprint 5 because the gate is not complete without it |
| Rollback | `make rollback` flips the active adapter to the previous promotion. Both stay loaded (`--max-loras=2`) | One command, no restart |
| Deleting data | Nothing in the pipeline deletes a dataset or an adapter | Versions are cheap. A deleted dataset makes a past number unreproducible |
| Rate limiting | `POST /feedback` gets a per-key limit (10 per second, burst 20, in process). `/chat/stream` has none today and is flagged, not changed. Outbound, the teacher client is paced at `TEACHER_MAX_RPS`, default 1 per second | New endpoints ship limited. The existing one is a separate decision. A paid API is paced so a large batch cannot trip its limits or run up the bill faster than it can be stopped |

### New and changed stories

| ID | Story | Pts | Stage |
|---|---|---|---|
| 1.5 | `failure_signals` table and api grant | 2 | Capture |
| 1.6 | Record upstream errors and timeouts as signals, with counters | 3 | Capture |
| 1.7 | `POST /feedback` thumbs-down, rate limited, with UI buttons | 3 | Capture |
| 1.8 | Makefile and `make capture`: inject synthetic failures from the prompt bank (absorbs 6.1) | 3 | Capture |
| 3.6 | Corrections: table, `bank` source, judge check | 5 | Curate |
| 3.7 | PII scrub | 2 | Curate |
| 3.8 | Frozen held-out split with overlap refusal | 3 | Curate |
| 3.9 | `teacher` correction source, behind a flag | 3 | Curate |
| 4.1 | Run registry in Postgres (replaces MLflow) | 2 | Train |
| 4.5 | Threshold trigger in `make train` | 2 | Train |
| 5.6 | Regression gate with tolerance (absorbs 6.2) | 5 | Gate |
| 5.7 | Pipeline metrics from the registry, and the loop dashboard | 3 | Observe |
| 6.5 | `make loop`, README architecture diagram, results from the recorded run | 3 | All |

Unchanged stories keep their numbers and acceptance criteria. 3.1 gains the three new
signals as selection inputs, and its acceptance above is updated. 5.5's panels move into
5.7. 5.5, 6.1 and 6.2 are retired and removed from `docs/jira/backlog.json`.

**Capacity.** The amendment adds 39 points and retires 9, which takes Sprint 1 to 24
points, Sprint 3 to 27, Sprint 4 to 14 and Sprint 5 to 22, against the 10 to 13 in the
ground rules. Sprint 6 drops to 9. The sprints are not re-cut. From here a sprint number
names a stage of the loop, and stories are worked in dependency order however long that
takes.

**1.5** *Acceptance:* migration `0003` creates `failure_signals (id, request_id, kind,
detail, created_at)` with `kind` checked against a fixed list. `api_writer` holds INSERT on
it and nothing else. CI asserts the grant the same way it does for `traces`.

**1.6** *Acceptance:* a 502, a mid-stream failure and a stream that ends on
`finish_reason: length` each write one signal row. `failure_signals_total{kind}` is exported
with every kind pre-declared at zero. The write is off the request path, same as traces.

**1.7** *Acceptance:* `POST /feedback {request_id, rating}` behind the API key writes a
`thumbs_down` signal for a down rating. An up rating is counted in a metric and not stored.
Requests over the limit get 429. The UI shows up and down buttons under each answer. A down
rating for an unknown `request_id` is stored anyway: the api cannot read `traces` to check,
and curation drops orphans.

**1.8** *Acceptance:* `pipeline/bank/worldcup-bank-v1.jsonl` holds prompts with gold answers
and claims in the eval item schema, none within the contamination threshold of
`worldcup-v1`. `make capture` replays the bank through the api and rates the answers the
judge fails. The Makefile has a `help` target listing every stage.

**3.6** *Acceptance:* `corrections (request_id, target, source, verified)` is filled from the
bank for every selected trace whose prompt matches a bank item. A gold answer that fails its
own claims under the judge is reported and skipped.

**3.7** *Acceptance:* the scrub runs on prompt and target before export. A test plants one
of each kind and asserts none survives. Per-kind counts appear in the funnel output.

**3.8** *Acceptance:* `HOLDOUT_FRACTION` of curated prompts go to
`data/holdout/failures-v1.jsonl`, chosen by hash. Re-running never moves a prompt between
sides. Export exits non-zero if a training example's prompt hash is in the manifest, and a
test plants one.

**3.9** *Acceptance:* `CORRECTION_SOURCE=teacher` calls the configured API for selected
traces with no bank match. The command prints the request count and an upper bound on tokens
and stops for confirmation unless `--yes` is passed. Off by default. Every prompt passes the
3.7 scrub before it leaves the box, and a test plants one of each kind and asserts none is in
the outbound body. Calls are paced at `TEACHER_MAX_RPS` (default 1 per second), and a 429 is
waited out by its `Retry-After`.

**4.5** *Acceptance:* `TRAIN_MIN_EXAMPLES` in `.env`. Below it, `make train` prints the
queued count and exits 0 without touching the GPU. `--force` overrides.

**5.6** *Acceptance:* a hand-checked general set under `pipeline/eval/` that the bank does
not target. The gate scores candidate and current adapter on both sets with the Sprint 2
runner, and on `worldcup-v1` as a second target check under the same tolerance. It writes
one `gate_decisions` row with the intervals and the reason. A candidate that wins (a) and
loses (b) is rejected, and a test covers it.

**5.7** *Acceptance:* gauges and counters for failure rate by kind, queued examples, training
runs by outcome, eval score per adapter, promotions and rollbacks. The api reads them as
`api_writer`, granted SELECT on the five registry tables and nothing else. A second
provisioned dashboard, `loop.json`, validated in CI like `vllm.json`.

**6.5** *Acceptance:* `make loop` runs every stage in order. The README carries the diagram,
setup steps, and numbers copied from one recorded run with the command beside each.

### What needs the box, and what does not

Capture, curation, the registry, the gate arithmetic, promote and rollback state, and the
dashboard are all built and proved on a laptop against the local overlay, with Ollama
standing in for vLLM. Training, real eval scores, runtime adapter loading and every README
number need the rented GPU. Those are batched into as few sessions as possible, each one
agreed before it starts. The S2-4 baseline is still unmeasured and goes in the first.

Turning on `--enable-lora` in `docker-compose.yml` changes the serving config and costs
about 900 MiB of KV cache (S0-1). It lands in the repo with S5-1 and is applied on the box
only with a yes.

---

## Metrics captured from day one

Recorded in the run registry per run, summarised in the README at the end:

- fine-tune cycles run end to end
- eval score delta, base model to best promoted adapter
- promotions the gate rejected, and why
- wall-clock from signal accumulation to a promote/reject decision
- GPU cost per cycle

---

## Backlog: explicitly out of v1

Deferred on purpose. Building these now is what kills the project before it ships.

- multiple base models
- full fine-tuning
- canary or percentage-based rollout
- human-in-the-loop review UI
- automatic rollback triggered by live metric regression (v1 rollback is manual)

---

## Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| Trainer and server cannot share the GPU | Loop becomes batched, not continuous | Sprint 0 S0-2 measures it before any code depends on the answer |
| Eval contamination via near-duplicates | Scores look good, model is not | Planted-duplicate test in 3.3, eval set never enters curation input |
| Catastrophic forgetting | Target set improves, general ability drops | Regression set in 5.6 gates alongside the main set |
| Trace writes slow the token path | Regression in the one thing the stack was built to do | Off-path writer in 1.3, latency panel checked at every sprint demo |
| Judge score variance swamps real improvement | Gate promotes noise | Sprint 2 measures run-to-run variance first, bar set above it |
| Too few failures to hit the training threshold | Loop never fires | Prompt bank in 1.8 tuned to produce a realistic failure rate |

---

## Tracking: Jira and GitHub

Jira owns the backlog, sprints, and story state. GitHub owns code, review, and CI. The
Jira issue key is the join between them.

**Source of truth.** `docs/jira/backlog.json` holds every epic, sprint, and story above,
with acceptance criteria. `scripts/jira_seed.py` pushes it into Jira and remembers created
keys in `docs/jira/.keys.json` (gitignored), so re-running after an edit creates only what
is missing. An edit to an entry that already has an issue reaches Jira only with `--update`,
which overwrites the issue's text and the sprint goals from the JSON. A removed entry keeps
its issue until it is closed by hand. `--dry-run` prints the plan, `--csv` produces an import file if you would rather
not hand the script a token.

**Project setup, done once by hand.** Create a Scrum project (not Kanban, sprints need a
scrum board), key `CFT`, and install the GitHub for Jira app so branches, commits, and PRs
carrying a key show up on the issue. Set sprint length to one week.

**Branch naming.** `<type>/CFT-<n>-<short-slug>`, e.g. `feat/CFT-12-capture-logprobs`.
The key in the branch name is what the Jira integration matches on.

**Commits.** Conventional Commits with the key in the scope line:

    feat(api): capture logprobs in stream [CFT-12]

**Pull requests.** Title `CFT-<n>: <summary>`. The template at
`.github/pull_request_template.md` asks for the story's acceptance criteria copied in with
how each was verified. Never push to `main`; CI must be green before merge.

**Story states.** To Do -> In Progress (branch pushed) -> In Review (PR open) -> Done (PR
merged). The GitHub integration moves the first two automatically once configured; Done is
set on merge.

**Sprint cadence.** Sprint starts Monday. Review and retro Sunday evening: demo the sprint
goal to yourself, write down what surprised you, then plan the next sprint from the
backlog. Points that slip roll forward, they are not re-estimated.
