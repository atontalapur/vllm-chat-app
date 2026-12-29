# Measurements

Every quantitative claim this project makes, where it came from, and what to do
about it. One place, so a number never has to be re-derived or taken on trust.

**Last audited:** 2026-12-28, against commit `0333bf7`: sections 2, 3, 5, 6 and 8.
Sections 1, 4 and 7 were last audited in full on 2026-09-21, against `8e6d88a`.

---

## How to read this

Two labels, and the distinction is the whole point of the document.

**SPEC** describes vLLM, Qwen2.5-7B-Instruct, or an RTX 3090. Anyone who runs
this compose file gets the same number. It says nothing about the work done
here. Useful for capacity planning, worthless as evidence of contribution.

**CONTRIBUTION** measures a difference a decision made, against a stated
baseline. "X is fast" is not a contribution number. "X went from A to B because
of this change" is.

Then two rules that keep the table honest:

1. **Every number carries a source**: a `file:line`, a command with its output,
   or a commit hash. No exceptions.
2. **A number with no source is written UNMEASURED**, never estimated, rounded,
   or carried over from memory. Two claims in this repo survived for weeks
   because nobody could tell the difference between "measured once" and
   "sounds about right" — see [Corrections needed](#corrections-needed).

Line numbers drift. Spot-check a citation before quoting it. Newer entries cite a
section or a file under `data/` instead. `data/` is git-ignored, so those files are on the
laptop only.

---

## 1. SPEC: what the hardware and the model do

None of these belong on a résumé. All of them are the right inputs for
"can this box run that model?"

| Metric | Value | Source |
|---|---|---|
| Cold start, container up to serving | 3 min 16 s | `README.md:43` |
| Weight download | 117 s for 14.19 GiB | `README.md:44` |
| Model load into VRAM | 14.29 GiB, 123 s | `README.md:45` |
| `torch.compile` | 20.2 s | `README.md:46` |
| KV cache after weights | 5.79 GiB, 108,384 tokens | `README.md:47` |
| Theoretical concurrency at 8k context | 13.23 sequences | `README.md:48` |
| Serving footprint, default settings | 21,023 MiB | `docs/spikes/s0-2-gpu-coresidency.md:113` |
| Serving footprint, shrunk (1 seq, 2048 ctx, 0.72) | 16,675 MiB | `docs/spikes/s0-2-gpu-coresidency.md:114` |
| QLoRA one step, peak, serving stopped | 13.2 GB (loaded 5.9) | `docs/spikes/s0-2-gpu-coresidency.md:115` |
| Shrunk serving + QLoRA co-resident | OOM, 7.1 GB trainer alloc, 50 MiB free | `docs/spikes/s0-2-gpu-coresidency.md:116` |
| One training step, fwd+bwd, seq 1024 | 1.0 s | `docs/spikes/s0-2-gpu-coresidency.md:133` |
| Stack recovery with cached weights | ~60 s | `docs/spikes/s0-2-gpu-coresidency.md:131` |
| LoRA support (`--enable-lora --max-loras=2`) | costs ~900 MiB of KV cache | `docs/spikes/s0-1-runtime-lora.md:129-130` |
| Adapter load VRAM delta, 40 MB adapter | 0 MiB measurable | `docs/spikes/s0-1-runtime-lora.md:127` |
| Community RTX 3090 rate | $0.10-0.15/hr | `docs/gpu-box-runbook.md:26` (vendor price) |

**What to do with these.** Three of them are load-bearing decisions already
made, and they are the reason to keep the table:

- The OOM row killed co-residency. The training loop is stop-train-restart,
  and the ~60 s recovery is a real cost charged to every cycle (S6-4).
- 13.2 GB QLoRA peak against a 16,675 MiB shrunk server on a 24,576 MiB card is
  the arithmetic. A 48 GB card changes the answer; nothing else does.
- LoRA support costing ~900 MiB of KV cache is the price of Sprint 5's runtime
  adapter swapping, payable before any adapter exists.

---

## 2. CONTRIBUTION: measured, with a baseline

The short list. Each one contrasts a before against an after.

| Metric | Before | After | Source |
|---|---|---|---|
| Trace-store startup against an unreachable DB | 5.06 s | 2.01 s | commit `147e8f4`; `PoolTimeout after 5.06s` / `after 2.01s` |
| Trace metric families on `/metrics` before any failure | 2 of 4 | 4 of 4 (7 series) | commit `c45b0e9`; live container `/metrics` grep |
| Local verification cycle, warm | — | 4.58 s | `bench/results/local-verify-20260921T225423Z.json` |
| Local verification cycle, cold caches | — | 19.14 s | same file, cycle 1 |

**The two pool and metrics numbers are the strongest evidence in the repo**,
and both came from running real infrastructure rather than mocks. Each is a
bug that mocked tests reported as passing.

**The verification-cycle numbers need their caveat attached or they overclaim.**
There is no historical GPU-CI baseline here: all five CI jobs have always run on
`ubuntu-latest` (`.github/workflows/ci.yml`). So no "CI got faster" claim
exists. The defensible reading is the iteration floor, and it must name the
other side: locally, feedback costs 4.58 s and no GPU; on the box, nothing can
be verified until vLLM is serving, observed once at 3 min 16 s. Those are not
the same operation. The script records this framing in its own output under
`comparison.honest_framing`, so it travels with the data.

**Do not quote the mean.** The run reports `cycle_wall_s_mean: 9.77`, which
averages one cold cycle (19.14 s) with two warm ones (5.61 s, 4.58 s) and
describes nothing that happens in practice. Use 4.58 s for iteration speed,
19.14 s for a fresh clone. Re-run with `--warmup 1` to make the summary mean
usable.

### The fine-tuning loop

Three runs on a rented RTX 3090, Qwen2.5-7B-Instruct, 2026-12-14 and 2026-12-23. Before is
the base model, after is the adapter. The scores are the `rubric-v2` ones, from the fixed
judge. Source: `data/rescored-v2-gpu-20261225/*/decision-rescored.json`, and README,
"Results".

| Held-out score | Items | Before | After | Difference, 95% interval | Better / worse |
|---|---|---|---|---|---|
| Run 1 | 32 | 0.102 | 0.273 | +0.172, +0.063 to +0.289 | 8 / 0 |
| Run 2 | 100 | 0.150 | 0.380 | +0.230, +0.148 to +0.315 | 36 / 5 |
| **Run 3, the promoted adapter** | 100 | 0.150 | 0.310 | +0.160, +0.083 to +0.240 | 30 / 7 |

The regression set (30 items) did not move in any run. The target set, facts never trained
on, fell by 0.014, 0.034 and 0.024. Each interval includes zero.

The gate decided on the old judge's scores, and those decisions stand in the registry: run 1
rejected, run 2 rejected, run 3 promoted at 0.198 to 0.325 (+0.128, +0.043 to +0.212).

**What must be said with these numbers:**

- Held out means new phrasings of facts the adapter trained on. It does not show the model
  learned facts it was not taught. The target set tests that, and it did not improve.
- The failures come from a scripted user and a hand-written prompt bank, not real users.
- The judge is the base model.
- Runs 2 and 3 were scored on the same 100 prompts.
- The promoted adapter has served no user traffic.

| Metric | Before | After | Source |
|---|---|---|---|
| Claims the judge credited, 509 distinct answers | 146 | 46 of them withdrawn (32%), 5 others added | Script below |
| Gate decisions under the fixed judge, same answers | reject, reject, promote | promote, promote, promote | `decision.json` against `decision-rescored.json` |
| Changing the served model | ~60 s, full stack restart with cached weights | 3.7 to 3.8 s, no restart | `docs/spikes/s0-2-gpu-coresidency.md`, "Recovery"; `data/gpu-run-20261214/exercise*.log` |

- **Judge.** `rubric-v1` showed the judge the reference answer, and it credited answers with
  facts from it. `rubric-v2` hides the reference and checks each quote in code. All 956 saved
  scores were judged again. The 509 are the distinct held-out and target answers. Not every
  withdrawn claim was checked by hand. The new judge is slightly strict: it gave full marks to
  204 of 209 reference answers.
- **Changing the model.** The two times come from different boxes, and the 60 s covers the
  whole stack. The swaps used a gate decision inserted by hand. Run 3's real promotion was not
  timed.

```python
# Prints: 509 146 46 5 (answers, credited by v1, withdrawn by v2, added by v2)
import glob, json
from pathlib import Path

seen, credited, withdrawn, added = set(), 0, 0, 0
for new in glob.glob("data/rescored-v2-gpu-20261225/ad-*/*-*.json"):
    p = Path(new)
    if not p.name.startswith(("heldout", "target")):
        continue
    old = glob.glob(f"data/gpu-run-*/gate/{p.parent.name}/{p.name}")[0]
    for a, b in zip(*(json.load(open(f))["items"] for f in (old, new))):
        assert (a["id"], a["response"]) == (b["id"], b["response"])
        if (a["id"], a["response"]) in seen:
            continue
        seen.add((a["id"], a["response"]))
        for x, y in zip(a["must_state"], b["must_state"]):
            credited += x["stated"]
            withdrawn += x["stated"] and not y["stated"]
            added += y["stated"] and not x["stated"]
print(len(seen), credited, withdrawn, added)
```

Facts about the runs, with no baseline. Source: each adapter's `manifest.json`, and the
`handoff` line in the loop logs.

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Training examples | 106 | 313 | 313 |
| Steps | 81 | 474 | 474 |
| Training time | 80.4 s | 517.0 s | 456.7 s |
| Training cost | $0.0056 (by hand) | $0.0327 | $0.0289 |
| Peak training memory | 8.70 GB | 8.73 GB | 8.73 GB |
| Time without serving | 187 s | not comparable | 570 s |

The cost covers training only. The box for runs 2 and 3 cost about $5.40, and about $4.20 of
that was idle time (`docs/loop-runs.md`, "What happened").

---

## 3. Counts: real, but weak

Volume of work, not outcomes. Fine in a project description, thin as a bullet.
All verified by command on 2026-12-28.

| Metric | 2026-09-21 | Now | Command |
|---|---|---|---|
| Tests, total | 84 | **551** | `make test`: 128 api, 13 ui, 410 pipeline |
| Statement coverage, api | not measured | 95% | `cd api && uv run --with pytest-cov pytest --cov=app` |
| Statement coverage, pipeline | not measured | 82% without the test files | `pytest --cov=pipeline`, then `coverage report --omit='*/tests/*'` |
| mypy strict, api | 10 files | clean, 14 files | `make lint` |
| ruff lint + format | 29 files | clean, 95 files | `make lint` |
| Target eval set | 52 items | 155 items | `wc -l pipeline/eval/worldcup-v2.jsonl` |
| Regression eval set | none | 30 items | `wc -l pipeline/eval/general-v2.jsonl` |
| Prompt bank | none | 217 facts, 1,085 prompts | `pipeline/bank/README.md` |
| CI jobs, none needing a GPU | 5 | 6 | `.github/workflows/ci.yml` |
| Compose services | 7 | 9 | `docker-compose.yml` |
| DB migrations | 2 | 8 | `ls pipeline/db/migrations/` |
| Custom Prometheus metrics | not counted | 21 | `api/app/metrics.py` |

The pipeline coverage run had one failure, `test_ctrl_c_cancels_the_stop`, because it ran in
a background shell. `make test` in the foreground passed all 551. UI coverage was not measured.

**What to do with these.** Use 551 as a fact about test discipline, not as an
achievement, and always cite the command rather than a doc — the doc version of
this number has gone stale twice.

---

## 4. Chosen constants: decisions without measured alternatives

Every one of these was picked deliberately, and not one was compared against
the alternative. That is what separates them from section 2.

| Constant | Value | Source |
|---|---|---|
| vLLM batch cap | 4 sequences | `docker-compose.yml:29` |
| Max model length | 8192 (below the 32k default) | `docker-compose.yml:35` |
| GPU memory utilisation | 0.90 (vLLM's own default, so SPEC) | `docker-compose.yml:36` |
| Load-test concurrency | 12 | `scripts/loadtest.py:94` |
| Load-test requests / max-tokens | 60 / 200 | `scripts/loadtest.py:97-98` |
| Upstream connect timeout | 10.0 s | `api/app/config.py:30` |
| Max conversation characters | 48,000 | `api/app/config.py:60` |
| Trace queue size | 500 | `api/app/config.py:49` |
| Trace write timeout | 5.0 s | `api/app/config.py:54` |
| Prometheus scrape interval | 5 s (default is 15 s) | `metrics/prometheus.yml` |

**What to do with these.** "I set the batch cap to 4" is only interesting with
what 8 or 16 did beside it. `bench/bench_stream.py` can produce exactly that
comparison for the cap and the queue size, and doing so would convert the two
most interesting rows here into section 2 entries.

---

## 5. UNMEASURED: claimed or implied, with no artifact

| Claim | Where it appears | What is missing |
|---|---|---|
| Throughput "holds roughly flat" through a burst | `docs/commands.md` burst table | No captured run. Prose only |
| `waiting` climbs to ~8 during the burst | same | Same |
| Gateway latency overhead | nowhere measured | Nothing compares direct vLLM to through-gateway |
| Naive HF transformers baseline | does not exist | No baseline implementation in the repo |
| Dev iterations saved by the GPU-free path | nowhere | No before/after; no GPU CI ever existed |
| Actual GPU session cost | `README.md:643` | About $5.40 for runs 2 and 3, worked out from hours and rate. No invoice |
| Base-model score on `worldcup-v2`, real judge | `docs/loop-runs.md`, "Before run 4" | Only a provisional laptop score of 0.389. Run 4's gate will measure it |
| Run-to-run eval drift under `rubric-v2` | `pipeline/eval/rubric-v2.md` tolerance table | Three identical runs. Under v1, all 82 target and regression answers and scores were the same in three runs |
| Effect of the promoted adapter on thumbs-down rate | README, "Results" | The box was destroyed before the adapter served any traffic |
| Run 4 | `docs/loop-runs.md`, "Before run 4" | Not run yet |
| Tokens/sec from this project's own tooling | — | `scripts/loadtest.py` records TTFT and wall-clock only and never counts a token (`Results`, `scripts/loadtest.py:39`) |

Measured since the last audit: the base model scores 0.082 on `worldcup-v1` under `rubric-v2`
(0.125 under v1).

---

## 6. Corrections needed

These numbers in the repo are wrong or unsupportable. This document does not fix them.
All of them were still there on 2026-12-28.

**`README.md:550` says "36 tests, 29 for the api layer and 7 for the UI" and "Five CI jobs".**
The real counts are 551 and 6. This line keeps going stale, which is an argument for
citing the command instead of restating the number.

**`README.md:50` says "~200 tok/s".** Unsourceable. No log, commit body, or
dashboard export contains it, and the project's own load generator has never
counted a token, so the tooling here could not have produced it. It was most
likely read off a Grafana panel by eye. It is also SPEC, so it should be cut
rather than re-measured — unless it is re-measured *as a comparison*, which is
what `bench/bench_hf_baseline.py` exists for.

**Cost claims disagree by 2x.** `README.md:643` says a session costs "well
under two dollars"; `docs/gpu-box-runbook.md:27` says "well under a dollar".
Both derive from the vendor rate at `docs/gpu-box-runbook.md:26`, so both are
SPEC. Pick one, or replace both with an actual receipt.

**`bench/README.md` cites `README.md:44`** for the 3 min 16 s cold start, in four places. The
line is `README.md:43`. It also cites `README.md:393` for the session cost, now `README.md:643`.

---

## 7. What to measure next, and what it unlocks

Ordered by value per GPU-minute. Full commands in
[`bench/README.md`](../bench/README.md).

| # | Measurement | Unlocks | Needs |
|---|---|---|---|
| 1 | Stack vs naive sequential HF serving, same 12-request workload | The one headline CONTRIBUTION number this project lacks: throughput and p95 latency against the obvious alternative | GPU box |
| 2 | Gateway overhead, direct vLLM vs through the gateway | The measured price of auth, validation, logging, and trace capture. Honest either way | GPU box |
| 3 | Local verification cycle | Done: 4.58 s warm, 19.14 s cold | Free, this laptop |
| 4 | Batch cap 4 vs 8 vs 16, same workload | Converts a chosen constant into a measured decision | GPU box, same session as 1 and 2 |

Measurement 1 is the gap worth closing. Everything else in this repo describes
a stack that works; nothing yet says it works *better than what you would have
written first*, which is the claim an interviewer actually probes.

**Batch these into one GPU session.** The box bills by the minute and the cold
start is 3 min 16 s, so the marginal cost of adding measurements 2 and 4 to a
session opened for measurement 1 is small. A box opened for benchmarks should
also carry the still-outstanding live check: Sprint 1's logprob parsing has
never seen real vLLM chunks, only the S0-3 capture and mocked tests.

**Before any `docker compose up` on a fresh box**, set `API_DB_PASSWORD` in
`.env` (`openssl rand -hex 16`, keep it hex — it goes into a connection URL).
Without it `db-migrate` refuses to run and `api` never starts.

---

## 8. Résumé bullets available today

Updated 2026-12-28. Each one is backed by section 2 or 3. Strongest first.

**1. The result.** For ML roles.

> Built a closed-loop QLoRA pipeline for a self-hosted Qwen2.5-7B that raised its mean score on
> 100 held-out rephrased questions from 15% to 31% (95% CI on the gain: 8 to 24 points), with
> no drop on a 30-item regression set.

If asked: these are new wordings of facts it trained on. Facts it never saw did not improve.
The score gives partial credit. The gate promoted this adapter on the old judge's scores, 20%
to 33%, with one regression item lost to a check that did not accept "gravitational".

**2. The judge bug.** For ML, evaluation and research roles. The best interview story here.

> Found that an LLM judge was crediting answers with facts leaked from the reference answer.
> Rebuilt it to quote evidence that code verifies; re-scoring 509 saved answers withdrew 32%
> of the credited claims and changed the outcome of 2 of 3 model-promotion decisions.

If asked: 46 of 146 claims. The recorded decisions were left as they were; the new outcome is
what the gate would have decided.

**3. The gate.** For ML platform roles.

> Designed a promotion gate for fine-tuned models: a paired bootstrap (10,000 resamples) must
> show a gain on held-out failures, and regression and unseen-fact sets must stay within limits
> set before each run.

If asked: it rejected 2 of the first 3 adapters, and both rejections came from the judge bug in
bullet 2. Do not present those rejections as the gate working.

**4. Serving.** For backend and infrastructure roles.

> Cut the time to change the served model from about 60 s to under 4 s by hot-swapping LoRA
> adapters into a running vLLM server, with one-command rollback and a Postgres registry the
> API polls off the request path.

If asked: the 60 s is a full stack restart on another box, and the swaps were a test with a
hand-inserted gate decision.

**5. The system.** For general software roles.

> Built and ran a 9-service LLM platform (vLLM, FastAPI, Postgres, Prometheus, Grafana) on one
> 24 GB GPU, with least-privilege database roles, 551 tests, and 95% API and 82% pipeline
> statement coverage.

**6. Trace store.** For backend roles.

> Cut trace-store startup against an unreachable database from 5.06 s to 2.01 s by tracing a
> connection-pool timeout that was silently ignored to an uncancellable libpq connect, and
> bounding it there.

**7. Metrics.** Weaker, use it only if there is room.

> Closed a monitoring gap where 2 of 4 trace metric families were missing until their first
> failure, so a dashboard could not tell "no failures" from "not reporting".

**Which to pick.** ML: 1 and 2, then 3. Backend or infrastructure: 4 and 5, then 6.

**Do not claim:** real users or production traffic, that the model learned new facts it was not
trained on, ~200 tok/s, any speedup over Hugging Face serving, or the 38% from run 2 as the
served model's score.

A throughput bullet becomes available after measurement 1 in section 7. Run 4 may replace the
numbers in bullet 1. Do not draft either with a placeholder.

---

## Adding a number to this document

1. Run it. Do not estimate it.
2. Record the source: `file:line`, a command with output, or a commit hash.
3. Label it SPEC or CONTRIBUTION. If it is CONTRIBUTION, name the baseline in
   the same sentence. If there is no baseline, it is a count or a constant, not
   a contribution.
4. If it came from a `bench/` script, the result JSON already carries the
   commit, GPU, model, and workload. Cite the file, not the number alone.
5. Update the audit date and commit at the top.

A number that cannot survive someone asking "compared to what, and how do you
know?" does not belong here.
