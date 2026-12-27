# Gate

Stage 4 of the loop. Decides whether the newest adapter may be served.

```
make gate
```

| File | Does |
|---|---|
| `stats.py` | Paired score differences and a seeded bootstrap interval. Standard library, unit-tested |
| `decide.py` | The promotion rule and its settings. Standard library, unit-tested |
| `run.py` | The job: pick the adapter, score both sides, record the decision |

## The rule

The candidate is the newest adapter with no decision yet. The baseline is what is served
now: the promoted adapter, or the base model. Both are scored on three sets by
`pipeline/eval/run.py`, with the base model as judge for both sides.

| Set | File | The candidate must |
|---|---|---|
| Held-out failures | `data/holdout/failures-v1.jsonl` | Improve, with the 95% interval on the difference wholly above zero |
| Regression | `pipeline/eval/general-v2.jsonl` | Not drop by more than `GATE_REGRESSION_TOLERANCE` |
| Target | `pipeline/eval/worldcup-v2.jsonl` | Not drop by more than `GATE_TARGET_TOLERANCE` |
| Target, against the base model | the same | Not be more than `GATE_BASE_TARGET_TOLERANCE` below it. Checked only when the baseline is an adapter |

The last one is there because each promotion could lose a little against the one before, and
the losses would add up unseen.

All of them must hold. A candidate that fixes the failures and breaks the regression set is
rejected. So is one whose held-out mean went up but whose interval still crosses zero, and
one gated on fewer than `GATE_MIN_HELDOUT_ITEMS` held-out items.

The difference is paired: both models answer the same items, and the interval is a
bootstrap over per-item differences (10,000 resamples, fixed seed). The same two runs always
give the same interval.

## What it writes

- One `gate_decisions` row: adapter, baseline, `promote` or `reject`, the reason in words,
  and the three comparisons as JSON.
- `data/gate/<adapter>/`: the score files and `decision.json`. The comparison with the base
  model is in `decision.json` and in the reason of a rejection, not in a database column.

The job exits 0 for promote and for reject. A rejection is a result. It exits 1 only when it
could not decide, for example a set that did not score completely. Then nothing is recorded
and the adapter is gated again next time. An adapter is gated once.

The gate does not promote. `make promote` acts on the decision.

## Settings

| Variable | Default | |
|---|---|---|
| `GATE_REGRESSION_TOLERANCE` | 0.05 | One item is 0.033 of the regression set. Reasoning in `decide.py` |
| `GATE_TARGET_TOLERANCE` | 0.03 | Four items of the target set. Runs 1 to 3 used 0.05 on `worldcup-v1` |
| `GATE_BASE_TARGET_TOLERANCE` | 0.05 | Largest total drop below the base model on the target set |
| `GATE_CONFIDENCE` | 0.95 | Level of the held-out interval |
| `GATE_MIN_HELDOUT_ITEMS` | 5 | Fewer is a rejection |
| `GATE_REGRESSION_SET` | `pipeline/eval/general-v2.jsonl` | |
| `GATE_TARGET_SET` | `pipeline/eval/worldcup-v2.jsonl` | Empty skips the target check |
| `GATE_ADAPTER` | newest ungated | Gate a named adapter |
| `GATE_CANDIDATE_MODEL` | unset | Rehearsal only, see below |

## Rehearsal on a laptop

No local server can load an adapter, so `GATE_CANDIDATE_MODEL` names a served model to score
in the candidate's place. The decision's reason is prefixed with `[rehearsal: ...]`. It
proves the job, not the adapter. From the run on 2026-12-10, with `llama3.1` on both sides
and the target set skipped to keep it short:

```
$ GATE_TARGET_SET= GATE_CANDIDATE_MODEL=llama3.1:latest LOCAL=1 make gate
  "adapter": "ad-20261210T213016Z-41eb1f2f",
  "decision": "reject",
  "reason": "[rehearsal: scored llama3.1:latest in the adapter's place] no clear improvement on
             held-out failures: 0.167 to 0.167 (+0.000, 95% interval +0.000 to +0.000),
             interval does not exclude zero",

 id |           adapter            |  baseline  | decision | heldout_diff | regression_diff
----+------------------------------+------------+----------+--------------+-----------------
  1 | ad-20261210T213016Z-41eb1f2f | base model | reject   | 0.0          | 0.0

$ GATE_CANDIDATE_MODEL=llama3.1:latest LOCAL=1 make gate
{"stage": "gate", "gated": false, "reason": "no adapter is waiting"}
```

The same model on both sides cannot improve, so rejection is the right answer. The held-out
score of 0.167 is what failures look like before a fix: these nine prompts were captured
because the model got them wrong.

## Not yet measured

A real candidate against the real base model on the GPU box.

## Scoring saved answers again

When the judge changes, old decisions can be checked without training or loading an adapter:

```bash
python3 pipeline/gate/rescore.py data/gpu-run-20261223/gate/<adapter> \
  --heldout data/gpu-run-20261223/holdout/failures-v1.jsonl \
  --judge-model Qwen/Qwen2.5-7B-Instruct --out data/rescored-v2/<adapter>
```

It judges the saved answers with the current rubric and applies the same rule. It does not
change its input or the registry, and an interrupted run can be repeated to continue. A set
may be a newer version with different checks, as long as it asks the same questions.
