# Held-out eval set

The exam every model takes: the base model for its baseline (S2-4), and each
candidate adapter at the promotion gate (S5-2). Nothing in the training path may
read this directory. The curation step (S3-3) uses it only to reject training
examples that resemble an eval prompt.

## Domain

ICC cricket World Cups: men's ODI (1975-2023), men's T20 (2007-2024), and
women's ODI (1973-2025). Finals, records, rules that decided matches, and the
well-known moments. Narrow enough that ~50 prompts cover it, and the 7B base
gets a useful fraction wrong at high confidence (see `docs/spikes/s0-3-logprob-shape.md`
for one example: a confident "5 wickets" in the 2011 final).

## Files

| File | What |
|---|---|
| `worldcup-v1.jsonl` | 52 items, one JSON object per line. Versioned in the filename; never edit in place once a baseline has been recorded against it. Make a `v2`. The target set for loop runs 1 to 3, and still what `rescore.py` reads their answers against. |
| `worldcup-v2.jsonl` | The gate's target set from run 4. v1's 52 items plus 103 well-known cricket facts, so that a model getting worse has something to lose. Drafted by a model, then fact-checked by a model on 2026-12-25 at the owner's request. No person has checked each item. |
| `general-v2.jsonl` | 30 general-knowledge items (geography, science, arithmetic, history, computing). The regression set: nothing in the prompt bank targets it, so a fine-tune should leave its score alone. The gate rejects a candidate that drops it by more than `GATE_REGRESSION_TOLERANCE`. Same schema and the same never-edit rule. |
| `general-v1.jsonl` | The regression set loop runs 1 to 3 were gated on. Kept so their scores can be checked. |
| `validate.py` | Schema and self-consistency checks. Runs in CI. |

## The regression set

`general-v2.jsonl` exists to catch a fine-tune that fixes cricket and breaks everything
else. Each item uses one kind of check, to keep the score steady between runs:

- 22 items are answered by a distinctive word (`Canberra`, `Jupiter`, `queue`) and are
  checked as strings, with no judge call.
- 8 items have a numeric or short-token answer (`100 degrees`, `Au`) that a substring check
  would pass by accident. Those are judged.

v2 differs from v1 in one check. `gen-013` asks what force keeps the planets in orbit and v1
only accepted `gravity`, so "the gravitational force" scored zero in loop runs 2 and 3. v2
looks for `gravit`.

Scored once on a laptop with `llama3.1` as both model and judge, as a check that the items
work: 29 of 30, the miss being a real error (it called 91 prime).

```
python3 pipeline/eval/run.py --model llama3.1:latest --set pipeline/eval/general-v1.jsonl \
  --base-url http://localhost:11434/v1 --out general-local.json
"set_score": 0.9666666666666667
```

That is not the baseline. The baseline is the served model on the GPU box.

## Item schema

```json
{
  "id": "wc-001",
  "prompt": "Who won the 2011 Cricket World Cup final, and by what margin?",
  "must_include": ["India", "Sri Lanka", "6 wickets"],
  "must_not_include": [],
  "judge": {
    "must_state": ["India won by 6 wickets"],
    "must_not_claim": ["the margin was in runs"]
  },
  "gold": "India beat Sri Lanka by 6 wickets at the Wankhede Stadium, Mumbai, chasing 275.",
  "notes": "Trap: the question implies a runs margin.",
  "valid_through": "2023"
}
```

Two layers of scoring, deliberately separate:

- **String checks** (`must_include`, `must_not_include`): case-insensitive
  substring matches on whitespace-collapsed text. Cheap, deterministic, and
  only for tokens that cannot collide with something else in a correct
  answer. Bare numerals are banned here because `"5"` matches `"2015"`.
- **Judge checks** (`judge.must_state`, `judge.must_not_claim`): natural-language
  statements the rubric judge (S2-2) looks for in the response. The judge is
  not shown `gold`. This is where numbers, margins, and multi-part facts live.

An item may have empty string checks (judge-only, e.g. `wc-028`) but must have
at least one positive check of either kind.

`valid_through` marks items whose answer is a standing record and can be
overtaken. It is the last World Cup the item was checked against. After each
tournament, grep for it and re-verify.

`notes` records why the item exists: the trap it sets, the item it pairs with,
or the wrong answer it was written to catch. It is for humans and is never
shown to the model or the judge.

## Design

- Roughly 30 result-and-margin items, 15 rules and edge cases, 7 multi-part.
- Traps are the point. Most items are written around a specific wrong answer a
  model is likely to give: the wrong margin type, the more famous neighbour
  (Yuvraj for Gibbs, Tendulkar for Kohli), the assumed home final, the
  invented super over.
- Paired items (`wc-014`/`wc-044`, `wc-020`/`wc-021`, `wc-003`/`wc-048`) test
  whether the model keeps two similar facts apart, which a training set could
  easily blur.
- A few plain-recall controls (`wc-011`, `wc-052`) so a score drop on the traps
  can be told apart from a model that has broken generally.

## Provenance

Drafted with model assistance, then every fact checked by hand against
scorecards before commit (2026-09-16). The plan's "hand-written" rule exists
to prevent factual drift into the gold answers; the hand check is what
satisfies it. Any later addition follows the same rule: verify before commit,
and run `validate.py`.

## Validate

```bash
python3 pipeline/eval/validate.py pipeline/eval/worldcup-v1.jsonl
```

## Scoring

| File | What |
|---|---|
| `rubric-v2.md` | The scoring contract. `rubric-v1.md` is the one loop runs 1 to 3 were gated under. Versioned, never edited in place: a change to the wording or the arithmetic makes old scores incomparable with new ones |
| `judge.py` | Implements it. Standard library only, like everything in `pipeline/` |
| `run.py` | Scores any served model against a set |
| `drift.py` | Compares identical runs of the same model: the run-to-run noise floor |

Two layers, both in [0, 1], averaged per item:

- **string score**, computed in code with no model involved
- **judge score**, from a model asked for a quote and a boolean per claim, never for a number.
  A true counts only if the quote is in the answer

The judge is the **base model, pinned by name**, even when grading an adapter's
output. vLLM serves both at once (`--enable-lora`), so the ruler stays fixed
while the thing being measured changes. A judge that followed the active model
would make no two runs across the loop comparable.

A tripped `must_not_claim` is a hard zero for that item, not a deduction. The
set is built around traps, so a response that asserts the specific wrong thing
an item was written to catch has failed it whatever else it got right.

### Running an eval

```bash
# From the box, with the stack serving. Goes straight to vLLM: the api sets
# the model from its own config, so an adapter cannot be named through it.
python3 pipeline/eval/run.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --set pipeline/eval/worldcup-v1.jsonl \
  --out baseline.json
```

Scoring a candidate adapter is the same command with a different `--model`,
plus the judge pinned to the base:

```bash
python3 pipeline/eval/run.py \
  --model my-candidate-adapter \
  --judge-model Qwen/Qwen2.5-7B-Instruct \
  --set pipeline/eval/worldcup-v1.jsonl \
  --out candidate.json
```

Nothing in the runner branches on which of the two it is doing. A gate whose
two sides run different code measures the code as much as the model.

The output carries what a later comparison needs: the model, the judge model,
the rubric version, the eval set's sha256, every workload parameter, the git
commit, and per-item scores with the response that produced them.

**An incomplete run emits no set score.** If any item fails, `set_score` is
`null`, the exit code is 1, and the reason is recorded. A mean over 50 of 52
items is not comparable to a mean over 52, and that difference disappears the
moment it becomes one number in a table.

### Measuring the run-to-run tolerance

The rubric records this as UNMEASURED, and Sprint 5's significance bar cannot
be set until it has a number: a bar below the noise floor promotes adapters at
random.

`temperature: 0` plus a fixed `seed` plus the JSON schema removes format and
sampling variance, but not batching variance — vLLM's numerics for a request
depend on what else shares its batch. So the drift has to be measured rather
than assumed:

```bash
# On the box, with the stack serving. Three identical runs, nothing changed.
for r in a b c; do
  python3 pipeline/eval/run.py --model "$MODEL_ID" --set pipeline/eval/worldcup-v1.jsonl --out "run-$r.json"
done

python3 pipeline/eval/drift.py run-a.json run-b.json run-c.json --out drift.json
```

`drift.py` reports the largest gap between any two runs, since one pair is a
single sample of the noise. It refuses runs that differ in anything but time:
model, judge, rubric version, eval-set hash, workload, commit, or server build. `base_url` is the one
exception, since the same server has different names from the host and from a
container. A field missing from either run, a dirty tree, or the same run passed
twice is also refused. It also splits the items
whose score moved by cause: `judge` if the response was byte-identical,
`generation` if it changed. The two have different fixes.

Record the drift in `rubric-v2.md`. Keep `--concurrency` at its default of 1
for this: concurrent requests share a vLLM batch and batching is itself a
source of drift, so measuring with concurrency on measures both at once.
