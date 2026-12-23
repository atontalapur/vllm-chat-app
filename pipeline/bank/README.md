# Prompt bank

Questions with known answers, used to make failures on demand and to correct them.

| File | What |
|---|---|
| `worldcup-bank-v1.jsonl` | 54 facts, three phrasings each, 162 prompts. Versioned in the filename: once a dataset has been built from it, add a `v2`, do not edit in place |
| `worldcup-bank-v2.jsonl` | 157 facts, 471 prompts. The default. Every `v1` fact under the same id, plus 103 new ones |
| `bank.py` | Loader and validator. Runs in CI |

## Why it exists

A deployed model gets failures from its users. This stack has no users, so
`make capture` plays one: it asks each bank prompt through the api and clicks thumbs-down
when the judge says the answer is wrong. Later, curation (S3-6) looks a failed prompt up
here and uses the `gold` answer as the training target.

## Fact schema

One fact per line. `prompts` is the only field that differs from an eval item
(`pipeline/eval/README.md`); the rest mean the same thing and are checked by the same code.

```json
{
  "id": "wb-004",
  "prompts": ["Who was player of the match in the 1983 World Cup final?", "...", "..."],
  "must_include": ["Amarnath"],
  "must_not_include": [],
  "judge": {
    "must_state": ["Mohinder Amarnath was player of the match in the 1983 final"],
    "must_not_claim": ["Kapil Dev was player of the match in the 1983 final"]
  },
  "gold": "Mohinder Amarnath was player of the match in the 1983 final for his 26 runs and 3 wickets for 12.",
  "notes": "Trap: Kapil Dev, the captain and the more famous name."
}
```

Each prompt becomes an item with the id `wb-004-a`, `wb-004-b`, and so on.

## Why three phrasings

For the held-out split (S3-8). A LoRA cannot learn a fact it was never shown, so a
held-out set of unseen facts would never improve and the gate would never pass. Holding out
one phrasing of a fact while training on the others measures something a fine-tune can
change: whether a correction carries over to different words.

That limits what the held-out score means. It is **held-out prompts, not held-out facts**.
The set with unseen facts is `pipeline/eval/worldcup-v1.jsonl`, and the gate reports both.

## What `v2` changes

Run 1 held out 32 items, too few for the gate to tell a gain of 0.109 from noise, and almost
every `v1` prompt is now in its training or held-out set. `v2` exists to fix both.

- `wb-055` to `wb-157` are new: tournament run and wicket leaders, semi-finals, hosts, captains,
  final awards, T20 World Cups up to 2026, and women's tournaments.
- `wb-005` and `wb-003` now say "men's". The 1978 Women's World Cup was played in India at 50
  overs per side, so both were wrong as written.

Measured with the pinned embedding model and the default thresholds: 329 prompts are neither
too close to an eval prompt nor already used by run 1. If the model fails all of them, the
split gives 248 for training and 81 held out. None of the new prompts is within 0.80 of an
eval prompt.

**Provenance.** Written by a model on 2026-12-21. Each new fact was matched by script against
the text of the Wikipedia article named in its `notes`. That is one source, and **no fact has
been checked by hand**. Check `wb-061` first: the 1983 article gives David Gower 334 runs in its
summary box and 384 in its run table, and the bank uses 384.

## Distance from the eval set

No bank prompt may resemble an eval prompt. `bank.py --eval-set` refuses any pair sharing
60% of their content words, and treats two prompts that name different years as different
questions. That catches a copy. A paraphrase needs embeddings, which is S3-3.

The bank covers different facts from the eval set on purpose: awards, captains, hosts,
venues, semi-finals and the T20 and women's finals the eval set skips.

## Provenance

**Drafted by a model on 2026-12-08. Checked against Wikipedia on 2026-12-21, also by a model.
Not yet checked by hand.** The eval set's rule is that a person verifies every fact against
scorecards before commit, and this file still needs that pass. A wrong `gold` here becomes a
wrong training target, so do it before any adapter trained from the bank is promoted. Record
the date here when done.

The 2026-12-21 check compared all 54 gold answers and `must_state` claims with the tournament,
final and player articles. No score, margin, name or venue was wrong. Two facts are true only
of the men's tournament and do not say so:

| Fact | Says | Problem | Change for `v2` |
|---|---|---|---|
| `wb-005` | 1987 was the first World Cup held outside England | India hosted the 1978 Women's World Cup | Say "men's" in the first and third prompts, the claim and the gold |
| `wb-003` | 1987 was the first tournament at 50 overs | The 1978 Women's World Cup was 50 overs per side | Say "men's" in the gold |

`v1` is left as it is because a dataset has been built from it.

## Validate

```bash
make bank-check
```
