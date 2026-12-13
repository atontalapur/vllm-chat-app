# Prompt bank

Questions with known answers, used to make failures on demand and to correct them.

| File | What |
|---|---|
| `worldcup-bank-v1.jsonl` | 54 facts, three phrasings each, 162 prompts. Versioned in the filename: once a dataset has been built from it, add a `v2`, do not edit in place |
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

## Distance from the eval set

No bank prompt may resemble an eval prompt. `bank.py --eval-set` refuses any pair sharing
60% of their content words, and treats two prompts that name different years as different
questions. That catches a copy. A paraphrase needs embeddings, which is S3-3.

The bank covers different facts from the eval set on purpose: awards, captains, hosts,
venues, semi-finals and the T20 and women's finals the eval set skips.

## Provenance

**Drafted by a model on 2026-12-08 and not yet checked by hand.** The eval set's rule is
that every fact is verified against scorecards before commit. This file has not had that
pass. Until it has, a wrong `gold` here becomes a wrong training target, so check it before
any adapter trained from it is promoted. Record the date here when done.

## Validate

```bash
make bank-check
```
