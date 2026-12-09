"""The prompt bank: questions with known answers, for making failures on demand.

    python3 pipeline/bank/bank.py pipeline/bank/worldcup-bank-v1.jsonl \
        --eval-set pipeline/eval/worldcup-v1.jsonl

A real deployment gets its failures from users. This stack has none, so
`make capture` replays these prompts through the api and lets the judge play
the user who clicks thumbs-down. Because every bank item carries a checked
answer, the same file is also where a failed prompt gets its corrected
training target (S3-6).

One line is one **fact** with several **prompts** asking for it in different
words. Each prompt is expanded into an item in the eval-set schema
(`pipeline/eval/README.md`) with the id `<fact id>-<a|b|c...>`, so the judge
and the validator treat a bank item exactly like an eval item.

The phrasings exist for the held-out split (S3-8). A LoRA cannot learn a fact
it was never shown, so holding out whole facts would measure nothing. Holding
out some phrasings of a fact whose other phrasings are trained on measures
whether the correction transfers beyond the exact words. Read the held-out
score as that and nothing more: it is held-out prompts, not held-out facts.
`worldcup-v1` is the set with unseen facts.

The bank must never resemble the eval set. This file checks word overlap,
which catches a copied prompt. The embedding check that catches a paraphrase
is S3-3.

Standard library only, like the rest of `pipeline/`.
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.eval.validate import check_item  # noqa: E402

FACT_FIELDS = {"id", "prompts", "must_include", "must_not_include", "judge", "gold", "notes"}
MIN_PROMPTS = 2

# Prompts sharing this fraction of their content words with an eval prompt are
# treated as copies. Two questions about the same final share the year and
# "World Cup final" and little else, which lands well under this.
MAX_EVAL_OVERLAP = 0.6

# Words every prompt in this domain has. Counting them would make all prompts
# look alike.
_STOP = frozenset(
    "a an and at by cricket cup did for how in is it many men's of off on or the "
    "to was what when where which who with world".split()
)
_WORD = re.compile(r"[a-z0-9']+")


class BankError(Exception):
    """The bank file cannot be used."""


def content_words(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.casefold())) - _STOP


def numbers(text: str) -> frozenset[str]:
    return frozenset(w for w in _WORD.findall(text.casefold()) if w.isdigit())


def overlap(a: str, b: str) -> float:
    """Jaccard similarity of two prompts' content words.

    Zero when both prompts name numbers and share none. In this domain the
    year is the question: "who won the 2005 final" and "who won the 2017
    final" differ by one token and ask for unrelated facts, and any measure
    that ignores that calls half the bank a copy of the eval set.
    """
    wa, wb = content_words(a), content_words(b)
    if not wa or not wb:
        return 0.0
    na, nb = numbers(a), numbers(b)
    if na and nb and not na & nb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def expand(fact: dict[str, Any]) -> list[dict[str, Any]]:
    """One eval-schema item per prompt. `fact_id` is not part of that schema,
    so callers that hand items to the validator drop it first."""
    shared = {k: fact[k] for k in ("must_include", "must_not_include", "judge", "gold", "notes")}
    return [
        {"id": f"{fact['id']}-{string.ascii_lowercase[i]}", "prompt": prompt, **shared}
        for i, prompt in enumerate(fact["prompts"])
    ]


def fact_id(item_id: str) -> str:
    """`wb-012-b` -> `wb-012`."""
    return item_id.rsplit("-", 1)[0]


def load(path: Path) -> list[dict[str, Any]]:
    """Every prompt in the bank as an eval-schema item. Raises on a bad file:
    a bank that half loads would quietly shrink the training set."""
    errors = validate(path)
    if errors:
        raise BankError(f"{path}: {len(errors)} problems, first: {errors[0]}")
    return [
        item
        for raw in path.read_text(encoding="utf-8").splitlines()
        for item in expand(json.loads(raw))
    ]


def validate(path: Path, eval_set: Path | None = None) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_prompts: dict[str, str] = {}
    prompts: list[tuple[str, str]] = []

    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        where = f"line {line_no}"
        try:
            fact = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"{where}: invalid JSON ({exc.msg})")
            continue
        if not isinstance(fact, dict) or set(fact) != FACT_FIELDS:
            errors.append(f"{where}: fields must be exactly {sorted(FACT_FIELDS)}")
            continue
        where = f"{where} ({fact['id']})"
        if fact["id"] in seen_ids:
            errors.append(f"{where}: duplicate id")
        seen_ids.add(fact["id"])

        listed = fact["prompts"]
        if (
            not isinstance(listed, list)
            or len(listed) < MIN_PROMPTS
            or len(listed) > len(string.ascii_lowercase)
            or not all(isinstance(p, str) and p.strip() for p in listed)
        ):
            errors.append(f"{where}: prompts must be {MIN_PROMPTS}+ non-empty strings")
            continue

        for item in expand(fact):
            errors.extend(check_item(item, line_no))
            key = " ".join(sorted(content_words(item["prompt"])))
            if key in seen_prompts:
                errors.append(f"{where}: {item['id']} repeats {seen_prompts[key]}")
            seen_prompts[key] = item["id"]
            prompts.append((item["id"], item["prompt"]))

    if not prompts and not errors:
        errors.append("file has no facts")

    if eval_set is not None:
        for raw in eval_set.read_text(encoding="utf-8").splitlines():
            held_out = json.loads(raw)
            for item_id, prompt in prompts:
                score = overlap(prompt, held_out["prompt"])
                if score >= MAX_EVAL_OVERLAP:
                    errors.append(
                        f"{item_id} overlaps eval item {held_out['id']} "
                        f"({score:.2f} >= {MAX_EVAL_OVERLAP}): too close to the eval set"
                    )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a prompt bank.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--eval-set", type=Path, help="also refuse prompts that resemble this set")
    args = parser.parse_args(argv)

    errors = validate(args.path, args.eval_set)
    if errors:
        for error in errors:
            print(f"ERROR {error}", file=sys.stderr)
        print(f"\n{args.path}: {len(errors)} errors", file=sys.stderr)
        return 1
    items = load(args.path)
    facts = len({fact_id(i["id"]) for i in items})
    print(f"{args.path}: OK, {facts} facts, {len(items)} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
