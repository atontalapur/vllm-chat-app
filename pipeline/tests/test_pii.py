"""The PII scrub, in both directions: what must go, and what must stay.

The second half matters as much as the first. This domain is made of numbers,
and a scrub that turns "won by 6 wickets in 2011" into "[PHONE]" has destroyed
the training example it was protecting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.bank import bank  # noqa: E402
from pipeline.curate.pii import KINDS, scrub  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

PLANTED = {
    "email": ["jane.doe+cricket@example.co.uk", "a@b.io"],
    "phone": [
        "+1 415 555 0132",
        "(415) 555-0132",
        "415-555-0132",
        "+447911123456",
        "020 7946 0958",
    ],
    "card": ["4111 1111 1111 1111", "4111-1111-1111-1111", "5500005555555559", "378282246310005"],
    "ip": [
        "192.168.1.254",
        "10.0.0.1",
        "2001:0db8:85a3:0000:0000:8a2e:0370:7334",
        "fe80::1ff:fe23:4567:890a",
    ],
    "key": [
        "sk-proj-abc123DEF456ghi789JKL",
        "ghp_0123456789abcdefghijklmnopqrstuvwxyzAB",
        "AKIAIOSFODNN7EXAMPLE",
        "xoxb-123456789012-abcdefABCDEF",
        "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    ],
}


@pytest.mark.parametrize(
    ("kind", "secret"), [(kind, secret) for kind, secrets in PLANTED.items() for secret in secrets]
)
def test_planted_pii_does_not_survive(kind: str, secret: str) -> None:
    text = f"Who won the 1983 final? Reply to {secret} please."

    clean, counts = scrub(text)

    assert secret not in clean
    assert f"[{kind.upper()}]" in clean
    assert counts[kind] == 1
    # The rest of the sentence is untouched.
    assert clean.startswith("Who won the 1983 final? Reply to ")
    assert clean.endswith(" please.")


def test_one_of_each_kind_in_one_text() -> None:
    """The acceptance criterion: plant one of each, none survives, counts per kind."""
    secrets = {kind: values[0] for kind, values in PLANTED.items()}
    text = " | ".join(secrets.values())

    clean, counts = scrub(text)

    for secret in secrets.values():
        assert secret not in clean
    assert dict(counts) == dict.fromkeys(KINDS, 1)


@pytest.mark.parametrize(
    "text",
    [
        "India beat Sri Lanka by 6 wickets at the Wankhede Stadium, Mumbai, chasing 275.",
        "Gary Gilmour took 6 for 14 at Headingley in 1975.",
        "Australia made 359 for 2 and won by 125 runs on 23 March 2003.",
        "The 1975, 1979 and 1983 World Cups were played at 60 overs per side.",
        "Sachin Tendulkar scored 673 runs; Rohit Sharma made 648 and David Warner 647.",
        "England 241, New Zealand 241, super over 15-15, boundaries 26-17.",
        "Scores: 183, 140, 43. Strike rate 138.46 across 2011-2015.",
        "Version 1.2.3 of the rules applied from 01.04.2019.",
        "ISBN 9780306406157 is a book, and 1234567890123456 fails the card checksum.",
        "internationalisationandlocalisationworkinggroup met in 2019",
        "Call it 100000000000 runs, a number with no phone punctuation.",
    ],
)
def test_cricket_text_is_left_alone(text: str) -> None:
    clean, counts = scrub(text)

    assert clean == text
    assert not counts


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_whole_prompt_bank_passes_through_unchanged(version: str) -> None:
    """Every prompt and gold answer that will actually be exported today."""
    for item in bank.load(ROOT / f"pipeline/bank/worldcup-bank-{version}.jsonl"):
        for text in (item["prompt"], item["gold"]):
            clean, counts = scrub(text)
            assert clean == text, (item["id"], dict(counts))


def test_repeats_are_each_counted() -> None:
    clean, counts = scrub("a@b.io and c@d.io, again a@b.io")

    assert clean == "[EMAIL] and [EMAIL], again [EMAIL]"
    assert counts["email"] == 3


def test_scrubbing_twice_changes_nothing_more() -> None:
    once, _ = scrub("mail jane@example.com from 10.0.0.1")
    twice, counts = scrub(once)

    assert twice == once
    assert not counts
