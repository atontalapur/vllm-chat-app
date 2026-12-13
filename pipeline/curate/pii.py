"""PII scrub: replace personal data with a placeholder before text is exported.

    from pipeline.curate.pii import scrub
    clean, counts = scrub("mail me at a@b.co")   # "mail me at [EMAIL]", {"email": 1}

Runs on every prompt and every target on their way into a dataset (S3-5). A
trace in Postgres is not changed: the store keeps what the user sent, and the
dataset is the copy that leaves the box.

What it catches, and how sure each pattern is:

    email   anything shaped like local@domain.tld
    phone   10 to 15 digits written as a phone number: a leading +, or digit
            groups joined by spaces, dots, dashes or brackets
    card    13 to 19 digits, grouped or not, that pass the Luhn check
    ip      dotted IPv4 with every part 0-255, and full or compressed IPv6
    key     tokens that look like credentials: known prefixes (sk-, ghp_,
            AKIA, xoxb-, AIza, "Bearer ..."), and any unbroken run of 32 or
            more letters and digits containing both

What it does not catch: names, street addresses, dates of birth, and anything
a regular expression cannot recognise by shape. Those need a model, and this
has to run on the box with no install. Treat the output as scrubbed of the
obvious, not as anonymous.

Precision matters as much as recall here. The domain is cricket, where "275",
"6 for 14", "1983" and "2 April 2011" are the content, so the number patterns
are written to need the structure of a phone or card and to leave scores,
years and margins alone. The tests pin both directions.

Standard library only.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable

KINDS = ("email", "card", "phone", "ip", "key")

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

# Candidate digit runs for cards: 13-19 digits, optionally in groups split by
# single spaces or dashes. Luhn decides.
_CARD = re.compile(r"(?<![\w.])(?:\d[ -]?){12,18}\d(?![\w.]*\d)")

# A phone number needs its own punctuation: either a leading +, or at least
# two separators between digit groups. A bare run of digits is not one.
_PHONE = re.compile(
    r"(?<![\w.])"
    r"(?:\+\d{1,3}[ .-]?)?"
    r"(?:\(\d{2,4}\)[ .-]?|\d{2,4}[ .-])"
    r"\d{2,4}[ .-]\d{3,4}(?:[ .-]\d{2,4})?"
    r"(?![\w]|[.-]\d)"
    r"|(?<![\w.])\+\d{10,15}(?!\w)"
)

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4 = re.compile(rf"(?<![\w.]){_OCTET}(?:\.{_OCTET}){{3}}(?![\w]|\.\d)")
_IPV6 = re.compile(
    r"(?<![\w:])(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?![\w:])"
    r"|(?<![\w:])(?:[0-9A-Fa-f]{1,4}:){1,6}(?::[0-9A-Fa-f]{1,4}){1,6}(?![\w:])"
)

_KEY_PREFIXED = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,})\b"
    r"|\bBearer\s+[A-Za-z0-9._~+/=-]{16,}"
)
_KEY_OPAQUE = re.compile(r"\b[A-Za-z0-9]{32,}\b")


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _is_card(match: re.Match[str]) -> bool:
    digits = re.sub(r"\D", "", match.group())
    return 13 <= len(digits) <= 19 and _luhn(digits)


def _is_phone(match: re.Match[str]) -> bool:
    digits = re.sub(r"\D", "", match.group())
    return 10 <= len(digits) <= 15


def _is_opaque_key(match: re.Match[str]) -> bool:
    token = match.group()
    # Letters and digits both: a long word or a long number is not a secret.
    return any(c.isdigit() for c in token) and any(c.isalpha() for c in token)


def _always(_: re.Match[str]) -> bool:
    return True


# Order matters. Emails go first so their domain is not read as anything
# else, cards before phones so a 16-digit card is not half-eaten as a phone
# number, and prefixed keys before the opaque rule.
_RULES: tuple[tuple[str, re.Pattern[str], Callable[[re.Match[str]], bool]], ...] = (
    ("email", _EMAIL, _always),
    ("key", _KEY_PREFIXED, _always),
    ("card", _CARD, _is_card),
    ("phone", _PHONE, _is_phone),
    ("ip", _IPV4, _always),
    ("ip", _IPV6, _always),
    ("key", _KEY_OPAQUE, _is_opaque_key),
)


def scrub(text: str) -> tuple[str, Counter[str]]:
    """Return the text with PII replaced by `[KIND]`, and a count per kind."""
    counts: Counter[str] = Counter()
    for kind, pattern, accept in _RULES:
        placeholder = f"[{kind.upper()}]"

        def replace(
            match: re.Match[str],
            kind: str = kind,
            placeholder: str = placeholder,
            accept: Callable[[re.Match[str]], bool] = accept,
        ) -> str:
            if not accept(match):
                return match.group()
            counts[kind] += 1
            return placeholder

        text = pattern.sub(replace, text)
    return text, counts
