"""Build judge replies that satisfy the schema a request actually sent.

Shared by the judge and runner tests, so a stubbed judge answers exactly the
claims it was asked about, under their numbers, echoing each claim's text.
"""

from typing import Any


def keyed(claims: list[str], verdict_key: str, values: list[bool], quote: str) -> dict[str, Any]:
    return {
        str(i + 1): {"claim": claim, "quote": quote if value else "", verdict_key: value}
        for i, (claim, value) in enumerate(zip(claims, values, strict=True))
    }


def verdicts(
    must_state: list[str],
    must_not_claim: list[str],
    stated: list[bool] | None = None,
    claimed: list[bool] | None = None,
    quote: str = "India",
) -> dict[str, Any]:
    """Every claim stated and no trap claimed, unless told otherwise. `quote`
    has to be in the answer being graded, or the judge drops the verdict."""
    return {
        "must_state": keyed(must_state, "stated", stated or [True] * len(must_state), quote),
        "must_not_claim": keyed(
            must_not_claim, "claimed", claimed or [False] * len(must_not_claim), quote
        ),
    }


def answer_schema(schema: dict[str, Any], quote: str = "India") -> dict[str, Any]:
    """The all-good reply to a request, read off the claims in its schema."""

    def claims(side: str) -> list[str]:
        props = schema["properties"][side]["properties"]
        return [props[k]["properties"]["claim"]["const"] for k in sorted(props, key=int)]

    return verdicts(claims("must_state"), claims("must_not_claim"), quote=quote)
