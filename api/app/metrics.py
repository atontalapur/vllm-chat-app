"""Application metrics beyond the HTTP defaults.

`prometheus_fastapi_instrumentator` already exposes request rate, latency, and
status codes on /metrics. These are the ones specific to the training pipeline:
they answer "is the signal capture actually capturing?", which the HTTP metrics
cannot, because a request that traces nothing is still a perfectly healthy 200.

Registered on the default collector registry, which is the one the
instrumentator serves, so defining them is all that is needed to have them
scraped by the existing `api` job in `metrics/prometheus.yml`.

Counters are deliberately split by outcome rather than lumped into one
`trace_events_total{result=...}`: on the dashboard, "written" is a rate you
want to see climb and the other two are rates you want to see flat at zero, and
they are read at a glance rather than by reading label values.
"""

from prometheus_client import Counter, Gauge

from app.tracing import SIGNAL_KINDS

TRACES_WRITTEN = Counter(
    "traces_written_total",
    "Traces durably written to the trace store.",
)

# Failed *after* reaching the store. Split from drops because the fixes differ:
# a failure means the store is unhealthy, a drop means it is unreachable or
# too slow to keep up.
TRACE_FAILURES = Counter(
    "trace_write_failures_total",
    "Traces that reached the writer but could not be stored.",
    ["reason"],
)

# Never reached the store at all.
TRACE_DROPS = Counter(
    "trace_drops_total",
    "Traces discarded before a write was attempted.",
    ["reason"],
)

# The early warning for both of the above: a queue that is not near zero means
# the writer is falling behind and drops are coming.
TRACE_QUEUE_DEPTH = Gauge(
    "trace_queue_depth",
    "Traces waiting to be written.",
)

# Counted when the api observes the failure, not when the row is stored. The
# failure-rate panel has to keep working through a trace-store outage, which is
# exactly when upstream trouble is most likely to be happening too. Whether the
# row then reached Postgres is what the three writer counters above are for:
# signals go through the same queue and share them.
FAILURE_SIGNALS = Counter(
    "failure_signals_total",
    "Failure signals observed by the api, by kind.",
    ["kind"],
)

# Both directions, so the dashboard can show a rate of thumbs-down rather
# than a bare count. Only "down" is stored; an "up" exists here and nowhere
# else.
FEEDBACK = Counter(
    "feedback_total",
    "Answer ratings received, by rating.",
    ["rating"],
)

FEEDBACK_RATE_LIMITED = Counter(
    "feedback_rate_limited_total",
    "Ratings refused with 429 by the per-key limit.",
)

# Which model name chat requests are sent upstream with: the base model or a
# promoted adapter. One series at 1. A promotion or rollback shows as the
# label changing.
ACTIVE_MODEL = Gauge(
    "active_model_info",
    "The model name currently sent upstream. Always 1.",
    ["model"],
)

ACTIVE_MODEL_REFRESH_FAILURES = Counter(
    "active_model_refresh_failures_total",
    "Lookups of the promoted adapter that failed. The last answer is kept.",
)

# An adapter the registry says is served but vLLM does not have, which
# happens after a vLLM restart until `make serving` reloads it. The request
# is answered by the base model instead of failing.
ACTIVE_MODEL_FALLBACKS = Counter(
    "active_model_fallbacks_total",
    "Chat requests answered by the base model because the adapter was not loaded.",
)

# Every reason a labelled counter can carry, declared up front.
#
# A labelled metric has no series until some label combination is used, so a
# healthy process that has never failed exports *nothing* for these two
# families, and their panels render "No data" — which looks exactly like
# "nothing has gone wrong yet". That is the precise confusion these counters
# exist to remove, so the series are created at zero here instead.
#
# It also makes rate() correct from the first failure. Without a prior sample
# at zero, the first increment is the series' first point, and rate() has no
# earlier value to compare it against.
_FAILURE_REASONS = ("timeout", "database", "unexpected")
_DROP_REASONS = ("disabled", "queue_full")

for _rating in ("up", "down"):
    FEEDBACK.labels(rating=_rating)
for _kind in SIGNAL_KINDS:
    FAILURE_SIGNALS.labels(kind=_kind)
for _reason in _FAILURE_REASONS:
    TRACE_FAILURES.labels(reason=_reason)
for _reason in _DROP_REASONS:
    TRACE_DROPS.labels(reason=_reason)
