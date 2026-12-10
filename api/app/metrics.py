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

# Both background readers of the registry count here. A read that fails
# leaves the previous answer in place, so this is the only sign of it.
REGISTRY_READ_FAILURES = Counter(
    "registry_read_failures_total",
    "Background reads of the run registry that failed, by reader.",
    ["reader"],
)

# An adapter the registry says is served but vLLM does not have, which
# happens after a vLLM restart until `make serving` reloads it. The request
# is answered by the base model instead of failing.
ACTIVE_MODEL_FALLBACKS = Counter(
    "active_model_fallbacks_total",
    "Chat requests answered by the base model because the adapter was not loaded.",
)

# The loop's state, read from the run registry on a timer (loop_metrics.py).
# Gauges of what the registry holds now, so they are right across an api
# restart and for runs that happened while the api was down.
LOOP_DATASET_EXAMPLES = Gauge("loop_dataset_examples", "Training examples in the newest dataset.")
LOOP_QUEUED_EXAMPLES = Gauge(
    "loop_queued_examples",
    "Examples in the newest dataset that the newest adapter was not trained on.",
)
LOOP_ADAPTERS = Gauge("loop_adapters", "Adapters in the registry.")
LOOP_TRAINING_RUNS = Gauge(
    "loop_training_runs", "Training runs in the registry, by status.", ["status"]
)
LOOP_TRAINING_WALL_CLOCK = Gauge(
    "loop_training_wall_clock_seconds",
    "Wall clock of the newest successful training run.",
)
LOOP_TRAINING_COST = Gauge(
    "loop_training_gpu_cost_usd", "GPU cost recorded across all training runs."
)
LOOP_GATE_DECISIONS = Gauge(
    "loop_gate_decisions", "Gate decisions in the registry, by decision.", ["decision"]
)
LOOP_PROMOTIONS = Gauge("loop_promotions", "Changes to what is served, by kind.", ["kind"])
LOOP_EVAL_SCORE = Gauge(
    "loop_eval_score",
    "Set scores from the newest gate decision.",
    ["adapter", "set", "side"],
)
LOOP_GATE_HELDOUT_DIFFERENCE = Gauge(
    "loop_gate_heldout_difference",
    "Candidate minus baseline on held-out failures, newest gate decision.",
)
LOOP_GATE_HELDOUT_CI_LOW = Gauge(
    "loop_gate_heldout_ci_low",
    "Lower bound of the interval on that difference. Above zero is a pass.",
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

for _reader in ("active_model", "loop_metrics"):
    REGISTRY_READ_FAILURES.labels(reader=_reader)
for _status in ("running", "succeeded", "failed"):
    LOOP_TRAINING_RUNS.labels(status=_status)
for _decision in ("promote", "reject"):
    LOOP_GATE_DECISIONS.labels(decision=_decision)
for _kind in ("promote", "rollback"):
    LOOP_PROMOTIONS.labels(kind=_kind)
for _rating in ("up", "down"):
    FEEDBACK.labels(rating=_rating)
for _kind in SIGNAL_KINDS:
    FAILURE_SIGNALS.labels(kind=_kind)
for _reason in _FAILURE_REASONS:
    TRACE_FAILURES.labels(reason=_reason)
for _reason in _DROP_REASONS:
    TRACE_DROPS.labels(reason=_reason)
