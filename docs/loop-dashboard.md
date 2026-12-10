# Loop dashboard

Stage 6 of the loop. Grafana at `http://localhost:3000`, dashboard "Fine-tuning Loop"
(`metrics/grafana/dashboards/loop.json`), provisioned from disk beside the serving one.

## Where the numbers come from

The stages are batch jobs. A job that runs for a few minutes and exits cannot be scraped, and
a push gateway would be a new service. Every job already writes what it did to the
[run registry](run-registry.md), and the api is already scraped. So the api reads the
registry every `LOOP_METRICS_REFRESH_S` seconds (15 in compose) and exports it as gauges.

These are gauges of what the registry holds now. They are right after an api restart and
for runs that happened while the api was down. If a read fails the previous values stand
and `registry_read_failures_total{reader="loop_metrics"}` goes up.

## Panels

| Panel | Stage | Query |
|---|---|---|
| Serving now | Serve | `active_model_info` |
| Examples waiting for training | Train | `loop_queued_examples` |
| Last training run | Train | `loop_training_wall_clock_seconds` |
| GPU cost of training | Train | `loop_training_gpu_cost_usd` |
| Failure signals by kind | Capture | `rate(failure_signals_total[5m])` by kind |
| Share of answers rated down | Capture | thumbs-down over all ratings, 15 minutes |
| Dataset size and queue | Curate | `loop_dataset_examples`, `loop_queued_examples` |
| Training runs | Train | `loop_training_runs` by status, `loop_adapters` |
| Gate decisions and promotions | Gate, Serve | `loop_gate_decisions`, `loop_promotions` |
| Eval scores at the newest gate | Gate | `loop_eval_score` by set and side |
| Held-out improvement and its lower bound | Gate | `loop_gate_heldout_difference`, `loop_gate_heldout_ci_low` |
| Registry reads and fallbacks | Serve | `registry_read_failures_total`, `active_model_fallbacks_total` |

## Reading one loop on it

1. Failure signals rise while failures are injected.
2. Dataset size steps up after `make curate`. The queue steps up with it.
3. Training runs: `succeeded` steps up after `make train`, and the queue drops to zero.
4. A gate decision appears. The two lines on the held-out panel show the improvement and its
   lower bound: above zero is a pass.
5. On a promotion, "Serving now" changes to the adapter's name. On `make rollback` it
   changes back and the rollback line steps up.

## Checked

`api/tests/test_loop_metrics.py` fails if a panel queries a name the api does not export, or
if a loop metric is on no panel. CI also parses the JSON.

Run locally on 2026-12-10 against a registry holding one training run, two gate decisions,
one promotion and three rollbacks: Grafana listed the dashboard, and every panel had data
except "Eval scores", whose newest decision was a hand-inserted fixture with no scores.

```
loop_dataset_examples 29.0
loop_queued_examples 0.0
loop_training_runs{status="succeeded"} 1.0
loop_training_wall_clock_seconds 60.2
loop_gate_decisions{decision="promote"} 1.0
loop_gate_decisions{decision="reject"} 1.0
loop_promotions{kind="promote"} 1.0
loop_promotions{kind="rollback"} 3.0
```
