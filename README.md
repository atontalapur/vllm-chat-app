# vllm-chat-app

A self-hosted LLM chat stack you can read end to end. An open-source model served on a
GPU by [vLLM](https://docs.vllm.ai), a FastAPI application layer that owns auth and
validation and logging, a Streamlit chat UI, and Prometheus with Grafana watching all of
it. Four containers, one compose file.

Most tutorials stop at "call the API and print the tokens." The interesting part is
everything between a user pressing enter and a token coming back off a graphics card, so
that is what this repo is built to show.

```
Browser (via SSH tunnel)
   |
   v
ui (Streamlit)                    holds conversation history, renders tokens as they land
   |  POST /chat/stream + X-API-Key
   v
api (FastAPI)                     auth, validation, structured logging, SSE proxy
   |  POST /v1/chat/completions (stream=true)
   v
vllm (OpenAI-compatible server)   PagedAttention, continuous batching
   |
   v
GPU
   ^
   |  scrape /metrics every 15s
metrics (Prometheus + Grafana)    queue depth, TTFT, tokens/sec, KV cache, trace volume

postgres (trace store)            one row per request, written off the request path;
                                  the raw material for the fine-tuning loop
```

## Status

Built in reviewed steps, then run end to end on real hardware: an RTX 3090 (24GB) on a
rented Ubuntu VM, driver 580.95.05, vLLM 0.28.0, Qwen2.5-7B-Instruct.

What the hardware run measured, rather than assumed:

| Measurement | Result |
|---|---|
| Cold start, container up to serving | 3 min 16 s |
| Weight download | 117 s for 14.19 GiB |
| Model load into VRAM | 14.29 GiB, 123 s |
| `torch.compile` | 20.2 s |
| KV cache after weights | 5.79 GiB, 108,384 tokens |
| Theoretical concurrency at 8k context | 13.23 sequences |
| Configured batch cap | 4 sequences |
| Peak generation throughput under load | ~200 tok/s |

Every metric the Grafana dashboard queries was checked against the live `/metrics`
endpoint. That check was the one thing in this project that could not be done without a
GPU, so it was isolated down to a single command instead of being discovered panel by
panel while a rented box billed by the minute.

**Extended into a closed-loop fine-tuning pipeline**: capture what the served model gets
wrong, curate it, train an adapter, and promote it only if a held-out eval says it is
better. See [The fine-tuning loop](#the-fine-tuning-loop) below.

| Stage | State |
|---|---|
| Spikes: runtime LoRA, GPU co-residency, logprob shape | measured on the 3090 |
| 1 Capture | run on the 3090: 162 prompts, 144 rated down |
| 2 Curate | run on the 3090: 106 training examples, 32 held out |
| 3 Train | run on the 3090: QLoRA on Qwen2.5-7B, 81 steps in 80.4 s |
| 4 Gate | run on the 3090: rejected the adapter, interval includes zero |
| 5 Serve | run on the 3090: promote and rollback in 3.8 s each, no restart |
| 6 Observe | dashboard shown below from the 3090 run |

The spikes changed the plan's shape. A 7B QLoRA train needs 13.2GB and a shrunk vLLM still
holds 16.7GB, so the two cannot share a 24GB card. The loop stops serving to train and
starts it again after.

One full loop has run on the GPU box. See [Results](#results). Remaining: the demo
recording.

## The fine-tuning loop

```
            users                                 make capture (synthetic failures)
              |                                        |
              v                                        v
  +-----------------------+   thumbs-down, errors,   +------------------------+
  | api (FastAPI)         |   truncations, logprobs  | 1 CAPTURE              |
  |  serves base model or |------------------------->|  traces                |
  |  the promoted adapter |                          |  failure_signals       |
  +-----------------------+                          +------------------------+
     ^            |                                        |  Postgres
     | newest     | /metrics                               v
     | promotions v                                  +------------------------+
     | row   +------------+                          | 2 CURATE               |
     |       | 6 OBSERVE  |                          |  select, quality,      |
     |       | Prometheus |<--- loop_* gauges        |  dedupe, contamination,|
     |       | Grafana    |     read from the        |  correct, PII scrub    |
     |       +------------+     run registry         +------------------------+
     |                                                  |                |
     |                                 data/datasets/ds-<time>-<sha>   data/holdout/
     |                                  (training, cumulative)        (frozen, never trained on)
     |                                                  |                |
  +-----------------------+                             v                |
  | 5 SERVE               |                          +------------------------+
  |  make promote         |                          | 3 TRAIN                |
  |  make rollback        |                          |  stop vLLM, QLoRA,     |
  |  load adapter into    |                          |  restart vLLM          |
  |  vLLM, no restart     |                          +------------------------+
  +-----------------------+                             |
     ^                                   data/adapters/ad-<time>-<sha>
     | promote or reject                                |                |
  +-----------------------------------------------------v----------------v--+
  | 4 GATE   candidate vs what is served, same runner, base model as judge  |
  |   (a) held-out failures: 95% interval on the improvement is above zero  |
  |   (b) general regression set: no drop beyond GATE_REGRESSION_TOLERANCE  |
  +--------------------------------------------------------------------------+

  run registry (Postgres): datasets, training_runs, adapters, gate_decisions, promotions
```

Every stage is one make target, and `make loop` runs them in order.

| Stage | Command | Reads | Writes | Doc |
|---|---|---|---|---|
| 1 Capture | `make capture` | prompt bank | `traces`, `failure_signals` | [trace store](docs/trace-store.md) |
| 2 Curate | `make curate` | failed traces | a hashed dataset, the held-out set | [curate](pipeline/curate/README.md) |
| 3 Train | `make train` | newest dataset | a hashed adapter, a `training_runs` row | [train](pipeline/train/README.md), [GPU handoff](docs/gpu-handoff.md) |
| 4 Gate | `make gate` | newest adapter, three eval sets | a `gate_decisions` row | [gate](pipeline/gate/README.md) |
| 5 Serve | `make promote`, `make rollback` | the gate decision | a `promotions` row | [serve](pipeline/serve/README.md) |
| 6 Observe | Grafana, "Fine-tuning Loop" | the run registry | | [dashboard](docs/loop-dashboard.md) |

What holds it together:

- **Versioned and append-only.** Datasets and adapters are named after the hash of their
  contents and carry a manifest. Nothing in the pipeline deletes or overwrites one. The
  [run registry](docs/run-registry.md) records which dataset trained which adapter and what
  the gate said, and the batch role cannot edit those rows afterwards.
- **The held-out set never enters training.** A prompt's side is fixed by a hash, and export
  refuses to write a dataset that overlaps it.
- **Training and serving take turns.** They do not fit on 24GB together, so `make train`
  stops vLLM and restores it afterwards, including when training fails.
- **No scheduler.** `make train` does nothing until `TRAIN_MIN_EXAMPLES` new examples are
  waiting, so a cron line is enough.

### Run it

```bash
make up          # the stack, and wait until the api is healthy
make loop        # capture, curate, train, gate, promote
make serving     # what is being served now
make rollback    # go back to what was served before, no restart
```

On a laptop, with Ollama serving `llama3.1` on the host:

```bash
LOCAL=1 make loop
```

The laptop run uses a 135M model on CPU for the training step and cannot load an adapter
into a server, so it rehearses the pipeline and does not measure a fine-tune.
`GATE_CANDIDATE_MODEL` names a served model to score in the adapter's place.

### Results

**Laptop rehearsal, 2026-12-10.** One command, start to finish, on a fresh stack. Apple
silicon, Ollama `llama3.1:latest` as the served model and the judge, SmolLM2-135M on CPU as
the trained model.

```bash
LOCAL=1 CAPTURE_LIMIT=60 TRAIN_EPOCHS=1 GATE_TARGET_SET= \
  GATE_CANDIDATE_MODEL=llama3.1:latest make loop
```

| Stage | Result |
|---|---|
| Capture | 60 prompts sent, 42 answers judged wrong and rated down, 2 truncated |
| Curate | 42 selected. 2 rejected for quality, 0 duplicates, 2 too close to the eval set. 38 corrections verified |
| Export | 29 training examples in `ds-20261210T221004Z-9ae8bc43`, 9 held out |
| Train | trigger: "29 new examples, threshold 20". Adapter `ad-20261210T221240Z-41eb1f2f`, 8 steps, 87.1 s on CPU |
| Gate | **reject**. Held-out 0.167 to 0.167, 95% interval +0.000 to +0.000. Regression set 0.967 to 0.967 |
| Promote | refused: "the gate rejected ad-20261210T221240Z-41eb1f2f". Still serving the base model |
| Whole loop | 26 min 50 s |

The rejection is the correct outcome here. The rehearsal scores the same model on both
sides, so there is nothing to promote, and the gate says so. What the run shows is every
stage handing off to the next, and a held-out score of 0.167 on prompts that were captured
because the model got them wrong.

![The loop dashboard after the rehearsal](docs/img/loop-dashboard-rehearsal.png)

Promote and rollback were exercised separately the same day, with a gate decision inserted
by hand: promote, a refused second promote, rollback to the base model, and the api
following each change within its 2 second refresh with no restart. Output is in
[pipeline/serve/README.md](pipeline/serve/README.md).

**GPU box run, 2026-12-14.** A rented RTX 3090 (24 GB, driver 580.95.05, Ubuntu 22.04 VM,
$0.249/hr), vLLM 0.28.0 serving Qwen2.5-7B-Instruct, which is also the judge.

```bash
make loop
```

The loop stopped four times on problems the laptop rehearsal could not reach, and was
resumed each time from the stage that failed, with `make curate train gate promote`,
`make train gate promote` (twice) and `make serving gate promote`. Capture ran once. The
fixes are in the repo:

| Stopped at | Cause | Fix |
|---|---|---|
| Curate | The 7B judge scored one bank fact's gold answer 0.50 against its own claims | Gold answer reworded |
| Train | transformers tried to fetch optional kernels from the Hub; the trainer is offline | `USE_HUB_KERNELS=NO` |
| Train | trl's loss uses a Triton kernel, which needs a C compiler at first use | gcc in the trainer image |
| Gate | The judge emitted newlines until `max_tokens` on one item and returned no verdict | vLLM compiles JSON schemas without free whitespace |

| Stage | Result |
|---|---|
| Capture | 162 prompts sent, 144 answers judged wrong and rated down, 17 rated up, 1 error |
| Curate | 144 selected. 1 rejected as truncated, 0 duplicates, 5 too close to the eval sets. 138 corrections verified |
| Export | 106 training examples in `ds-20261214T233044Z-5a7a62ed`, 32 held out |
| Train | trigger: "106 new examples, threshold 20". Adapter `ad-20261215T021135Z-2967cef2`, 3 epochs, 81 steps, 80.4 s, mean training loss 0.6223 |
| Train, memory | 8.70 GB peak in PyTorch's allocator. Serving held 20.1 GB before the handoff and 0 after the stop |
| Train, downtime | 187 s without serving: stop vLLM, train, start vLLM, wait for healthy |
| Train, cost | $0.0056 for the 80.4 s of training at $0.249/hr. Worked out by hand: the rate was not set for the run, so the registry holds no cost |
| Gate | **reject**. 14 min 25 s for six eval runs |
| Promote | refused: "the gate rejected ad-20261215T021135Z-2967cef2". Still serving the base model |

The gate's numbers, base model against adapter, 10,000 paired bootstrap resamples:

| Set | Items | Base | Adapter | Difference | 95% interval |
|---|---|---|---|---|---|
| Held-out failures | 32 | 0.188 | 0.297 | +0.109 | -0.031 to +0.250 |
| Regression (`general-v1`) | 30 | 1.000 | 1.000 | 0.000 | 0.000 to 0.000 |
| Target (`worldcup-v1`) | 52 | 0.125 | 0.077 | -0.048 | -0.135 to +0.029 |

The adapter got 7 held-out items better and 4 worse. That is a higher score, and not one the
gate can tell from noise on 32 items, so it rejected. The target set went the other way and
stayed inside the 0.05 tolerance. One round of 106 corrections did not teach a 7B model
these facts well enough to prove it, and the loop said so instead of promoting. Nothing was
promoted, so there is no change in thumbs-down rate to report.

![The loop dashboard after the GPU run](docs/img/loop-dashboard-gpu-run.png)

The cost panel reads $0 because the run recorded no rate.

**Promote and rollback on the real server.** With nothing promoted, these were exercised
with a gate decision inserted by hand and labelled as a fixture in its `reason`. The adapter
is the rejected one, and the box was returned to the base model afterwards.

| Step | Result |
|---|---|
| `make promote` | adapter loaded into the running vLLM and served, 3.8 s |
| `make promote` again | refused: "decision 2 was already acted on" |
| `make rollback` | base model served again, 3.8 s |
| `make rollback` | back to the adapter, 3.7 s |
| chat through the api | 200, `active_model_info{model="ad-20261215T021135Z-2967cef2"}`, trace recorded under the adapter's name |
| `make rollback` | base model, 3.8 s. Chat 200, trace recorded as `Qwen/Qwen2.5-7B-Instruct` |

vLLM and the api were not restarted between any of these, and
`active_model_fallbacks_total` stayed at 0.

**Loop runs 2 and 3, 2026-12-23.** Same card and model, on a box at $0.228/hr. The settings
were fixed before either run, in [docs/loop-runs.md](docs/loop-runs.md). Run 2 was rejected
for a drop on the target set, so run 3 used the lower learning rate set aside for that case.

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Epochs, learning rate | 3, 2e-4 | 6, 2e-4 | 6, 1e-4 |
| Training examples | 106 | 313 | 313, the same dataset |
| Held-out items | 32 | 100 | 100 |
| Held-out failures | 0.188 to 0.297 | 0.198 to 0.408 | 0.198 to 0.325 |
| Difference, 95% interval | +0.109, -0.031 to +0.250 | +0.210, +0.120 to +0.300 | +0.128, +0.043 to +0.212 |
| Better / worse items | 7 / 4 | 38 / 10 | 28 / 14 |
| Regression (`general-v1`) | 0.000 | -0.033 | -0.033 |
| Target (`worldcup-v1`) | -0.048 | **-0.053** | -0.048 |
| Training time, cost | 80.4 s, $0.0056 | 517.0 s, $0.0327 | 456.7 s, $0.0289 |
| Gate | reject | **reject** | **promote** |
| Adapter | `ad-20261215T021135Z-2967cef2` | `ad-20261223T063007Z-7c269458` | `ad-20261223T083347Z-a41f16d8` |

Run 3's adapter is the first one the gate passed, and `make promote` put it into service.

- Run 3 only just passed. The target set may drop by 0.05. Run 3 was 0.002 inside that and
  run 2 was 0.003 outside. The gap between them is a quarter of a point on one item out of
  52, so this does not show that run 3 is the safer adapter.
- Run 2 scored higher on the held-out set, and the gate still rejected it.
- The target set holds facts the adapters never train on. It fell by about 0.05 in all three
  runs. Each 95% interval includes zero, so no single run proves a drop.
- Runs 2 and 3 were gated on the same 100 held-out prompts, which gave chance two openings.

**These scores contain judge errors, found on 2026-12-24.** The judge was shown the reference
answer and sometimes credited the model with facts from it. On `wc-028` the base model said it
could not give the details, and the judge marked all three facts as stated. The scores and
decisions above are left as they were recorded.

**Scored again on 2026-12-25 with the fixed judge.** The same saved answers, with no
retraining. The judge no longer sees the reference and has to quote the answer
([rubric-v2](pipeline/eval/rubric-v2.md)). The regression set is `general-v2`, which accepts
"gravitational" as well as "gravity". Same judge model and vLLM image tag, on a rented RTX 3090.

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Held-out failures | 0.102 to 0.273 | 0.150 to 0.380 | 0.150 to 0.310 |
| Difference, 95% interval | +0.172, +0.063 to +0.289 | +0.230, +0.148 to +0.315 | +0.160, +0.083 to +0.240 |
| Better / worse items | 8 / 0 | 36 / 5 | 30 / 7 |
| Regression (`general-v2`) | 0.000 | 0.000 | 0.000 |
| Target (`worldcup-v1`), 95% interval | -0.014, -0.077 to +0.043 | -0.034, -0.096 to +0.019 | -0.024, -0.087 to +0.029 |
| Gate would decide | promote | promote | promote |

- The judge's errors caused both rejections. The registry still holds the original decisions,
  and run 3's adapter is still the promoted one.
- Run 2 beats run 3 by 0.070 on the held-out set, with a 95% interval of -0.005 to +0.148. That
  is not enough to say it is better.
- The target set still fell in all three runs, by less than the noise on 52 items.
- The judge gave full marks to 204 of the 209 reference answers. The other five state a fact in
  words it did not accept, such as "beat England by 71 runs" for "won by 71 runs". So it is
  slightly strict, on both sides of each comparison.

Not measured: the promoted adapter's effect on the thumbs-down rate. The box was destroyed
after run 3, before the adapter had served any traffic.

The spikes measured that training cannot share the card with serving. This run agrees:
8.70 GB of training next to 20.1 GB of serving does not fit in 24 GB.

## Quick start on a GPU box

You need an NVIDIA GPU with 24GB or more of VRAM. An RTX 3090, RTX 4090, A10G, L4, or
A100 all work. Qwen2.5-7B-Instruct needs roughly 15GB in bf16 and the rest becomes KV
cache.

Two things about rented GPUs are worth knowing before spending money.

The instance has to be a real VM, not a container. Vast.ai and RunPod rent Docker
containers by default, so you SSH into a container with no init manager and
`docker compose` cannot run inside one. Vast.ai's documentation lists Docker Compose
among the features only their VM instances support. Filter for a VM image and expect to
pay roughly double the container rate. It is still under a dollar for a session.

Ask for 70GB of disk or more. Cheap listings default to 10 or 30GB, and the failure lands
partway through a 15GB model download, which is the slowest possible place to find out.

```bash
git clone https://github.com/atontalapur/vllm-chat-app.git
cd vllm-chat-app
cp .env.example .env

# All four are required and ship empty on purpose
sed -i "s|^API_KEY=.*|API_KEY=$(openssl rand -hex 32)|" .env
sed -i "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$(openssl rand -hex 16)|" .env
sed -i "s|^API_DB_PASSWORD=.*|API_DB_PASSWORD=$(openssl rand -hex 16)|" .env
sed -i "s|^CURATOR_DB_PASSWORD=.*|CURATOR_DB_PASSWORD=$(openssl rand -hex 16)|" .env
sed -i "s|^GF_SECURITY_ADMIN_PASSWORD=.*|GF_SECURITY_ADMIN_PASSWORD=$(openssl rand -hex 16)|" .env

docker compose up -d --build
```

First boot pulls the vLLM image, downloads the weights, and loads them. Budget 5 to 10
minutes. It is not hung, and you can watch it:

```bash
docker compose logs -f vllm
docker compose ps            # vllm goes starting, then healthy
```

`api` and `ui` will not start until `vllm` reports healthy. That is
`depends_on: condition: service_healthy` doing its job, not a failure.

Then open the tunnel from your laptop and use it:

```bash
ssh -p <port> -L 8501:localhost:8501 -L 3000:localhost:3000 root@<host>
```

The chat is at `http://localhost:8501` and the dashboard is at `http://localhost:3000`,
where you log in as `admin` with the password you generated.

The full walkthrough, including fresh-VM setup for Docker and the NVIDIA container
toolkit, is in [docs/commands.md](docs/commands.md).

## Local development without a GPU

vLLM requires CUDA and cannot run on Apple Silicon. The compose file's
`deploy.resources.reservations.devices` block is rejected by the Docker daemon on a Mac,
and no virtual GPU exists that synthesizes CUDA where there is no NVIDIA hardware.
NVIDIA vGPU partitions physical cards inside a datacenter hypervisor, which is a
different thing. Renting a cloud GPU is the practical equivalent.

The application layer only speaks the OpenAI-compatible protocol, so anything
implementing that protocol can stand in for vLLM. On a Mac, [Ollama](https://ollama.com)
is Metal-accelerated and does exactly that:

```bash
ollama serve
ollama pull llama3.1

cp .env.example .env      # set API_KEY, then uncomment the two local lines
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build
```

In `.env`:

```
VLLM_BASE_URL=http://host.docker.internal:11434/v1
LOCAL_MODEL_ID=llama3.1:latest
```

Open `http://localhost:8501`. No tunnel needed, since it is already your machine.

Pick a model that does not do visible reasoning. Reasoning models stream deltas carrying
a `reasoning` field with empty `content`, so a content-only UI renders nothing until the
reasoning finishes. That looks exactly like a broken stream, and it cost an hour to
diagnose the first time.

The overlay drops the `vllm` service outright with Compose's `!reset` tag rather than
trying to disable its GPU reservation. Setting `deploy: {}` does not work: Compose merges
those maps deeply, the nested device reservation survives, and the daemon rejects the
container before it starts.

Everything above the serving layer develops and verifies on a laptop, including auth,
validation, logging, streaming, the UI, the tests, and CI. The queue-depth and KV-cache
behaviour is the only part that needs real hardware.

## How the pieces fit

### vllm

The official `vllm/vllm-openai` image, pinned to a tag, with no custom Dockerfile. There
is nothing to add. vLLM already exposes an OpenAI-compatible server, and a wrapper around
it would only be a place for bugs to live.

The flags that matter:

`--max-num-seqs=4` caps how many sequences run in a single forward pass. This is set
deliberately low. A realistic value would be 32 or higher, but at 32 a small burst never
queues and the dashboard stays flat, which hides the exact behaviour the project exists
to show. The startup log reports that the KV cache could hold 13.23 concurrent sequences
at this context length, so the queue that forms during a load test is a configuration
limit and not a memory limit. That distinction is the whole demonstration.

`--max-model-len=8192` caps the context window. Qwen2.5-7B defaults to 32k, which on a
24GB card leaves almost nothing for KV cache and can stop vLLM from starting at all. 8192
is plenty for chat and leaves 5.79 GiB of cache.

`--gpu-memory-utilization=0.90` is vLLM's own default, kept explicit so it is visible and
tunable when a box has something else holding VRAM.

`--disable-access-log-for-endpoints=/health,/metrics` stops a Prometheus scrape every
5 seconds from drowning the logs.

The service also gets `ipc: host`, which vLLM needs for its shared memory, and a named
volume for the Hugging Face cache so weights survive a restart.

### api

FastAPI, and the only component that talks to vLLM.

Auth is a single shared key in the `X-API-Key` header, compared with
`secrets.compare_digest` so a wrong key cannot be recovered by timing. One static key is
the right scope for a demo with one trusted client and the wrong scope for anything with
real users, which the limits section says plainly.

Auth is applied per route, not globally. `/health` and `/metrics` are deliberately open.
Putting the key on everything would have silently broken two things: Prometheus scraping
would 401 and leave every panel empty with no error anywhere, and the compose healthcheck
would fail, so `api` would never report healthy and `ui` would never start. Both failures
look like something else entirely.

Validation is Pydantic with real bounds on `max_tokens` and `temperature`, plus a
character cap on the whole conversation that returns 413 rather than forwarding an
oversized prompt to the GPU.

The streaming proxy uses `httpx.AsyncClient` with `connect=10, read=None`. A read timeout
would kill long generations mid-stream. The handler pulls the first chunk with
`await anext(stream)` before returning the response, so an upstream that is down produces
a real 502 instead of a 200 with an empty body. Failures after the first byte cannot
change the status code, so those are emitted as a structured SSE error event the UI knows
how to render.

### ui

Streamlit, calling the api service and never vLLM directly, so the auth and validation
and logging layer is always in the path. Conversation history lives in
`st.session_state` and is trimmed to a fixed number of turns before each request.

It fails fast on a missing API key at import rather than presenting a chat box that
cannot work, and it maps upstream status codes to specific messages: 401 says the key is
wrong, 413 says the conversation is too long, 502 says the model server is unreachable. A
generic "something went wrong" would be easier to write and useless to debug.

### metrics

Prometheus scrapes both vLLM and the api. Grafana's datasource and dashboard are both
provisioned from files on disk, so `docker compose up` produces a working dashboard with
nothing to click. A dashboard configured by hand fails silently on a fresh machine, since
every panel simply renders empty and there is no error to chase.

Five panels:

| Panel | Query subject | What it shows |
|---|---|---|
| Request queue depth | `num_requests_running`, `num_requests_waiting` | continuous batching, made visible |
| Time to first token | `time_to_first_token_seconds_bucket` | p50 and p95, rising under queueing |
| Token throughput | `generation_tokens_total`, `prompt_tokens_total` | tokens per second, generation and prefill |
| GPU KV cache utilisation | `kv_cache_usage_perc` | PagedAttention's block accounting |
| Application layer request rate | `http_requests_total` | 2xx, 4xx and 5xx from FastAPI |

The KV cache panel queries `vllm:kv_cache_usage_perc or vllm:gpu_cache_usage_perc`
because vLLM renamed that metric between versions, and the `or` operator makes the panel
survive either name.

## Watching it work

A single chat session never queues, so the dashboard stays flat and the interesting
behaviour is invisible. Force a queue:

```bash
docker compose exec api python3 /app/loadtest.py --concurrency 12 --requests 150 --max-tokens 400
```

Run it inside the api container. The api publishes no host port, so
`http://localhost:8080` does not resolve from the box's shell, and the script reads
`API_KEY` from the container's own environment, so passing `"$API_KEY"` from your shell
would expand to an empty string.

Set concurrency above `VLLM_MAX_NUM_SEQS` so more requests arrive than there are slots.
On the queue depth panel, `waiting` climbs while `running` pins at the cap. Throughput
should hold roughly flat through the burst instead of collapsing, which is continuous
batching absorbing concurrency instead of serialising it.

Use a run long enough to produce a plateau rather than a spike. A 30 second burst inside
a 15 minute window draws a narrow spike that cannot demonstrate flatness, and it leaves
the latency histogram with so few samples that Grafana draws a straight line between two
distant points. That line is interpolation, not measurement.

## Security model

No service is published to `0.0.0.0`. On a public-IP GPU box that would mean anyone who
finds the address can hit vLLM directly, bypassing the entire auth and validation layer,
and burn a GPU you are paying for by the minute. Streamlit has no login of its own, so
publishing it would be the same problem behind a nicer interface.

`docker compose ps` on a running stack shows the boundary directly. `vllm` and
`prometheus` show a bare `8000/tcp` and `9090/tcp` with no host binding at all, while
`ui` and `grafana` bind to `127.0.0.1` only. Everything is reached over an SSH tunnel.

`.env` is gitignored and never committed. `.env.example` ships with `API_KEY`,
`POSTGRES_PASSWORD`, `API_DB_PASSWORD`, `CURATOR_DB_PASSWORD` and `GF_SECURITY_ADMIN_PASSWORD` empty, and compose uses `${VAR:?}` so an empty value stops
startup with a readable message instead of booting a stack with no password. That guard
is also why CI supplies throwaway values for its compose validation job.

## Tests and CI

36 tests, 29 for the api layer and 7 for the UI. Five CI jobs on every push, covering
ruff, mypy in strict mode, both test suites, both image builds, and compose validation.

The auth tests include one that cannot be written with an HTTP client, because HTTP
clients refuse to send the header that triggers it. It calls the dependency directly:

```python
async def test_non_ascii_key_is_rejected_not_crashed() -> None:
    with pytest.raises(HTTPException) as exc:
        await require_api_key("caf\xe9")
    assert exc.value.status_code == 401
```

That test exists because of a real bug, described below.

## What broke, and what it taught

A repo that only shows the finished state teaches nothing about how it got there.

A wrong API key returned HTTP 500 instead of 401. `secrets.compare_digest` raises
`TypeError` on `str` arguments containing non-ASCII characters, with the message
"comparing strings with non-ASCII characters is not supported". Starlette decodes inbound
headers as latin-1 per the ASGI specification, so a client sending a raw high byte in
`X-API-Key` produced a decoded string that `compare_digest` refused to compare, and the
exception escaped as a 500 with a traceback. An attacker probing auth learns more from a
500 than from a 401. The fix compares bytes instead of strings, which carries no such
restriction and is still constant time. It was caught in code review and confirmed over a
raw socket before being fixed.

`deploy: {}` does not disable a GPU reservation. Compose merges override files deeply, so
the nested `devices` list survived and the daemon kept rejecting the container on a Mac.
Compose 2.24 added the `!reset` tag for this case, and the local overlay uses it to drop
the whole `vllm` service.

A YAML file can be broken by a colon inside a shell default. `${API_KEY:?generate with:
openssl rand -hex 32}` fails to parse, because `: ` inside an unquoted scalar starts a
mapping. Quoting the value fixes it.

The runbook was wrong in a way that would have cost real money. An earlier version told
you to run `docker compose up` on a standard Vast.ai instance. Those are containers, and
Compose is a VM-only feature there. The failure would have arrived after paying for a
15GB download.

Documentation drifts from code silently. Three load-test commands in this repo were wrong
at various points. One pointed at `/tmp/loadtest.py` when compose mounts the file at
`/app/loadtest.py`. One passed `--api-key "$API_KEY"` from a shell that never reads
`.env`. One targeted `http://localhost:8080` from a host where that port is deliberately
unpublished. All three would have failed at the exact moment of recording a demo.
Commands in documentation are code, and nothing in CI checks them.

## Known limits

Worth being direct about, since the demo does not prove any of it.

One shared static API key, with no per-user identity, no rotation, and no revocation.
This is the first thing that would need to change for anything real.

No rate limiting and no quotas. A single client can occupy every batch slot indefinitely.

No cost ceiling. Nothing in the stack stops a runaway loop from generating tokens until
the rented box is stopped by hand.

One model on one GPU, with no tensor parallelism and no horizontal scaling. The compose
file assumes a single machine.

Load has been synthetic and brief. There is no evidence here about sustained traffic,
memory behaviour over hours, or recovery from a mid-flight GPU fault.

Conversation history lives in browser session state, so it is lost on refresh and never
shared across devices.

Traces store whole conversations in plain text, with no redaction, no retention policy,
and no deletion path. That is acceptable for a single-operator demo and is the first
thing that would have to change for anything else.

## Cost

The box bills by the minute, so shutdown is part of the procedure.

| Action | Command | Effect |
|---|---|---|
| Start | `docker compose up -d` | first boot 5 to 10 minutes |
| Stop containers | `docker compose down` | box still billing |
| Free the disk | `docker compose down -v` | deletes cached weights, next start re-downloads 15GB |
| Stop the box after a run (Vast) | `scripts/run-then-stop.sh make loop` | GPU billing ends, storage is still billed |
| Stop paying | destroy or stop the instance in the provider console | destroying is the only step that ends all billing |

Volume behaviour differs by provider, and getting it wrong means downloading the model
again. On Vast, destroying an instance destroys its disk. RunPod network volumes survive
a stop. On AWS, EBS survives a stop and dies on a terminate, and a stopped instance still
bills for storage but not for the GPU. Spot and preemptible instances can lose the volume
at any time.

A verification session on a community RTX 3090 costs well under two dollars, including
the first download.

### Gated models

Qwen2.5-7B-Instruct is ungated, so nothing extra is needed. To serve a gated model such
as Llama, create a Hugging Face account, accept the license on the model page, generate a
read token, and put it in `.env` as `HF_TOKEN`. vLLM pulls and caches the weights itself.

## Documentation

- [Architecture](docs/architecture.md), request flow, failure behaviour, security boundary
- [Trace store](docs/trace-store.md), what each request records, how it fails, how to query it
- [Measurements](docs/measurements.md), every number with its source, what is spec vs contribution, what to measure next
- [Pipeline plan](docs/pipeline-plan.md), the fine-tuning loop as sprints and stories
- [Run registry](docs/run-registry.md), what trained on what, what the gate said, what is served
- [GPU handoff](docs/gpu-handoff.md), why training stops serving and how it comes back
- [Loop dashboard](docs/loop-dashboard.md), the panels and where their numbers come from
- Stage docs: [curate](pipeline/curate/README.md), [train](pipeline/train/README.md), [gate](pipeline/gate/README.md), [serve](pipeline/serve/README.md)
- [Spike findings](docs/spikes/), the three measurements the plan rests on
- [GPU box runbook](docs/gpu-box-runbook.md), provision, verify, record, tear down
- [Command reference](docs/commands.md), every command, grouped by where you run it
- [Published pages](docs/artifacts.md), hosted companions to the docs above

## License

MIT
