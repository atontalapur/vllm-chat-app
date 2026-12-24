# Command reference

Every command needed to run this stack, grouped by where you type it.

**The single most common mistake is running a command in the wrong place.** Check first:

```bash
hostname
```

`ubuntu` (or whatever the box is called) means you are on the GPU box. Your Mac's name
means you are local. Nothing in the Docker sections works on a Mac.

---

## 1. SSH

Every rental gets a new IP and port, so put them in variables once per session rather
than retyping. On your Mac:

```bash
export BOX=root@77.104.167.148     # from the SSH icon on the instance card
export BOXPORT=41494
```

### Connect

```bash
ssh -p $BOXPORT $BOX
```

### Connect with the tunnels (this is the one you usually want)

```bash
ssh -p $BOXPORT -L 8501:localhost:8501 -L 3000:localhost:3000 $BOX
```

Then in your browser:

- chat — <http://localhost:8501>
- dashboard — <http://localhost:3000> (`admin` / `GF_SECURITY_ADMIN_PASSWORD` from `.env`)

The tunnel lives only as long as that terminal tab. Close it and both pages go dead.
Nothing is exposed to the internet, which is deliberate: Streamlit has no login, and an
open GPU on a public IP is someone else's free compute at your expense.

If port 3000 is already taken on your Mac, ssh prints `bind: Address already in use`.
Use a different local port; only the left-hand number changes:

```bash
ssh -p $BOXPORT -L 8501:localhost:8501 -L 3001:localhost:3000 $BOX
```

### Leave

`exit`, or Ctrl+D. **This does not stop billing** — see section 7.

### Keys

Vast has no password login. Public key first, or SSH is refused.

```bash
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519 -C "vast" -f ~/.ssh/id_ed25519
pbcopy < ~/.ssh/id_ed25519.pub
```

Paste it into the Vast console:

- **before renting** — Keys → SSH Keys → + New. Applies to every future instance.
- **already rented** — Instances → the SSH key button on the instance card. Account
  keys do not reach instances that already exist, which is the usual cause of
  `Permission denied (publickey)`.

### Copy files off the box

```bash
scp -P $BOXPORT $BOX:/root/vllm-chat-app/somefile.log .     # note: capital -P
```

---

## 2. First-time setup on a fresh box

Only needed once per rental. A bare Ubuntu VM has neither Docker nor the NVIDIA
container toolkit.

```bash
apt-get update && apt-get install -y git curl
curl -fsSL https://get.docker.com | sh

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
# --batch: without it gpg asks for a tty and fails when run over a non-interactive ssh.
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  > /etc/apt/sources.list.d/nvidia-container-toolkit.list
apt-get update && apt-get install -y nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
```

If apt fails with `Could not get lock /var/lib/dpkg/lock-frontend`, Ubuntu's
`unattended-upgrades` is holding it. Wait it out instead of forcing anything:

```bash
for i in $(seq 1 60); do
  apt-get install -y nvidia-container-toolkit && break
  echo "locked, retry $i in 10s"; sleep 10
done
```

The `nvidia` runtime being listed in `/etc/docker/daemon.json` does not mean the toolkit is
installed. Check with `nvidia-ctk --version`.

### Turn off automatic updates

Ubuntu can replace the NVIDIA driver in the middle of a run. Containers that are already up keep
working, but vLLM cannot start again after training. This stopped loop run 2.

```bash
systemctl disable --now apt-daily.timer apt-daily-upgrade.timer
# An update may already be running. Let it finish.
while [ "$(systemctl is-active apt-daily-upgrade.service)" = activating ]; do sleep 10; done
```

### The gate

```bash
nvidia-smi                                                        # host sees the GPU
docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu24.04 nvidia-smi   # containers do too
df -h /                                                           # need 70G+ free
```

If the container `nvidia-smi` prints your GPU, everything downstream works. If it does
not, stop and fix that first — nothing else will succeed.

Note the driver's **CUDA Version**. `VLLM_IMAGE_TAG=v0.28.0-cu129` (CUDA 12.9) works on
any r525+ driver. The bare `v0.28.0` tag is CUDA 13.0 and needs r580+.

### Clone and configure

```bash
git clone -b feat/vllm-chat-stack https://github.com/atontalapur/vllm-chat-app.git
cd vllm-chat-app
cp .env.example .env

sed -i "s|^API_KEY=.*|API_KEY=$(openssl rand -hex 32)|" .env
sed -i "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$(openssl rand -hex 16)|" .env
# Password for the api's INSERT-only trace-writing role. db-migrate refuses to
# run without it, which keeps api down, so generate it before the first start.
sed -i "s|^API_DB_PASSWORD=.*|API_DB_PASSWORD=$(openssl rand -hex 16)|" .env
sed -i "s|^CURATOR_DB_PASSWORD=.*|CURATOR_DB_PASSWORD=$(openssl rand -hex 16)|" .env
sed -i "s|^GF_SECURITY_ADMIN_PASSWORD=.*|GF_SECURITY_ADMIN_PASSWORD=$(openssl rand -hex 16)|" .env

grep -E '^(API_KEY|GF_SECURITY_ADMIN_PASSWORD)=' .env      # save the Grafana password
```

---

## 3. Running the stack

All from `~/vllm-chat-app` on the box.

| What | Command |
|---|---|
| Start (first time, builds images) | `docker compose up -d --build` |
| Start (later) | `docker compose up -d` |
| Stop, keep cached weights | `docker compose down` |
| Stop and **delete** cached weights | `docker compose down -v` |
| Restart one service | `docker compose restart vllm` |
| Rebuild one service after a code change | `docker compose up -d --build api` |
| What is running | `docker compose ps` |

First boot takes **5-10 minutes**: image pull, then ~15GB of weights, then load. It is
not hung. `api` and `ui` stay down until `vllm` reports healthy — that is the health
gate, not a failure.

Only use `down -v` when you are finished with the box for good. It throws away the
model and the next start re-downloads 15GB.

---

## 4. Watching and verifying

```bash
docker compose logs -f vllm          # follow one service, Ctrl+C to stop following
docker compose logs -f api
docker compose logs --tail=50 ui     # last 50 lines, no follow
docker compose ps                    # STATUS: starting -> healthy
watch docker compose ps              # same, refreshing
```

Health and reachability. These run *inside* containers because neither `vllm` nor `api`
publishes a port to the host:

```bash
# vLLM is serving the model
docker compose exec vllm python3 -c "import urllib.request;print(urllib.request.urlopen('http://localhost:8000/v1/models').read().decode())"

# the app layer is alive
docker compose exec api python3 -c "import urllib.request;print(urllib.request.urlopen('http://localhost:8080/health').read().decode())"

# the metrics that drive the dashboard
docker compose exec vllm python3 -c "import urllib.request;print(urllib.request.urlopen('http://localhost:8000/metrics').read().decode())" | grep -E '^vllm:(num_requests|generation_tokens|.*cache_usage|time_to_first_token)'
```

Expected metric names, all five dashboard panels:

```
vllm:num_requests_running
vllm:num_requests_waiting
vllm:kv_cache_usage_perc
vllm:generation_tokens_total
vllm:prompt_tokens_total
vllm:time_to_first_token_seconds_bucket
```

Verified present in vLLM 0.28.0. If a future version renames one, the fix is a one-line
edit to the matching `expr` in `metrics/grafana/dashboards/vllm.json`.

Shell inside a container when you need to poke around:

```bash
docker compose exec api sh
docker compose exec vllm bash
```

GPU usage live:

```bash
nvidia-smi
watch -n 1 nvidia-smi
```

### Traces

Every completed chat writes a row. `postgres` publishes no port, so query it from inside
the network. The api's own role cannot read — query as the owner.

```bash
# Is capture actually working? These two should move together.
docker compose exec postgres psql -U traces -d traces -tAc "SELECT count(*) FROM traces"
docker compose exec api python3 -c "import urllib.request;print(urllib.request.urlopen('http://localhost:8080/metrics').read().decode())" \
  | grep -E '^(traces_written_total|trace_write_failures_total|trace_drops_total|trace_queue_depth)'

# The last few, with the confidence proxy.
docker compose exec postgres psql -U traces -d traces -c \
  "SELECT request_id, created_at, n_tokens, round(mean_logprob::numeric,3) AS mean_lp,
          finish_reason, left(response, 50) AS preview
     FROM traces ORDER BY created_at DESC LIMIT 10"

# Did the api connect to the store at boot?
docker compose logs api | grep "trace store"
```

Expected on a healthy stack: `trace store ready` in the log, `traces_written_total`
climbing with traffic, both loss counters flat, `trace_queue_depth` at or near zero.

`traces_written_total` at zero with `trace_drops_total{reason="disabled"}` climbing means
the api never reached the store. Check `TRACE_DB_URL` and `API_DB_PASSWORD` in `.env`,
and that `db-migrate` applied `0002_api_writer_role.sql`:

```bash
docker compose exec postgres psql -U traces -d traces -tAc \
  "SELECT filename FROM schema_migrations ORDER BY filename"
```

Full reference, including what each column means and how to read the logprob numbers:
[docs/trace-store.md](trace-store.md).

---

## 5. The load test

```bash
docker compose exec api python3 /app/loadtest.py --concurrency 12 --requests 60
```

Longer run for a video take:

```bash
docker compose exec api python3 /app/loadtest.py --concurrency 12 --requests 120
```

Two things that look like bugs but are not:

- **No `--api-key` flag.** The script reads `API_KEY` from the api container's own
  environment. Passing `"$API_KEY"` from the box's shell expands to an empty string,
  because `.env` is read by Compose, not by your shell.
- **It must run inside the api container.** The api publishes no host port, so
  `http://localhost:8080` does not resolve from the box's shell.

Before recording, in Grafana: time range **Last 15 minutes**, refresh **5s**. The
default 6-hour window makes a 90-second burst invisible.

What the burst demonstrates, given `--concurrency 12` against `VLLM_MAX_NUM_SEQS=4`:

| Panel | What happens | Why |
|---|---|---|
| Request queue depth | `running` pins flat at 4, `waiting` climbs to ~8 | the batch cap, and the queue behind it |
| Token throughput | holds roughly flat | continuous batching absorbs concurrency instead of serialising it |
| Time to first token | p95 rises, then recovers | requests waiting their turn |
| KV cache | climbs with concurrent sequences | PagedAttention allocates blocks on demand |

If no queue forms, raise `--concurrency` or lower `VLLM_MAX_NUM_SEQS` in `.env` and
`docker compose restart vllm`.

---

## 6. When something breaks

| Symptom | Cause | Fix |
|---|---|---|
| `Permission denied (publickey)` | key not attached to *this* instance | Instances → SSH key button on the card |
| `bind: Address already in use` | local port taken | change the left-hand port: `-L 3001:localhost:3000` |
| `Could not get lock` on apt | unattended-upgrades | the retry loop in section 2 |
| `nvidia-ctk: command not found` | toolkit install lost the apt lock | rerun the install |
| `could not select device driver "nvidia"` | container toolkit not installed, even if `daemon.json` lists it | install it, section 2 |
| `Driver/library version mismatch` | an automatic update replaced the driver | turn updates off (section 2), then reboot the box |
| vLLM exits with a KV-cache error | context window too large for the card | lower `VLLM_MAX_MODEL_LEN` in `.env`, restart |
| vLLM OOMs at startup | other processes hold VRAM | lower `VLLM_GPU_MEMORY_UTILIZATION` to `0.85` |
| Dashboard panels empty | no traffic in the last minute, or wrong time range | send a chat message; set range to Last 15 minutes |
| Trace panels flat at zero | api not connected to the store | `docker compose logs api \| grep "trace store"` |
| `permission denied for table traces` | querying as `api_writer`, which may only INSERT | query as `-U traces`, the owner |
| db-migrate exits 1 on a fresh box | `API_DB_PASSWORD` or `CURATOR_DB_PASSWORD` unset in `.env` | `openssl rand -hex 16`, add it, `docker compose up -d` |
| UI shows a 502 banner | vLLM down or still loading | `docker compose ps`, then `logs -f vllm` |
| Chat page dead in browser | tunnel tab closed | reopen the `-L` ssh command |

`.env` changes only take effect on restart:

```bash
docker compose up -d          # picks up changed env for affected services
docker compose restart vllm   # or just the one
```

---

## 7. Teardown

### Stop the box when a run ends

On Vast, start long runs through this script, inside `tmux`:

```bash
scripts/run-then-stop.sh make loop
```

It stops the box 30 minutes after the command ends, whether the command worked or not, and
after 6 hours if it never ends. Change these with `GRACE_MIN` and `MAX_HOURS`. Ctrl-C cancels
the stop. Losing the terminal does not, but it can end the run early, which is why it needs
`tmux`.

Copy the results off during those 30 minutes. A stopped box keeps its disk, but Vast can rent
its GPU to someone else and then the box may not start again. Storage is billed until you
destroy it.

The script uses the key Vast puts on each instance, and checks it before running anything. It
makes one call at the start and then at most 10, 30 seconds apart, to stay under Vast's rate
limit. The stop has been tested against a stand-in for Vast's API, not yet on a real box, so
check the console the first time.

### By hand

```bash
docker compose down
```

Then **destroy or stop the instance in the Vast console**. Exiting SSH does not stop
billing, and neither does `docker compose down`.

Volume behaviour differs by provider, and getting it wrong costs a 15GB re-download:

- **Vast** — destroying the instance destroys its disk.
- **RunPod** — network volumes survive a stop.
- **AWS** — EBS survives *stop*, dies on *terminate*. A stopped instance still bills for
  storage, not for the GPU.
- **Spot / preemptible** — assume the volume can vanish at any time.

---

## 8. Local development on a Mac (no GPU)

vLLM needs CUDA and cannot run on Apple Silicon. The api only speaks the
OpenAI-compatible protocol, so Ollama stands in for vLLM locally.

```bash
ollama serve                # if not already running
ollama pull llama3.1

cp .env.example .env        # set API_KEY, then uncomment the two local lines
docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build
```

In `.env`:

```
VLLM_BASE_URL=http://host.docker.internal:11434/v1
LOCAL_MODEL_ID=llama3.1:latest
```

Open <http://localhost:8501>. No tunnel needed — it is already your machine.

Use a **non-reasoning** model. Reasoning models stream deltas with a `reasoning` field
and empty `content`, so a content-only UI renders nothing until reasoning finishes,
which is indistinguishable from a broken stream.

Everything above the serving layer develops and verifies fully on the laptop. The
queue-depth and KV-cache dashboard is the one thing that needs real hardware.

### Tests and checks

```bash
cd api && uv run pytest && uv run mypy app && uv run ruff check .
cd ui  && uv run pytest && uv run ruff check .
docker compose config                  # validate compose without starting anything
```

---

## 9. Git

```bash
git status
git switch -c feat/some-change         # never commit on main
git add -p
git commit
git push -u origin feat/some-change
gh pr create --fill
gh pr checks                           # CI status
```

## Pipeline stages

One `make` target per stage of the fine-tuning loop. `make help` lists them. Prefix any of
them with `LOCAL=1` to run against the no-GPU overlay, where Ollama stands in for vLLM.

```bash
make up                      # start the stack and wait for the api to be healthy
make capture                 # stage 1: replay the prompt bank, rate wrong answers down
CAPTURE_LIMIT=12 make capture   # only the first 12 prompts
make curate                  # stage 2: failed traces in, a dataset and held-out set out
```

`make capture` is the synthetic user. It sends each prompt in
`pipeline/bank/worldcup-bank-v2.jsonl` through `/chat/stream`, has the rubric judge score
the answer against the bank item's claims, and posts a thumbs-down to `/feedback` for every
miss. Per-prompt outcomes land in `data/capture/last-run.json`. See
[pipeline/bank/README.md](../pipeline/bank/README.md).

Check what it left behind:

```bash
docker compose run --rm --entrypoint psql db-migrate -c \
  "SELECT count(*) AS traces, count(s.id) AS thumbs_down
   FROM traces t LEFT JOIN failure_signals s
     ON s.request_id = t.request_id AND s.kind = 'thumbs_down'"
```
