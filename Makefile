# One target per pipeline stage. `make help` lists them.
#
#   make up capture            on the GPU box
#   LOCAL=1 make up capture    on a laptop: no vLLM, Ollama stands in
#
# Stages are added by the stories that build them (docs/pipeline-plan.md).

SHELL := /bin/sh
.DEFAULT_GOAL := help

ifdef LOCAL
COMPOSE := docker compose -f docker-compose.yml -f docker-compose.local.yml
else
COMPOSE := docker compose
endif

# Pipeline jobs run in a throwaway api container on the compose network, with
# the repo mounted so they read the checked-in code and write results to the
# host. Same pattern as the eval baseline in docs/gpu-box-runbook.md. The api
# image already carries API_KEY, MODEL_ID and VLLM_BASE_URL.
JOB := $(COMPOSE) run --rm --no-deps --user "$$(id -u):$$(id -g)" \
	-e API_URL=http://api:8080 -v "$(CURDIR):/repo" -w /repo --entrypoint python3 api

BANK ?= pipeline/bank/worldcup-bank-v1.jsonl
EVAL_SET ?= pipeline/eval/worldcup-v1.jsonl
# Send only the first N bank prompts. Empty sends all of them.
CAPTURE_LIMIT ?=

.PHONY: help up down bank-check capture curate train gate promote rollback serving test lint

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

up: ## Start the stack and wait until the api is healthy
	@mkdir -p "$${DATA_PATH:-data}/adapters"
	$(COMPOSE) up -d --build --wait api ui prometheus grafana

down: ## Stop the stack, keeping its volumes
	$(COMPOSE) down

bank-check: ## Validate the prompt bank and its distance from the eval set
	python3 pipeline/bank/bank.py $(BANK) --eval-set $(EVAL_SET)

capture: bank-check ## Stage 1: replay the bank through the api and rate wrong answers down
	$(JOB) pipeline/capture/inject.py --bank $(BANK) --eval-set $(EVAL_SET) \
		$(if $(CAPTURE_LIMIT),--limit $(CAPTURE_LIMIT)) --out data/capture/last-run.json

# Runs as the calling user so datasets written to ./data belong to them, not
# to the image's uid.
PIPELINE := $(COMPOSE) --profile pipeline run --rm --user "$$(id -u):$$(id -g)" pipeline python -m

curate: ## Stage 2: failed traces in, a versioned dataset and held-out set out
	@mkdir -p "$${DATA_PATH:-data}"
	$(COMPOSE) --profile pipeline build -q pipeline
	$(PIPELINE) pipeline.curate.select
	$(PIPELINE) pipeline.curate.quality
	$(PIPELINE) pipeline.curate.dedupe
	$(PIPELINE) pipeline.curate.contaminate
	$(PIPELINE) pipeline.curate.correct
	$(PIPELINE) pipeline.curate.export

train: ## Stage 3: stop serving, train a LoRA adapter, restart serving. Only when TRAIN_MIN_EXAMPLES are new (FORCE=1 to skip)
	COMPOSE="$(COMPOSE)" scripts/train-handoff.sh

gate: ## Stage 4: score the newest adapter against what is served and record promote or reject
	$(COMPOSE) --profile pipeline build -q pipeline
	$(PIPELINE) pipeline.gate.run

promote: ## Stage 5: serve the adapter the gate just passed, if it passed
	$(PIPELINE) pipeline.serve.promote promote

rollback: ## Serve what was served before the last change. No restart
	$(PIPELINE) pipeline.serve.promote rollback

serving: ## Say what is served, and load it into vllm if a restart dropped it
	$(PIPELINE) pipeline.serve.promote sync

test: ## Run every test suite
	cd api && uv run pytest -q
	cd ui && uv run pytest -q
	uvx --with pytest --from pytest pytest pipeline/tests -q

lint: ## Lint, format check and type check
	uvx ruff@0.14.2 check .
	uvx ruff@0.14.2 format --check .
	cd api && uv run mypy app
