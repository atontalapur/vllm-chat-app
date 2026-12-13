#!/bin/sh
# Stage 3 with the GPU handoff: stop serving, train, start serving again.
#
#   make train            (this script, with the right compose files)
#
# Training and serving do not share the card (docs/gpu-handoff.md), so vLLM is
# stopped for the length of a training run. The order matters:
#
#   1. Ask the trigger whether there is anything to train on. This needs no
#      GPU, so a run with nothing to do never touches serving.
#   2. Note the card's memory with serving up, then stop vLLM.
#   3. Train.
#   4. Start vLLM and wait until it is healthy. This happens whether training
#      succeeded, failed or was interrupted.
#
# Training and serving cannot share a 24 GB card: measured in
# docs/spikes/s0-2-gpu-coresidency.md.
#
# vLLM is only started again if it was running before. A stack without a vllm
# service (LOCAL=1) skips steps 2 and 4.
#
# While vLLM is down the api stays up and answers chat requests with an
# upstream error. The last line printed is a JSON report with the downtime.
set -eu

COMPOSE="${COMPOSE:-docker compose}"
RUN="$COMPOSE --profile train run --rm -T --user $(id -u):$(id -g)"

mkdir -p "${DATA_PATH:-data}"
$COMPOSE --profile train build -q trainer >/dev/null

# 1. Anything to do? Exit 3 from the trigger means no.
code=0
$RUN --no-deps trainer python -m pipeline.train.trigger || code=$?
case "$code" in
  0) ;;
  3) exit 0 ;;
  *) exit "$code" ;;
esac

has_vllm=no
if $COMPOSE config --services | grep -qx vllm; then has_vllm=yes; fi
# Everything that is running now is what gets brought back, not vllm alone:
# the api waits on vllm's health, and a bare `start vllm` can leave it behind.
running_before=$($COMPOSE ps --status running --services | tr '\n' ' ')
was_up=no
if [ "$has_vllm" = yes ] && printf '%s\n' $running_before | grep -qx vllm; then
  was_up=yes
fi

# MiB in use on the first GPU, or nothing when there is no nvidia-smi.
vram_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || true
}

restored=no
restore() {
  [ "$restored" = no ] || return 0
  restored=yes
  if [ "$was_up" = yes ]; then
    echo "handoff: starting vllm and waiting for it to be healthy" >&2
    # shellcheck disable=SC2086
    $COMPOSE up -d --wait $running_before >&2
    # A restarted vLLM has lost its runtime-loaded adapters. Put the
    # served one back before reporting that serving is restored.
    $COMPOSE --profile pipeline run --rm -T pipeline python -m pipeline.serve.promote sync >&2
  fi
}
trap restore EXIT
trap 'exit 130' INT TERM

serving_vram=$(vram_used)
stopped_at=$(date +%s)
if [ "$was_up" = yes ]; then
  echo "handoff: stopping vllm" >&2
  $COMPOSE stop vllm >&2
fi
freed_vram=$(vram_used)

# 3. Train. The trigger runs again inside the job and agrees with step 1.
train_exit=0
$RUN trainer || train_exit=$?

# 4. Serving back, and healthy, before reporting anything.
restore
downtime=0
if [ "$was_up" = yes ]; then downtime=$(($(date +%s) - stopped_at)); fi

printf '{"stage": "handoff", "serving_stopped": "%s", "train_exit": %s, "serving_downtime_s": %s, "vram_mib_serving": %s, "vram_mib_after_stop": %s}\n' \
  "$was_up" "$train_exit" "$downtime" "${serving_vram:-null}" "${freed_vram:-null}"
exit "$train_exit"
