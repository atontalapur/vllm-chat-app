#!/bin/sh
# Run a command on a rented Vast.ai box, then stop the box so it stops billing
# for the GPU.
#
#   TRAIN_EPOCHS=6 scripts/run-then-stop.sh make loop      (inside tmux)
#
# The box is stopped whether the command succeeds, fails or runs past
# MAX_HOURS. It is stopped, not destroyed: the disk survives and storage is
# still billed. Vast can rent the GPU to someone else in the meantime, so a
# stopped box may not start again. GRACE_MIN is the time to copy results off
# first.
#
#   MAX_HOURS   give up on the command after this long (default 6)
#   GRACE_MIN   wait this long between the command ending and the stop (default 30)
#
# Ctrl-C cancels the stop, during the command or the wait. Losing the terminal
# does not cancel it, but can end the command early, so use tmux.
#
# The id and key are the ones Vast puts on every instance. The key only works
# for that instance.
set -u

MAX_HOURS="${MAX_HOURS:-6}"
GRACE_MIN="${GRACE_MIN:-30}"
RETRY_S="${RETRY_S:-30}" # Vast rate limits at about one call per 3 s
TRIES=10
ENV_FILE="${VAST_ENV_FILE:-/etc/environment}"

say() { echo "run-then-stop: $*" >&2; }

if [ $# -eq 0 ]; then
  say "usage: scripts/run-then-stop.sh <command> [args]"
  exit 2
fi
for n in "$MAX_HOURS" "$GRACE_MIN"; do
  case "$n" in
    '' | *[!0-9]*) say "MAX_HOURS and GRACE_MIN must be whole numbers"; exit 2 ;;
  esac
done
# `timeout 0` means no limit.
[ "$MAX_HOURS" -gt 0 ] || { say "MAX_HOURS must be at least 1"; exit 2; }

# An SSH session does not always have these exported.
from_env_file() {
  sed -n "s/^$1=//p" "$ENV_FILE" 2>/dev/null | tail -1 | tr -d "\"'"
}
id="${CONTAINER_ID:-$(from_env_file CONTAINER_ID)}"
key="${CONTAINER_API_KEY:-$(from_env_file CONTAINER_API_KEY)}"
if [ -z "$id" ] || [ -z "$key" ]; then
  say "no CONTAINER_ID or CONTAINER_API_KEY, so this box cannot stop itself. Nothing was run."
  exit 2
fi

# The key goes in on stdin, so it does not show in the process list.
set_state() {
  printf 'header = "Authorization: Bearer %s"\n' "$key" |
    curl -sS -m 30 -K - -X PUT -H 'Content-Type: application/json' \
      -d "{\"state\": \"$1\"}" "https://console.vast.ai/api/v0/instances/$id/" |
    grep -Eq '"success": *true'
}

# Starting a running box changes nothing, so it checks the key and id now
# instead of hours later.
if ! set_state running; then
  say "Vast did not accept this box's key. Nothing was run."
  exit 2
fi

trap '' HUP
trap 'say "cancelled. THE BOX IS STILL RUNNING AND BILLING."; exit 130' INT TERM

say "box $id will stop $GRACE_MIN min after this ends, or after $MAX_HOURS h: $*"
# --foreground: compose needs the terminal, and Ctrl-C has to reach the command.
code=0
timeout --foreground -k 60 "${MAX_HOURS}h" "$@" || code=$?
[ "$code" -ne 124 ] || say "ended early: past the $MAX_HOURS h limit, or the terminal was lost"

say "command exited $code. Stopping box $id in $GRACE_MIN min. Ctrl-C keeps it running."
sleep $((GRACE_MIN * 60))

i=1
while [ "$i" -le "$TRIES" ]; do
  if set_state stopped; then
    say "box $id is stopping. Storage is still billed until you destroy it."
    exit "$code"
  fi
  say "stop request $i of $TRIES failed"
  [ "$i" -eq "$TRIES" ] || sleep "$RETRY_S"
  i=$((i + 1))
done
say "COULD NOT STOP THE BOX. It is still billing: stop it in the Vast console."
exit 1
