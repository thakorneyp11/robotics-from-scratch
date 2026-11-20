#!/usr/bin/env bash
# Run train_jumps.py TASKS one after another on the single GPU, each in its own systemd unit
# (train_jumps.py --launch). Waits for any unit named duck-* that is still training first.
#   projects/02-duck-jump/gpu_queue.sh onefoot_stand_1a0 onefoot_stand_1a75
# An entry may carry extra train_jumps.py flags (quote it):
#   gpu_queue.sh "jump_gap_1a0 --iterations 400 --every 100 --run-name jump_gap_1a0_pilot"
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../01-duck-brain/vendor/microduck_rl/.venv/bin/python"

busy() {
  systemctl --user list-units --type=service --state=active --plain --no-legend 'duck-*' \
    | grep -v duck-eval | grep -q .
}

for task in "$@"; do
  while busy; do sleep 30; done
  sleep 10
  while busy; do sleep 30; done
  echo "$(date '+%F %T') launch $task"
  # shellcheck disable=SC2086  # word-split on purpose: "task --flag value ..."
  "$PY" "$HERE/train_jumps.py" --task $task --launch | tail -1
  sleep 60
done
while busy; do sleep 30; done
echo "$(date '+%F %T') queue done: $*"
