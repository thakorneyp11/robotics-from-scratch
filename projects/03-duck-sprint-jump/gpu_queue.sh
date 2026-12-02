#!/usr/bin/env bash
# Run train_sprint.py TASKS one after another on the single GPU, each in its own systemd unit
# (train_sprint.py --launch), as 02's gpu_queue.sh. Waits for any active duck-* unit first.
#   projects/03-duck-sprint-jump/gpu_queue.sh sprint_any_1a0 sprint_upright_1a0 sprint_any_1a75
#   TRAIN=train_leap.py projects/03-duck-sprint-jump/gpu_queue.sh leap_any_1a0 leap_any_1a75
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
  "$PY" "$HERE/${TRAIN:-train_sprint.py}" --task $task --launch | tail -1
  sleep 60
done
while busy; do sleep 30; done
echo "$(date '+%F %T') queue done: $*"
