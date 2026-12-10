#!/usr/bin/env bash
# Run train_race.py one racer after another on the single GPU, each in its own systemd unit
# (train_race.py --launch), as 03's gpu_queue.sh. Waits for any active desk-* unit first.
#   projects/11-desk-derby/scripts/gpu_queue.sh "laptop --pilot" "stapler --pilot"
#   projects/11-desk-derby/scripts/gpu_queue.sh laptop office_chair stapler
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the project folder
PY="$HERE/../01-duck-brain/vendor/microduck_rl/.venv/bin/python"
cd "$HERE" || exit 1

busy() {
  systemctl --user list-units --type=service --state=active --plain --no-legend 'desk-*' \
    | grep -v desk-queue | grep -q .
}

for job in "$@"; do
  while busy; do sleep 30; done
  sleep 10
  while busy; do sleep 30; done
  echo "$(date '+%F %T') launch $job"
  # shellcheck disable=SC2086  # word-split on purpose: "racer --flag value ..."
  "$PY" -m experiments.race.train_race --racer $job --launch | tail -1
  sleep 60
done
while busy; do sleep 30; done
echo "$(date '+%F %T') queue done: $*"
