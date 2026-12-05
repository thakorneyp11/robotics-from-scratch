#!/usr/bin/env bash
# E1 gate (fixed in data/STATE.md before the pilot ran): after the leapspot unit ends,
# (a) the GPU width grid over its checkpoints (eval_leap.py grid, iteration 0 = the warm-started
# v2 leap), (b) the CPU phase-mixed grid (leap_research.py lip: run-up 1.200-1.260 m step 5 mm x
# seeds 300-304 = 65 trials, as-trained, 1.75 A) at 25 cm on the last and the iteration-0 ONNX.
#   projects/03-duck-sprint-jump/scripts/jump_spot_gate.sh leapspot_1a75_pilot
# PASS = stayed >= 16/65 AND up take-offs with x0 in [2, 5) cm >= 16/65 AND no NaN.
set -u
RUN=$1 TASK=${2:-leapspot_1a75} WIDTH=${3:-0.25}
export PATH="$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the project folder
PY="$HERE/../01-duck-brain/vendor/microduck_rl/.venv/bin/python"
cd "$HERE" || exit 1
while systemctl --user list-units --type=service --state=active --plain --no-legend 'duck-leap*' \
    | grep -q .; do sleep 30; done
RUNDIR=$(ls -d "$HERE"/../01-duck-brain/vendor/microduck_rl/logs/rsl_rl/rfs_leapspot*/*_"$RUN" | tail -1)
[ -n "$RUNDIR" ] || { echo "no run dir for $RUN" >&2; exit 1; }
ITERS=$(ls "$RUNDIR" | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | tr '\n' ' ')
LAST=$(echo $ITERS | awk '{print $NF}')
OUT=data/eval/$RUN
mkdir -p "$OUT"
echo "$(date '+%F %T') GPU grid over $ITERS" > "$OUT/gate.log"
systemd-run --user --scope -q -p MemoryMax=20G "$PY" -m experiments.leap.eval_leap grid --task "$TASK" \
  --run "$RUNDIR" --iters $ITERS --out "$OUT" >> "$OUT/gate.log" 2>&1
for IT in "$LAST" 0 init; do  # init = the warm start before any update (train_leap.py)
  if [ "$IT" = init ]; then
    ONNX="data/training/$RUN/iter_init.onnx"
    [ -f "$ONNX" ] || continue
  else
    ONNX=$(printf "data/training/%s/iter_%04d.onnx" "$RUN" "$IT")
  fi
  echo "$(date '+%F %T') CPU phase-mixed grid at $WIDTH m, iteration $IT" >> "$OUT/gate.log"
  systemd-run --user --scope -q -p MemoryMax=10G uv run --no-sync python -m experiments.leap.leap_research lip \
    --procs 12 --onnx "$ONNX" --width "$WIDTH" --name "spot_${RUN}_it${IT}_w${WIDTH}" \
    >> "$OUT/gate.log" 2>&1
done
echo "$(date '+%F %T') done" >> "$OUT/gate.log"
