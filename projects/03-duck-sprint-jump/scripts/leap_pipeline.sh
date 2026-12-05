#!/usr/bin/env bash
# After a leap run's training unit ends: CPU checkpoint selection (leap_results --cpu), the
# feasibility table and planner trials on its best checkpoint (feasibility.py), then the GPU
# width grid over every checkpoint (eval_leap.py grid, with iteration 0 zeroed as the baseline).
#   projects/03-duck-sprint-jump/scripts/leap_pipeline.sh leap_upright_1a0 duck-leap-upright-1a0 rfs_leap_upright
set -u
RUN=$1 UNIT=$2 EXP=$3
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the project folder
PY="$HERE/../01-duck-brain/vendor/microduck_rl/.venv/bin/python"
cd "$HERE" || exit 1
# the run's last export (written after training) and its unit gone: the run is finished
until [ -f "data/training/$RUN/iter_1499.onnx" ] && ! systemctl --user is-active --quiet "$UNIT"; do
  sleep 60
done
echo "$(date '+%F %T') $RUN: CPU selection"
systemd-run --user --scope -q -p MemoryMax=20G uv run --no-sync python -m experiments.leap.leap_results --cpu \
  --runs "$RUN" > "data/leap/results_$RUN.txt" 2>&1
BEST=$(uv run --no-sync python -c "import json;print(json.load(open('data/leap/results.json'))['$RUN']['best'])")
echo "$(date '+%F %T') $RUN: best $BEST; feasibility table + planner trials"
systemd-run --user --scope -q -p MemoryMax=20G uv run --no-sync python -m experiments.leap.feasibility table \
  --run "$RUN" --iter "$BEST" > "data/leap/feasibility_$RUN.txt" 2>&1
systemd-run --user --scope -q -p MemoryMax=20G uv run --no-sync python -m experiments.leap.feasibility trials \
  --run "$RUN" --iter "$BEST" >> "data/leap/feasibility_$RUN.txt" 2>&1
RUNDIR=$(ls -d "$HERE/../01-duck-brain/vendor/microduck_rl/logs/rsl_rl/$EXP"/*_"${RUN}_s42" | tail -1)
ITERS=$(ls "$RUNDIR" | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | tr '\n' ' ')
# never next to a training run: on 2026-11-28 a grid eval building its env while the next
# leap run started training deadlocked both (training stuck at iteration 2 for 25 h)
while systemctl --user list-units --type=service --state=active --plain --no-legend 'duck-leap-*' \
    | grep -q .; do sleep 60; done
echo "$(date '+%F %T') $RUN: GPU grid over $ITERS"
systemd-run --user --scope -q -p MemoryMax=16G "$PY" -m experiments.leap.eval_leap grid --task "$RUN" --run "$RUNDIR" \
  --iters $ITERS --zero-iters 0 --out "data/eval/$RUN" > "data/leap/gpu_$RUN.txt" 2>&1
echo "$(date '+%F %T') $RUN: done"
