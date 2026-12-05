#!/usr/bin/env bash
# E3 / E4 checkpoint selection and report (fixed in data/STATE.md before the runs ended).
#   select: every exported checkpoint of RUN on the CPU phase-mixed grid at 25 cm, seeds
#           300-304 + 310-314 pooled (130 trials); best = most stayed (ties: the later iteration)
#   report: the chosen ONNX on fresh seeds 315-319 and 320-324 at 20 / 25 / 30 cm
#   projects/03-duck-sprint-jump/scripts/jump_spot_select.sh select leapspot2_1a75 [CURRENT]
#   projects/03-duck-sprint-jump/scripts/jump_spot_select.sh report leapspot2_1a75 ITER [CURRENT]
set -u
MODE=$1 RUN=$2
export PATH="$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the project folder
cd "$HERE" || exit 1
OUT=data/eval/$RUN
mkdir -p "$OUT"
grid() {  # ONNX WIDTH SEED0 NAME [CURRENT]
  local cur=()
  [ -n "${5:-}" ] && cur=(--current "$5")
  systemd-run --user --scope -q -p MemoryMax=10G uv run --no-sync python -m experiments.leap.leap_research lip \
    --procs 12 --onnx "$1" --width "$2" --seed0 "$3" --name "$4" "${cur[@]}"
}
if [ "$MODE" = select ]; then
  CUR=${3:-}
  LOG=$OUT/select.log
  echo "$(date '+%F %T') select $RUN current ${CUR:-1.75}" > "$LOG"
  for ONNX in data/training/$RUN/iter_[0-9]*.onnx; do
    IT=$(basename "$ONNX" .onnx)
    for S in 300 310; do
      echo "== $IT seeds $S" >> "$LOG"
      grid "$ONNX" 0.25 "$S" "sel_${RUN}_${IT}_s$S" "$CUR" | grep -E "GATE|at rest" >> "$LOG"
    done
  done
  echo "$(date '+%F %T') done" >> "$LOG"
else
  IT=$3 CUR=${4:-}
  ONNX=$(printf "data/training/%s/iter_%04d.onnx" "$RUN" "$IT")
  LOG=$OUT/report_it$IT.log
  echo "$(date '+%F %T') report $ONNX current ${CUR:-1.75}" > "$LOG"
  for W in 0.20 0.25 0.30; do
    for S in 315 320; do
      echo "== width $W seeds $S" >> "$LOG"
      grid "$ONNX" "$W" "$S" "rep_${RUN}_it${IT}_w${W}_s$S" "$CUR" | grep -E "GATE|at rest" \
        >> "$LOG"
    done
  done
  echo "$(date '+%F %T') done" >> "$LOG"
fi
