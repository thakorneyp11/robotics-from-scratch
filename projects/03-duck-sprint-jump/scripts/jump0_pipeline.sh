#!/usr/bin/env bash
# Step 0 of the real jump, part B (CPU only): the trained leaps and the sprint scored as jumps,
# then per sprint the head-locked and head-free body-program searches and their width checks.
#   systemd-run --user --unit duck-jump0-run -p MemoryMax=16G \
#     projects/03-duck-sprint-jump/scripts/jump0_pipeline.sh
set -u
export PATH="$HOME/.local/bin:$PATH"  # systemd user units do not have uv on PATH
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the project folder
cd "$HERE" || exit 1
mkdir -p data/jump0
LOG=data/jump0/run.log
J="uv run --no-sync python -m experiments.jump.jump_ceiling"
if [ ! -f data/jump0/baseline.json ]; then
  echo "$(date '+%F %T') baseline" >> "$LOG"
  $J baseline --procs 16 > data/jump0/baseline.txt 2>&1
fi
for SP in any_1a0 any_1a75 upright_1a0; do
  for ARM in locked head; do
    echo "$(date '+%F %T') search $SP $ARM" >> "$LOG"
    $J run --sprint "$SP" --arm "$ARM" --procs 16 > "data/jump0/run_${SP}_${ARM}.log" 2>&1
    $J check --sprint "$SP" --arm "$ARM" --procs 16 > "data/jump0/check_${SP}_${ARM}.txt" 2>&1
  done
done
$J report > data/jump0/report.txt 2>&1
echo "$(date '+%F %T') done" >> "$LOG"
