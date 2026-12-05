#!/usr/bin/env bash
# Step 2 pilot gate (fixed 2026-11-30 before the pilot ran): after the leapjump pilot's unit
# ends, (a) the GPU width grid over its checkpoints (eval_leap.py grid: jumped / jumped_stayed
# per width, iteration 0 = the warm-started v2 leap), (b) the CPU chain (as-trained sim,
# standing at R 1.2 m, the owner's jump definition: chain probe) at 20 cm, 5 fresh seeds.
#   projects/03-duck-sprint-jump/scripts/jump_pilot_gate.sh leapjump_1a75_pilot leapjump_1a75 any_1a75
set -u
RUN=$1 TASK=$2 SPRINT=$3 RUNUP=${4:-1.2}
export PATH="$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the project folder
PY="$HERE/../01-duck-brain/vendor/microduck_rl/.venv/bin/python"
cd "$HERE" || exit 1
while systemctl --user list-units --type=service --state=active --plain --no-legend 'duck-leap*' \
    | grep -q .; do sleep 30; done
RUNDIR=$(ls -d "$HERE"/../01-duck-brain/vendor/microduck_rl/logs/rsl_rl/rfs_leapjump_*/*_"$RUN" | tail -1)
ITERS=$(ls "$RUNDIR" | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | tr '\n' ' ')
LAST=$(echo $ITERS | awk '{print $NF}')
OUT=data/eval/$RUN
mkdir -p "$OUT"
echo "$(date '+%F %T') GPU grid over $ITERS" > "$OUT/gate.log"
systemd-run --user --scope -q -p MemoryMax=20G "$PY" -m experiments.leap.eval_leap grid --task "$TASK" \
  --run "$RUNDIR" --iters $ITERS --out "$OUT" >> "$OUT/gate.log" 2>&1
echo "$(date '+%F %T') CPU chain at 20 cm, iteration $LAST" >> "$OUT/gate.log"
ONNX=$(printf "data/training/%s/iter_%04d.onnx" "$RUN" "$LAST")
systemd-run --user --scope -q -p MemoryMax=8G uv run --no-sync python - "$SPRINT" "$ONNX" "$RUNUP" \
  >> "$OUT/gate.log" 2>&1 <<'EOF'
import sys
from experiments.core import chain
from experiments.jump import jump_ceiling as J
sprint, onnx, runup = sys.argv[1], sys.argv[2], float(sys.argv[3])
path, amps = J.SPRINTS[sprint]
for w in (0.20, 0.25, 0.30):
    rows = []
    for s in J.CHECK_SEEDS:
        r = chain.run(chain.Trial(w, runup, path, onnx, "stand", amps, s, probe=True))["summary"]
        rows.append(r)
    k = lambda key: sum(bool(r.get(key)) for r in rows)  # noqa: E731
    med = sorted(r.get("jq_rise") or 0 for r in rows)[2]
    print(f"CPU R {runup} m, {int(w * 100)} cm ({onnx}): median rise {med * 100:.2f} cm, crossed {k('crossed')}/5, jump up {k('jq_up')}, "
          f"clean {k('jq_clean')}, jq_crossed {k('jq_crossed')}, jq_stayed {k('jq_stayed')}, "
          f"rise {[round(r.get('jq_rise') or 0, 3) for r in rows]}", flush=True)
EOF
echo "$(date '+%F %T') done" >> "$OUT/gate.log"
