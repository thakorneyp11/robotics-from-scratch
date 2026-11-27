# 03 · duck-sprint-jump

**Question:** can Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl) chain actions into one stunt: sprint for momentum, leap across the bridge gap from [02 · duck-jump](../02-duck-jump), land in any pose (a roll is fine), and stand back up?

**Status: exploring.** No training yet. The first two experiments measure what the duck can already do, using the policies that exist today, in 01's CPU BAM sim (`rfs-01-duck-brain`) at the real robot's 1.0 A servo current limit:

- `sprint.py`: the fastest forward speed of every walk policy we have, and the time and distance it takes to reach it. Four policies; forward commands from 0.2 to 1.0 m/s; 1.0 A and no limit; both sim settings; 3 seeds.
- `momentum.py`: does a forward roll (Pollen's `roulade.onnx`) or a leap (02's 1.0 A gap policy) at the end of a run-up add forward speed? Each run is compared with the same seed carrying on without the trick. `--trace` prints one trick phase by phase.

```bash
uv run --no-sync python sprint.py      # -> data/sprint.parquet + table
uv run --no-sync python momentum.py    # -> data/momentum.parquet + table
uv run --no-sync python momentum.py --trace standing roulade reference 0
```

`make demo P=03-duck-sprint-jump` is still the template's placeholder.
