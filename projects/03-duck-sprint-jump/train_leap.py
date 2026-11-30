"""Train 03's leap tasks with 02's trainer (train_jumps.py): a checkpoint every N iterations from
0 to the end, each with an ONNX export, a probe check and a metrics row.

Runs in microduck_rl's venv (rfs_duck_tasks and rfs_sprint_tasks are installed there editable),
after record_bank.py has written the task's bank:

  P=projects/01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P projects/03-duck-sprint-jump/train_leap.py --task leap_upright_1a0 --launch --dry-run
  $P projects/03-duck-sprint-jump/train_leap.py --task leap_upright_1a0 --launch

The leapjump_* tasks (reward v3, the real jump) warm-start from the trained v2 leap of the same
run-up instead (rfs_leap_any_1a75 / rfs_leap_any model_1499.pt).

Each leap warm-starts from the sprint checkpoint it is chained to (record_bank.BANKS), so at
iteration 0 it is that sprint (reading the live distance in slot 51, which the sprint never
saw: the iteration-0 baseline proper is the sprint with that slot zeroed, eval_leap.py).
Outputs: data/training/<task or run name>/iter_NNNN.onnx, iter_NNNN_probe.npz, exports.jsonl,
metrics.jsonl, and data/training/<run name>.log.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
sys.path.insert(0, str(HERE))
import record_bank as rb  # noqa: E402
import train_jumps as tj  # noqa: E402

_LEAP = dict(num_envs=4096, iterations=1500, every=100, warm_start=True)


def leap_ckpt(experiment: str, it: int = 1499) -> Path:
    """The one trained v2 leap checkpoint logs/rsl_rl/<experiment>/*/model_<it>.pt."""
    hits = sorted((rb.LOGS / experiment).glob(f"*/model_{it}.pt"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{experiment} model_{it}.pt: {hits}")
    return hits[0]


TASKS = {
    "leap_upright_1a0": dict(
        _LEAP,
        task_id="Rfs-Leap-Upright-MicroDuck",
        experiment="rfs_leap_upright",
        unit="duck-leap-upright-1a0",
        run_name="leap_upright_1a0_s42",
        init_checkpoint=rb.sprint_ckpt("upright_1a0"),
    ),
    "leap_any_1a0": dict(
        _LEAP,
        task_id="Rfs-Leap-Any-MicroDuck",
        experiment="rfs_leap_any",
        unit="duck-leap-any-1a0",
        run_name="leap_any_1a0_s42",
        init_checkpoint=rb.sprint_ckpt("any_1a0"),
    ),
    "leap_any_1a75": dict(
        _LEAP,
        task_id="Rfs-Leap-Any-1A75-MicroDuck",
        experiment="rfs_leap_any_1a75",
        unit="duck-leap-any-1a75",
        run_name="leap_any_1a75_s42",
        init_checkpoint=rb.sprint_ckpt("any_1a75"),
    ),
    # reward v3, the real jump: warm-started from the trained v2 leap of the same run-up
    "leapjump_1a75": dict(
        _LEAP,
        task_id="Rfs-LeapJump-1A75-MicroDuck",
        experiment="rfs_leapjump_1a75",
        unit="duck-leapjump-1a75",
        run_name="leapjump_1a75_s42",
        init_checkpoint=leap_ckpt("rfs_leap_any_1a75"),
    ),
    # E1 (2026-11-30): v3 (pilot-3 config, no imitation) + the take-off spot reward
    "leapspot_1a75": dict(
        _LEAP,
        task_id="Rfs-LeapSpot-1A75-MicroDuck",
        experiment="rfs_leapspot_1a75",
        unit="duck-leapspot-1a75",
        run_name="leapspot_1a75_s42",
        init_checkpoint=leap_ckpt("rfs_leap_any_1a75"),
    ),
    "leapjump_1a0": dict(
        _LEAP,
        task_id="Rfs-LeapJump-MicroDuck",
        experiment="rfs_leapjump_1a0",
        unit="duck-leapjump-1a0",
        run_name="leapjump_1a0_s42",
        init_checkpoint=leap_ckpt("rfs_leap_any"),
    ),
}
DATA = HERE / "data" / "training"

if __name__ == "__main__":
    tj.configure(TASKS, DATA, Path(__file__))
    tj.main()
