"""Train 03's sprint tasks with 02's trainer (train_jumps.py): a checkpoint every N iterations
from 0 to the end, each with an ONNX export, a probe check and a metrics row.

Runs in microduck_rl's venv (rfs_duck_tasks and rfs_sprint_tasks are installed there editable):

  P=projects/01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P projects/03-duck-sprint-jump/train_sprint.py --task sprint_any_1a0 --launch --dry-run
  $P projects/03-duck-sprint-jump/train_sprint.py --task sprint_any_1a0 --launch
  $P projects/03-duck-sprint-jump/train_sprint.py --export <run dir | run name> --task ...

Outputs: data/training/<task or run name>/iter_NNNN.onnx, iter_NNNN_probe.npz, exports.jsonl,
metrics.jsonl, and data/training/<run name>.log. Warm start: 01's VelStand (iteration 2999).
"""

import sys
from pathlib import Path

if not __package__:  # run by path: train_jumps --launch re-runs this file from the vendor folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.sprint"

from ..core.paths import HERE  # noqa: E402

sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
import train_jumps as tj  # noqa: E402

_SPRINT = dict(
    num_envs=4096,
    iterations=1500,
    every=100,  # 16 checkpoints: 0, 100, ..., 1400, 1499
    init_checkpoint=tj.VELSTAND_RUN / "model_2999.pt",
    warm_start=True,
)
TASKS = {
    "sprint_any_1a0": dict(
        _SPRINT,
        task_id="Rfs-Sprint-Any-MicroDuck",
        experiment="rfs_sprint_any",
        unit="duck-sprint-any-1a0",
        run_name="sprint_any_1a0_s42",
    ),
    "sprint_upright_1a0": dict(
        _SPRINT,
        task_id="Rfs-Sprint-Upright-MicroDuck",
        experiment="rfs_sprint_upright",
        unit="duck-sprint-upright-1a0",
        run_name="sprint_upright_1a0_s42",
    ),
    "sprint_any_1a75": dict(
        _SPRINT,
        task_id="Rfs-Sprint-Any-1A75-MicroDuck",
        experiment="rfs_sprint_any_1a75",
        unit="duck-sprint-any-1a75",
        run_name="sprint_any_1a75_s42",
    ),
}
DATA = HERE / "data" / "training"

if __name__ == "__main__":
    tj.configure(TASKS, DATA, Path(__file__))
    tj.main()
