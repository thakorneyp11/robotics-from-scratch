"""Train 03's leap tasks with 02's trainer (train_jumps.py): a checkpoint every N iterations from
0 to the end, each with an ONNX export, a probe check and a metrics row.

Runs in microduck_rl's venv (rfs_duck_tasks and rfs_sprint_tasks are installed there editable),
after record_bank.py has written the task's bank:

  cd projects/03-duck-sprint-jump; P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P -m experiments.leap.train_leap --task leap_upright_1a0 --launch --dry-run
  $P -m experiments.leap.train_leap --task leap_upright_1a0 --launch

The leapjump_* tasks (reward v3, the real jump) warm-start from the trained v2 leap of the same
run-up instead (rfs_leap_any_1a75 / rfs_leap_any model_1499.pt).

--critic-warmup N (default off): the first N PPO updates train the critic only (the actor, its
std and its obs normaliser frozen: rfs_sprint_tasks.tasks.warmup, the LeapSpot task's runner;
other tasks' runners ignore it). Every --foreground run also exports the warm-start weights
before any update as iter_init.onnx (rsl_rl saves model_0 after the first update).
--memory-max SIZE (--launch, default 02's 14G): the unit's MemoryMax (e.g. 12G).

Each leap warm-starts from the sprint checkpoint it is chained to (record_bank.BANKS), so at
iteration 0 it is that sprint (reading the live distance in slot 51, which the sprint never
saw: the iteration-0 baseline proper is the sprint with that slot zeroed, eval_leap.py).
Outputs: data/training/<task or run name>/iter_NNNN.onnx, iter_NNNN_probe.npz, exports.jsonl,
metrics.jsonl, and data/training/<run name>.log.
"""

import sys
from pathlib import Path

if not __package__:  # run by path: train_jumps --launch re-runs this file from the vendor folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.leap"

from ..core.paths import HERE  # noqa: E402

sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
import train_jumps as tj  # noqa: E402

from . import record_bank as rb  # noqa: E402

_LEAP = dict(num_envs=4096, iterations=1500, every=100, warm_start=True)


def leap_ckpt(experiment: str, it: int = 1499, run: str = "") -> Path:
    """The one trained leap checkpoint logs/rsl_rl/<experiment>/*<run>/model_<it>.pt."""
    hits = sorted((rb.LOGS / experiment).glob(f"*{run}/model_{it}.pt"))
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
    # E3 (owner 2026-12-01): leapspot v2 (20-30 cm rows, W_SPOT2 10), warm-started from spot
    # pilot 2's last checkpoint (13/65 stayed at 25 cm on the CPU grid)
    "leapspot2_1a75": dict(
        _LEAP,
        task_id="Rfs-LeapSpot2-1A75-MicroDuck",
        experiment="rfs_leapspot2_1a75",
        unit="duck-leapspot2-1a75",
        run_name="leapspot2_1a75_s42",
        init_checkpoint=leap_ckpt("rfs_leapspot_1a75", 349, "_leapspot_1a75_pilot2"),
    ),
    # Part 4 step 1a (owner 2026-12-03, "fix the landing, then roll"): E3 + land square
    # (jump_square, jump_past_lip, jump_twist), warm-started from E3's model_1500.pt (the
    # leapspot2_1a75 run's best, data/eval/leapspot2_1a75/best.json)
    "leapsquare_1a75": dict(
        _LEAP,
        task_id="Rfs-LeapSquare-1A75-MicroDuck",
        experiment="rfs_leapsquare_1a75",
        unit="duck-leapsquare-1a75",
        run_name="leapsquare_1a75_s42",
        init_checkpoint=leap_ckpt("rfs_leapspot2_1a75", 1500, "_leapspot2_1a75_s42"),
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
# DEMO ONLY (2.5 A, owner 2026-12-01): warm-started from the E3 best leapspot2_1a75 checkpoint,
# chosen by jump_spot_select.sh and recorded in data/eval/leapspot2_1a75/best.json (the task is
# listed only once that file exists)
E3_BEST = HERE / "data/eval/leapspot2_1a75/best.json"
if E3_BEST.exists():
    import json as _json

    _best = _json.loads(E3_BEST.read_text())["iteration"]
    TASKS["leapspot2_2a5_demo"] = dict(
        _LEAP,
        task_id="Rfs-LeapSpot2-2A5-Demo-MicroDuck",
        experiment="rfs_leapspot2_2a5_demo",
        unit="duck-leapspot2-2a5-demo",
        run_name="leapspot2_2a5_demo_s42",
        init_checkpoint=leap_ckpt("rfs_leapspot2_1a75", _best, "_leapspot2_1a75_s42"),
    )
WARMUP_ENV = "RFS_CRITIC_WARMUP"  # rfs_sprint_tasks.tasks.warmup.ENV_VAR (not imported: mjlab)


def pop_critic_warmup(argv: list[str]) -> int | None:
    """Remove `--critic-warmup N` from argv (02's trainer does not know it); N or None."""
    if "--critic-warmup" not in argv:
        return None
    i = argv.index("--critic-warmup")
    n = int(argv[i + 1])
    if n < 0:
        raise SystemExit("--critic-warmup N: N >= 0")
    del argv[i : i + 2]
    return n


def pop_memory_max(argv: list[str]) -> str | None:
    """Remove `--memory-max SIZE` (e.g. 12G) from argv; SIZE or None (02's default, 14G)."""
    if "--memory-max" not in argv:
        return None
    i = argv.index("--memory-max")
    size = argv[i + 1]
    del argv[i : i + 2]
    return size


class _SetenvSubprocess:
    """02's launch() builds the systemd-run command itself; this adds the warm-up to the unit's
    environment (the --foreground re-run inherits it, and so does the train subprocess) and, if
    given, replaces the unit's MemoryMax."""

    def __init__(self, sub, n: int | None, memory_max: str | None = None):
        self.sub, self.n, self.memory_max = sub, n, memory_max

    def __getattr__(self, k):
        return getattr(self.sub, k)

    def run(self, cmd, *a, **kw):
        if cmd and cmd[0] == "systemd-run":
            rest = cmd[1:]
            if self.memory_max is not None:
                rest = [f"--property=MemoryMax={self.memory_max}"
                        if c.startswith("--property=MemoryMax=") else c for c in rest]  # fmt: skip
            env = [f"--setenv={WARMUP_ENV}={self.n}"] if self.n is not None else []
            cmd = [cmd[0], *env, *rest]
        return self.sub.run(cmd, *a, **kw)


def export_init(task: str, name: str) -> Path:
    """The warm-start weights BEFORE any PPO update as <run data dir>/iter_init.onnx (+ probe):
    rsl_rl saves model_0 after the first update, so iter_0000 is not the warm start."""
    import json
    import subprocess

    t = TASKS[task]
    out = DATA / (task if name == t["run_name"] else name)
    out.mkdir(parents=True, exist_ok=True)
    onnx = out / "iter_init.onnx"
    pt = Path(t["init_checkpoint"])
    if not onnx.exists():
        cmd = [str(tj.PY), "scripts/export.py", t["task_id"], "--checkpoint-file", str(pt),
               "--onnx-file", str(onnx), "--num-envs", "1"]  # fmt: skip
        subprocess.run(cmd, cwd=tj.MICRO_RL, check=True, stdout=subprocess.DEVNULL)
    row = {"iteration": "init", "checkpoint": str(pt), "checkpoint_sha256": tj._sha256(pt),
           "onnx": onnx.name, "onnx_sha256": tj._sha256(onnx),
           **tj.probe_check(pt, onnx, out / "iter_init_probe.npz")}  # fmt: skip
    (out / "init_export.json").write_text(json.dumps(row, indent=1))
    print(f"iter init  {onnx.name}  probe max|diff| {row['probe_max_abs_diff']:.2e}", flush=True)
    return onnx


if __name__ == "__main__":
    tj.configure(TASKS, DATA, Path(__file__))
    warm = pop_critic_warmup(sys.argv)
    mem = pop_memory_max(sys.argv)
    if warm is not None or mem is not None:
        import os
        import subprocess

        tj.subprocess = _SetenvSubprocess(subprocess, warm, mem)
    if warm is not None:
        os.environ[WARMUP_ENV] = str(warm)
        print(f"critic warm-up: {warm} critic-only PPO updates ({WARMUP_ENV}={warm})", flush=True)
    if mem is not None:
        print(f"unit MemoryMax {mem}", flush=True)
    if "--foreground" in sys.argv and "--dry-run" not in sys.argv:
        task = sys.argv[sys.argv.index("--task") + 1]
        name = (sys.argv[sys.argv.index("--run-name") + 1] if "--run-name" in sys.argv
                else TASKS[task]["run_name"])  # fmt: skip
        export_init(task, name)
    tj.main()
