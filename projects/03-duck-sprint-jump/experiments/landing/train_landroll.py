"""Part 4 step 1b: train Rfs-LandRoll-1A75-MicroDuck (roll from the CPU chain's landings) with
02's trainer through train_leap.py's options: a checkpoint every 100 iterations from 0 to the end,
each with an ONNX export, a probe check and a metrics row; iter_init.onnx before any update;
--critic-warmup N; --memory-max SIZE.

Runs in microduck_rl's venv, after landroll_bank.py build has written data/bank/landing_e3.pt:

  cd projects/03-duck-sprint-jump; P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P -m experiments.landing.train_landroll init            # the warm-start checkpoint
  $P -m experiments.landing.train_landroll --task landroll_1a75 --launch \
      --iterations 300 --critic-warmup 50 --memory-max 12G --run-name landroll_1a75_pilot

init: the actor = Pollen's roulade.onnx (data/landroll/step0/roulade_actor_state_dict.pt: its
graph loaded strict into our runner's actor shape, step 0), with the action std set to INIT_STD
on every joint (the ONNX holds no std; E3's own final std has median ~0.27, so a warm-started
skill explores at the level the jump was trained at, not mjlab's 1.0 that would wash the roll
out); its observation normaliser is the roulade's (the count is E3's, ~8e8, so it barely moves).
The critic and the optimizer layout come from E3's model_1500.pt (the same runner shape: 76-D
critic, 61-D actor); the Adam moments are cleared (they belong to E3's actor) and the learning
rate is the runner cfg's. MICRODUCK_WARM_START=1 restarts the counters. The critic is a
leap critic, so --critic-warmup trains it first with the actor frozen.
"""

import json
import sys
from pathlib import Path

if not __package__:  # run by path: train_jumps --launch re-runs this file from the vendor folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.landing"

from ..core.paths import HERE  # noqa: E402
from ..leap import train_leap as tl  # noqa: E402

STEP1B = HERE / "data/landroll/step1b"
ROULADE_SD = HERE / "data/landroll/step0/roulade_actor_state_dict.pt"
INIT_PT = STEP1B / "init/landroll_init.pt"
INIT_STD = 0.25
E3_PT = tl.leap_ckpt("rfs_leapspot2_1a75", 1500, "_leapspot2_1a75_s42")

tl.TASKS["landroll_1a75"] = dict(
    tl._LEAP,
    iterations=1500,
    task_id="Rfs-LandRoll-1A75-MicroDuck",
    experiment="rfs_landroll_1a75",
    unit="duck-landroll-1a75",
    run_name="landroll_1a75_s42",
    init_checkpoint=INIT_PT,
)
# pilot 2: + the end-of-episode outcome term (landroll_env_cfg outcome=True); the same init as
# pilot 1 (the roulade actor, E3's critic layout), so the reward is the one thing that changes
tl.TASKS["landroll2_1a75"] = dict(
    tl._LEAP,
    iterations=1500,
    task_id="Rfs-LandRoll2-1A75-MicroDuck",
    experiment="rfs_landroll2_1a75",
    unit="duck-landroll2-1a75",
    run_name="landroll2_1a75_s42",
    init_checkpoint=INIT_PT,
)
# step 1b-D: DEMO ONLY, sim only (the real XL330 may not take 2.5 A): LandRoll2 at 2.5 A from the
# E4 bank (data/bank/landing_e4.pt). The same init as pilots 1 and 2 (roulade.onnx's actor, trained
# at 1.75 A-class servos; E3's 1.75 A critic layout, re-fitted by --critic-warmup)
tl.TASKS["landroll2_2a5_demo"] = dict(
    tl._LEAP,
    iterations=1500,
    task_id="Rfs-LandRoll2-2A5-Demo-MicroDuck",
    experiment="rfs_landroll2_2a5_demo",
    unit="duck-landroll2-2a5-demo",
    run_name="landroll2_2a5_demo_s42",
    init_checkpoint=INIT_PT,
)

# step 1b-R: Rfs-LandRoll3 (LandRoll2 + the crawl, 6 s, 20 / 22.5 cm, the feet / leg-first bank
# landing_e3r); the same init as pilots 1 and 2 and 1b-D (--critic-warmup 50)
tl.TASKS["landroll3_1a75"] = dict(
    tl._LEAP,
    iterations=1500,
    task_id="Rfs-LandRoll3-1A75-MicroDuck",
    experiment="rfs_landroll3_1a75",
    unit="duck-landroll3-1a75",
    run_name="landroll3_1a75_s42",
    init_checkpoint=INIT_PT,
)
# step 1b-R full run (owner 2026-12-04): a RESUME of the pilot (landroll3_1a75_pilot, model_349.pt:
# actor, critic, optimizer, iteration 349 and the env step counter), so warm_start=False (no
# MICRODUCK_WARM_START: the counters are kept) and no --critic-warmup. rsl_rl's learn re-runs index
# 349 and runs range(349, 349 + N): --iterations 1151 ends on model_1499.pt (saves 400 .. 1400)
PILOT_R_PT = tl.tj.MICRO_RL / (
    "logs/rsl_rl/rfs_landroll3_1a75/2026-12-04_09-04-37_landroll3_1a75_pilot/model_349.pt"
)
tl.TASKS["landroll3_1a75_full"] = dict(
    tl._LEAP,
    iterations=1151,
    warm_start=False,
    task_id="Rfs-LandRoll3-1A75-MicroDuck",
    experiment="rfs_landroll3_1a75",
    unit="duck-landroll3-1a75-full",
    run_name="landroll3_1a75_full",
    init_checkpoint=PILOT_R_PT,
)


def build_init() -> dict:
    import torch

    e3 = torch.load(E3_PT, map_location="cpu", weights_only=False)
    rou = torch.load(ROULADE_SD, map_location="cpu", weights_only=False)["actor_state_dict"]
    if set(rou) != set(e3["actor_state_dict"]):
        raise ValueError(f"actor keys differ: {set(rou) ^ set(e3['actor_state_dict'])}")
    actor = {k: v.clone() for k, v in rou.items()}
    actor["distribution.std_param"] = torch.full_like(actor["distribution.std_param"], INIT_STD)
    opt = e3["optimizer_state_dict"]
    lr = _cfg_lr()
    groups = [dict(g, lr=lr) for g in opt["param_groups"]]
    out = dict(actor_state_dict=actor, critic_state_dict=e3["critic_state_dict"],
               optimizer_state_dict={"state": {}, "param_groups": groups},
               iter=0, infos={"init": "train_landroll.build_init"})  # fmt: skip
    INIT_PT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, INIT_PT)
    d = {k: float((actor[k] - rou[k]).abs().max()) for k in rou if k != "distribution.std_param"}
    rep = dict(init=str(INIT_PT.relative_to(HERE)), actor_from=str(ROULADE_SD.relative_to(HERE)),
               critic_optimizer_from=str(E3_PT), std=INIT_STD, lr=lr,
               e3_std=[round(x, 3) for x in e3["actor_state_dict"]["distribution.std_param"]
                       .tolist()],
               obs_normalizer_count=float(actor["obs_normalizer.count"]),
               max_diff_vs_roulade_sd=max(d.values()))  # fmt: skip
    (STEP1B / "init/init.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return rep


def _cfg_lr() -> float:
    import rfs_sprint_tasks.tasks  # noqa: F401
    from rfs_sprint_tasks.tasks.landroll_env_cfg import RL_CFGS, TASK_LANDROLL_1A75

    return float(RL_CFGS[TASK_LANDROLL_1A75].algorithm.learning_rate)


if __name__ == "__main__":
    if sys.argv[1:2] == ["init"]:
        build_init()
        raise SystemExit
    tl.tj.configure(tl.TASKS, tl.DATA, Path(__file__))
    warm = tl.pop_critic_warmup(sys.argv)
    mem = tl.pop_memory_max(sys.argv)
    if warm is not None or mem is not None:
        import os
        import subprocess

        tl.tj.subprocess = tl._SetenvSubprocess(subprocess, warm, mem)
    if warm is not None:
        os.environ[tl.WARMUP_ENV] = str(warm)
        print(
            f"critic warm-up: {warm} critic-only PPO updates ({tl.WARMUP_ENV}={warm})", flush=True
        )
    if mem is not None:
        print(f"unit MemoryMax {mem}", flush=True)
    if "--foreground" in sys.argv and "--dry-run" not in sys.argv:
        task = sys.argv[sys.argv.index("--task") + 1]
        name = (sys.argv[sys.argv.index("--run-name") + 1] if "--run-name" in sys.argv
                else tl.TASKS[task]["run_name"])  # fmt: skip
        tl.export_init(task, name)
    tl.tj.main()
