# The trainer

PPO for a Unitree G1 that has to track a reference dance, written for this project: 4,096 robots in MuJoCo Warp on one GPU, scored every 100 rounds by the organizers' own evaluator on the CPU. It ran on Python 3.13 in its own environment, because torch and warp stay out of the repo's shared lock.

```bash
# here, in projects/21-humanoid-g1-dance/trainer
uv venv --python 3.13 .venv && uv pip install -r requirements.txt
G1_KIT=../vendor/kit-R1 .venv/bin/python -m pytest -q tests        # Street; ../vendor/kit-R2 for Temple
```

| File (`g1dance/`) | What it does |
|---|---|
| `kit.py` | finds the organizers' kit and imports its evaluator, unedited; `G1_KIT` picks the routine |
| `reference.py` | rebuilds the pelvis path the kit leaves out: planted feet stay still, the known poses are met |
| `lean.py` | moves the body over the standing foot, for the one-leg stand |
| `model.py` | the robot, the floor, the foot sensors, the random worlds |
| `sim.py` | the same step on the CPU (MuJoCo) and on the GPU (MuJoCo Warp) |
| `env.py` | observations, rewards, starts, pushes, late sensors and actions, the one-leg drill |
| `policy.py`, `train.py` | the actor and critic, PPO, checkpoints, scoring |
| `export.py` | the ONNX file, using only the operators the rules allowed |
| `evaluate.py`, `stress.py`, `band.py` | scores on the practice runs, on many unseen worlds, with biased sensors and late actions |

`tools/hold_eval.py` counts how many one-leg stands a checkpoint holds. The saved drills were trained before the heading fix, so score them with `--first-path`.

Run `python -m tools.untrained out.onnx` to export the network as it is before any training: Street's first run saved no round 0, so the film uses this one.

The four Street runs, each from the weights of the one before. The code changed between them, so running these again will not repeat them exactly:

```bash
P=".venv/bin/python -m g1dance.train --device cuda:0 --envs 4096"
$P --iterations 4000 --out runs/street-01
E2="$P --pool 1024 --iterations 3000 --eval-every 100 --lr 2e-4 --lr-max 4e-4 --turn"
$E2 --init runs/street-01/checkpoint-01600.pt --out runs/street-02
$E2 --init runs/street-02/checkpoint-00300.pt --out runs/street-03
$E2 --init runs/street-03/checkpoint-00300.pt --out runs/street-04
# the robustness fine-tune: a constant sensor bias in half the episodes, late actions in half
$E2 --seed 1 --init runs/street-04/checkpoint-03000.pt --out runs/bias-delay \
    --bias-fraction 0.5 --bias-top 0.03 --delay-fraction 0.5 --delay-max 2 --delay-fresh 0.5
```
