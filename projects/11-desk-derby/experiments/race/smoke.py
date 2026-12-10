"""mjlab (MuJoCo Warp) smoke test and speed check per racer, in microduck_rl's GPU venv:

  cd projects/11-desk-derby; P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P -m experiments.race.smoke --envs 16 --steps 500          # smoke: random + bang-bang
  $P -m experiments.race.smoke --envs 4096 --steps 300 --out data/speed.json   # speed

Per racer: an env of --envs worlds, --steps control steps of N(0, 1) actions (an untrained
policy's spread) then --steps of bang-bang actions (+/-1, flipped every 10 steps). Reports NaN
terminations, the largest total contact count seen, and env steps per second (control steps
x envs / s, after a 20-step warm-up; physics steps are DECIMATION times more).
"""

import argparse
import json
import time

import torch
from mjlab.envs import ManagerBasedRlEnv
from rfs_office_tasks.tasks import race_env_cfg as R

from ..core.paths import HERE


def run(name: str, envs: int, steps: int, device: str) -> dict:
    cfg = R.make_race_env_cfg(name)
    cfg.scene.num_envs = envs
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    n_act = env.action_manager.total_action_dim
    g = torch.Generator(device=device).manual_seed(0)
    nan = 0
    max_con = 0
    out = {"racer": name, "envs": envs, "act_dim": n_act,
           "obs_dim": env.observation_manager.group_obs_dim["actor"][0]}  # fmt: skip
    for phase in ("random", "bang"):
        t0 = None
        for i in range(steps + 20):
            if i == 20:
                torch.cuda.synchronize()
                t0 = time.time()
            if phase == "random":
                a = torch.randn(envs, n_act, device=device, generator=g)
            else:
                a = torch.full((envs, n_act), 1.0 if (i // 10) % 2 else -1.0, device=device)
            _, _, term, _, _ = env.step(a)
            if i % 50 == 0:  # (reads sync the GPU; sparse so the speed stays honest)
                nan += int(env.termination_manager.get_term("nan_state").sum())
                max_con = max(max_con, int(env.sim.data.nacon.max()))
        torch.cuda.synchronize()
        out[f"{phase}_steps_per_s"] = round(steps * envs / (time.time() - t0))
    x = env.scene["robot"].data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    out.update(
        nan_terminations=nan,
        max_total_contacts=max_con,
        contacts_per_env=round(max_con / envs, 2),
        final_dx_mean=round(float(x.mean()), 4),
        final_dx_max=round(float(x.max()), 4),
    )
    env.close()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--racers", nargs="*", default=list(R.RACERS))
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out")
    a = p.parse_args()
    res = []
    for name in a.racers:
        r = run(name, a.envs, a.steps, a.device)
        print(json.dumps(r), flush=True)
        res.append(r)
    if a.out:
        (HERE / a.out).parent.mkdir(parents=True, exist_ok=True)
        (HERE / a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
