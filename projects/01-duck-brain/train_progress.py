"""Train Open Duck Mini v2 with the vendor's own code, keeping a checkpoint every N PPO
iterations so the progress can be watched.

Runs in the vendor's environment (jax + MuJoCo MJX + brax), not the rfs workspace:

  vendor/Open_Duck_Playground/.venv/bin/python train_progress.py              # 1000 iters
  vendor/Open_Duck_Playground/.venv/bin/python train_progress.py --iterations 2 --every 1

Nothing in the training is changed: the env is `joystick.Joystick` (flat terrain, imitation
reward on), the randomiser is `randomize.domain_randomize` and the PPO hyperparameters are
the ones the vendor runner uses (MuJoCo Playground's BerkeleyHumanoidJoystickFlatTerrain).
Only the schedule differs: num_timesteps = iterations x 163,840 (one PPO iteration =
batch 256 x unroll 20 x 32 minibatches), and an eval + ONNX export every `every` iterations.

Writes data/<duck>/training/ (--duck open only, for now): iter_0000.onnx ... ,
metrics.jsonl (brax eval metrics per checkpoint).
"""

import argparse
import functools
import json
import os
import sys
import time

from ducks import add_duck_arg, data_dir, get_duck
from fetch_vendor import PLAYGROUND


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = add_duck_arg(p).parse_args()
    if args.duck != "open":  # the open adapter needs the rfs env; this runs in the vendor's
        get_duck(args.duck).require("train_progress")
    OUT = data_dir(args.duck) / "training"
    assert args.iterations % args.every == 0

    sys.path.insert(0, str(PLAYGROUND))
    os.chdir(PLAYGROUND)  # the env loads its reference motion from a relative path
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import wrapper
    from mujoco_playground.config import locomotion_params
    from playground.common import randomize
    from playground.common.export_onnx import export_onnx
    from playground.open_duck_mini_v2 import joystick

    OUT.mkdir(parents=True, exist_ok=True)
    env = joystick.Joystick(task="flat_terrain")
    eval_env = joystick.Joystick(task="flat_terrain")
    obs_size = int(env.observation_size["state"][0])

    ppo_params = locomotion_params.brax_ppo_config("BerkeleyHumanoidJoystickFlatTerrain")
    train_params = dict(ppo_params)
    net = functools.partial(ppo_networks.make_ppo_networks, **ppo_params.network_factory)
    del train_params["network_factory"]
    per_iter = (train_params["batch_size"] * train_params["unroll_length"]
                * train_params["num_minibatches"])  # fmt: skip
    train_params["num_timesteps"] = args.iterations * per_iter
    train_params["num_evals"] = args.iterations // args.every + 1
    train_params["seed"] = args.seed

    log = open(OUT / "metrics.jsonl", "w")
    t0 = time.time()

    def progress(step: int, metrics: dict) -> None:
        it = round(step / per_iter)
        row = {"iteration": it, "env_steps": int(step), "wall_s": round(time.time() - t0, 1)}
        row.update({k: float(v) for k, v in metrics.items()})
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"iter {it:5d}  steps {step:>11,}  wall {row['wall_s']:7.1f} s  "
              f"eval reward {row.get('eval/episode_reward', float('nan')):8.2f}  "
              f"len {row.get('eval/avg_episode_length', float('nan')):6.1f}",
              flush=True)  # fmt: skip

    import jax
    import numpy as np

    probe = np.asarray(jax.random.normal(jax.random.PRNGKey(123), (16, obs_size)))

    def save(step, make_policy, params) -> None:
        it = round(step / per_iter)
        export_onnx(params, env.action_size, ppo_params, obs_size,
                    output_path=str(OUT / f"iter_{it:04d}.onnx"))  # fmt: skip
        # what the JAX policy itself outputs on fixed probe inputs, to check the export
        policy = make_policy(params, deterministic=True)
        act, _ = policy({"state": probe}, jax.random.PRNGKey(0))
        np.savez(OUT / f"iter_{it:04d}_probe.npz", obs=probe, act=np.asarray(act))

    print(f"obs {obs_size}, actions {env.action_size}, {args.iterations} iterations x "
          f"{per_iter:,} steps, checkpoint every {args.every}", flush=True)  # fmt: skip
    ppo.train(environment=env, eval_env=eval_env, wrap_env_fn=wrapper.wrap_for_brax_training,
              network_factory=net, randomization_fn=randomize.domain_randomize,
              progress_fn=progress, policy_params_fn=save, **train_params)  # fmt: skip
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
