"""The network before any training, as ONNX: it plays the dance's poses and corrects nothing yet.

Street's first run saved no round 0, so this rebuilds one (the run's seed, not its exact weights).
usage: python -m tools.untrained out.onnx
"""

import sys
from pathlib import Path

import torch

from g1dance.env import DanceEnv, EnvConfig
from g1dance.export import export_onnx
from g1dance.policy import Actor
from g1dance.reference import build_motion

torch.manual_seed(1)
env = DanceEnv(EnvConfig(envs=2, pool=2, threads=2, seed=1), build_motion())
export_onnx(Actor(env.table, env.scale), Path(sys.argv[1]))
env.sim.close()
