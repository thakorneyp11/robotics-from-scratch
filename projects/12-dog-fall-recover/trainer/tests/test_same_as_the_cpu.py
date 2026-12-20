"""One motion, one input, one command: the trainer's against experiments/control/policy.py.

cd projects/12-dog-fall-recover/trainer && .venv/bin/python -m pytest tests     (needs the GPU)
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from rfs12.control import policy as cpu
from rfs_dog_getup import follow, getup, mdp
from rfs_dog_getup.shared import STANCE

N = 24


@pytest.fixture(scope="module")
def env():
    cfg = getup.scene_cfg(N)
    cfg.observations["actor"].terms["readings"].delay_max_lag = 0
    with pytest.MonkeyPatch.context() as patch:
        # without noise both sides feel the same way of lying
        for name in ("GYRO_NOISE", "TILT_NOISE", "TILT_BIAS", "JOINT_NOISE"):
            patch.setattr(mdp, name, 0.0)
        e = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
        yield e
        e.close()


def test_the_numbers_agree():
    assert (cpu.READINGS, cpu.ANSWERS) == (getup.READINGS, getup.ANSWERS)
    for name in ("REACH", "GENTLE", "SLEW", "AHEAD"):
        assert getattr(cpu, name) == getattr(follow, name)


class Recorder:
    """Stands in for the network: keeps what it is shown and answers what it is told to."""

    def run(self, _, feed):
        self.saw = feed["obs"][0]
        return [self.answer[None]]


def dogs(env):
    out = []
    for start in mdp.follow(env).start.cpu().numpy():
        dog = object.__new__(cpu.Policy)
        cpu.Slowly.__init__(dog, STANCE)
        dog.net = Recorder()
        dog.start(None, start)
        out.append(dog)
    return out


def test_a_whole_get_up(env):
    obs = env.reset()[0]["actor"]
    f, sides, last = mdp.follow(env), dogs(env), 21 * (cpu.READINGS - 1)
    rng, rising, ways = np.random.default_rng(0), 0, set()
    for step in range(380):
        answers = rng.normal(scale=0.8, size=(N, 15)).astype(np.float32)
        see = obs.cpu().numpy()
        commands, going = [], []
        for dog, row, answer in zip(sides, see, answers, strict=True):
            going.append(dog.way is None or dog.k < len(dog.todo))
            if not going[-1]:
                commands.append(np.zeros(15))
                continue
            dog.net.answer, now = answer, row[last : last + 21]
            reading = SimpleNamespace(gravity=now[:3], gyro=now[3:6], joints=now[6:])
            commands.append(dog.act(reading)[0])
            np.testing.assert_allclose(dog.net.saw, row, atol=2e-5, err_msg=f"step {step}")
        obs = env.step(torch.tensor(answers, device=env.device))[0]["actor"]
        want = np.clip(commands, f.low.cpu(), f.high.cpu())[going]
        np.testing.assert_allclose(f.target.cpu().numpy()[going], want, atol=2e-5)
        rising += sum(dog.way is not None for dog in sides)
        ways |= {dog.way for dog in sides}
    assert rising > 100 * N and len(ways - {None}) >= 3
