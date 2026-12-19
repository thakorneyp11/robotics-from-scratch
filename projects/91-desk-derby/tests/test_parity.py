"""The CPU replay (experiments/race/policy.py) against mjlab: for each racer with a parity log
(data/parity/<racer>.npz, written by `eval_race parity` on the GPU; gitignored, so this skips
without one), the CPU observation of every logged state equals mjlab's, and one control step
of CPU physics from a logged state lands close to mjlab's next state."""

import sys
from pathlib import Path

import common  # noqa: F401  (headless GL setup; import before mujoco)

import mujoco
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from rfs91.core import objects, world  # noqa: E402
from rfs91.race.policy import DECIMATION, Driver  # noqa: E402

LOGS = {n: HERE / "data" / "parity" / f"{n}.npz" for n in objects.ORDER}


@pytest.mark.parametrize("name", objects.ORDER)
def test_obs_and_step_match_mjlab(name):
    if not LOGS[name].exists():
        pytest.skip(f"no parity log {LOGS[name].name} (eval_race parity on the GPU)")
    log = np.load(LOGS[name])
    m = world.build([name])
    d = mujoco.MjData(m)
    drv = Driver(m, 0, name, None, tuple(log["origin"][:2]))
    pos_err = []
    for t in range(len(log["obs"]) - 1):
        d.qpos[:], d.qvel[:] = log["qpos"][t], log["qvel"][t]
        mujoco.mj_forward(m, d)
        drv.last = log["action"][t - 1] if t else np.zeros_like(log["action"][0])
        np.testing.assert_allclose(drv.obs(d), log["obs"][t], atol=2e-4, rtol=1e-4,
                                   err_msg=f"obs at step {t}")  # fmt: skip
        a = log["action"][t]
        n = drv.n_pos
        d.ctrl[drv.act[:n]] = drv.lay["mids"] + drv.lay["halves"] * a[:n]
        d.ctrl[drv.act[n:]] = drv.lay["speeds"] * a[n:]
        for _ in range(DECIMATION):
            mujoco.mj_step(m, d)
        pos_err.append(np.abs(d.qpos[:3] - log["qpos"][t + 1][:3]).max())
    assert np.median(pos_err) < 2e-3, f"median root error per step {np.median(pos_err):.2e} m"
