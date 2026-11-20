"""Gate: each duck's port reproduces its vendor's own sim loop exactly, and the themed scene
has the same physics as the vendor scene.

uv run python check_parity.py [--duck open|micro]

open   duck.DuckSim vs Open_Duck_Playground's MjInfer.run(). The vendor class is imported for
       real. Only what the headless box can't provide is stubbed: the viewer window (a fake
       whose sync() records qpos and stops after N steps), real-time sleeps, and two jax-only
       imports (`base.get_assets`, `utils.LowPassActionFilter`, which mujoco_infer.py
       constructs but never uses). Commands are set on the instance.
micro  ducks.microduck.MicroduckSim(mode="reference") vs microduck_rl's scripts/infer_policy.py,
       whose main() runs for real with: the viewer stubbed (a fake that stops after N control
       steps and records the state at each sync), a fake wall clock (time.time() returns t,
       time.sleep(d) adds d; the script's skill timers run on it), and key presses scripted
       through TerminalInput.get_keys. Cases: walking at 0.15 and 0.3 m/s, zero command, a
       sit-stand flip, a ground pick, a joystick change, two ablation paths, and the skills in
       their own scenes (a left kick with the ball, a roulade, the roller with its crouch).
       Before them, the BAM checks of microduck_rl's tests/test_infer_policy_bam.py.
"""

import argparse
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import time
import types
from pathlib import Path

import common  # noqa: F401
from common import paths  # noqa: F401

import mujoco
import mujoco.viewer
import numpy as np
from duck import Config, DuckSim, const_command, load_model
from ducks import add_duck_arg, get_duck
from fetch_vendor import DUCK_V2, ONNX, PLAYGROUND, POLY_PKL, SCENE_XML, fetch

N_PHYSICS = 3000  # 6 s, 300 control steps
VX = 0.15


def _stub_jax_modules() -> None:
    def get_assets() -> dict[str, bytes]:
        # mujoco_playground's update_assets: {file name: bytes} for each glob
        assets = {}
        for d, glob in ((DUCK_V2 / "xmls", "*.xml"), (DUCK_V2 / "xmls" / "assets", "*")):
            for f in d.glob(glob):
                if f.is_file():
                    assets[f.name] = f.read_bytes()
        return assets

    base = types.ModuleType("playground.open_duck_mini_v2.base")
    base.get_assets = get_assets
    utils = types.ModuleType("playground.common.utils")
    utils.LowPassActionFilter = lambda *a, **k: None
    sys.modules["playground.open_duck_mini_v2.base"] = base
    sys.modules["playground.common.utils"] = utils
    try:
        import etils  # noqa: F401
    except ImportError:
        epath = types.ModuleType("etils.epath")
        epath.Path = Path
        etils_mod = types.ModuleType("etils")
        etils_mod.epath = epath
        sys.modules["etils"], sys.modules["etils.epath"] = etils_mod, epath
    sys.path.insert(0, str(PLAYGROUND))


class _Stop(KeyboardInterrupt):
    pass


def run_vendor() -> tuple[np.ndarray, np.ndarray]:
    _stub_jax_modules()
    from playground.open_duck_mini_v2 import mujoco_infer

    inf = mujoco_infer.MjInfer(str(SCENE_XML), str(POLY_PKL), str(ONNX), standing=False)
    inf.commands = [VX, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    qpos: list[np.ndarray] = []

    class FakeViewer:
        def sync(self):
            if inf.data.time and len(qpos) < N_PHYSICS:
                qpos.append(inf.data.qpos.copy())
            if len(qpos) >= N_PHYSICS:
                raise _Stop

    @contextlib.contextmanager
    def launch_passive(*a, **k):
        yield FakeViewer()

    real_sleep = time.sleep
    mujoco.viewer.launch_passive = launch_passive
    time.sleep = lambda s: None
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)  # run() pickles saved_obs into cwd on KeyboardInterrupt
        try:
            inf.run()
        finally:
            os.chdir(cwd)
            time.sleep = real_sleep
    return np.array(inf.saved_obs), np.array(qpos)


def run_port(themed: bool) -> tuple[np.ndarray, np.ndarray]:
    sim = DuckSim(Config(command=const_command(VX)), model=load_model(themed=themed))
    qpos = []
    recs = sim.run(N_PHYSICS * 0.002, on_physics=lambda s: qpos.append(s.data.qpos.copy()))
    return np.array([r["obs"] for r in recs]), np.array(qpos)


# --- Microduck ---------------------------------------------------------------------------------
MICRO_CASES = {
    # name: (extra argv, {control step: [keys]}, control steps, port Config kwargs)
    # From standing, velstand does not step at 0.15 m/s; at 0.3 m/s it walks.
    "walk 0.15 m/s": (["--lin-vel-x", "0.15"], {}, 300, {"vx": 0.15}),
    "walk 0.3 m/s": (["--lin-vel-x", "0.3"], {}, 400, {"vx": 0.3}),
    "zero command": ([], {}, 300, {}),
    "sit-stand flip": (["--sitstand", "alpha_sitstand.onnx"], {50: ["y"], 250: ["y"]}, 400,
                       {"skill": "sitstand", "events": ((1.0, "sit"), (5.0, "sit"))}),
    "ground pick": (["--lin-vel-x", "0.1", "--ground-pick", "alpha_ground_pick.onnx"],
                    {50: ["g"]}, 250,
                    {"vx": 0.1, "skill": "ground_pick", "events": ((1.0, "ground_pick"),)}),
    # the joystick path: UP (vx = vel_max_x = 0.3) at step 50, SPACE (all zero) at step 200
    "joystick change": ([], {50: ["up"], 200: [" "]}, 300, {"vx_window": (0.99, 3.99, 0.3)}),
    # the ablation paths experiments.py uses (E3, E4)
    "raw accelerometer 0.3": (["--lin-vel-x", "0.3", "--raw-accelerometer"], {}, 300,
                              {"vx": 0.3, "raw_accelerometer": True}),
    "no BAM 0.3": (["--lin-vel-x", "0.3", "--no-bam"], {}, 300, {"vx": 0.3, "bam": False}),
    # the skills skills.py shows, each in its own scene (window lengths passed explicitly)
    "kick left (ball scene)": (["--kick-left", "ball_kick_left.onnx", "--kick-duration", "0.5"],
                               {75: ["k"]}, 250,
                               {"scene": "ball", "skill_onnx": {"kick_left": "ball_kick_left.onnx"},
                                "events": ((1.5, "kick_left"),)}),
    "roulade 2.0 s": (["--roulade", "roulade.onnx", "--roulade-duration", "2.0"], {50: ["r"]}, 250,
                      {"skill_onnx": {"roulade": "roulade.onnx"}, "events": ((1.0, "roulade"),),
                       "behavior_s": {"roulade": 2.0}}),
    "roller 0.6 + crouch": (["--walking", "roller.onnx", "--roller", "--action-scale", "0.8",
                             "--lin-vel-x", "0.6", "--ground-pick", "roller_crouch.onnx",
                             "--ground-pick-period", "5.0"], {150: ["g"]}, 400,
                            {"vx": 0.6, "scene": "rollers", "onnx": "roller.onnx",
                             "action_scale": 0.8, "ground_pick_period": 5.0,
                             "skill_onnx": {"ground_pick": "roller_crouch.onnx"},
                             "events": ((3.0, "ground_pick"),)}),
}  # fmt: skip


def _load_infer_policy():
    from fetch_vendor import MICRO_RL

    sys.dont_write_bytecode = True  # leave vendor/microduck_rl untouched
    spec = importlib.util.spec_from_file_location(
        "infer_policy_vendor", MICRO_RL / "scripts" / "infer_policy.py"
    )
    ip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ip)
    return ip


def run_micro_vendor(argv: list[str], keys: dict[int, list[str]], ticks: int) -> dict:
    """infer_policy.main() for `ticks` control steps, recording every step."""
    from fetch_vendor import MICRO_HF_FILES, MICRO_POLICIES, MICRO_RL, MICRO_WALK_ONNX

    ip = _load_infer_policy()
    rec = {k: [] for k in ("obs", "action", "q_target", "qpos", "qvel", "after_qpos",
                           "after_qvel", "torque", "policy")}  # fmt: skip

    orig_infer, orig_apply = ip.PolicyInference.infer, ip.PolicyInference.apply_action

    def infer(self):
        rec["obs"].append(self.get_observations())
        rec["qpos"].append(self.data.qpos.copy())
        rec["qvel"].append(self.data.qvel.copy())
        action = orig_infer(self)
        rec["action"].append(action.copy())
        rec["policy"].append(self.current_policy)
        return action

    def apply_action(self, action):
        orig_apply(self, action)
        target = self.bam_ctrl.q_target if self.bam_ctrl is not None else self.data.ctrl
        rec["q_target"].append(target.copy())

    class FakeViewer:
        def __init__(self, data):
            self.data = data
            self.user_scn = types.SimpleNamespace(ngeom=0, maxgeom=0, geoms=[])

        def is_running(self):
            return len(rec["action"]) < ticks

        def sync(self):
            if rec["action"]:  # not the sync before the loop
                rec["after_qpos"].append(self.data.qpos.copy())
                rec["after_qvel"].append(self.data.qvel.copy())
                rec["torque"].append(self.data.ctrl.copy())

    @contextlib.contextmanager
    def launch_passive(model, data, **kw):
        yield FakeViewer(data)

    n_get_keys = [0]

    def get_keys(self):
        n_get_keys[0] += 1
        return keys.get(n_get_keys[0] - 1, [])

    clock = [0.0]
    saved = (mujoco.viewer.launch_passive, time.time, time.sleep, sys.argv, os.getcwd())
    ip.PolicyInference.infer, ip.PolicyInference.apply_action = infer, apply_action
    ip.TerminalInput.__enter__ = lambda self: self
    ip.TerminalInput.__exit__ = lambda self, *exc: None
    ip.TerminalInput.get_keys = get_keys
    mujoco.viewer.launch_passive = launch_passive
    time.time = lambda: clock[0]
    time.sleep = lambda d: clock.__setitem__(0, clock[0] + d)
    policies = {f: str(MICRO_POLICIES / f) for f in MICRO_HF_FILES if f.endswith(".onnx")}
    sys.argv = ["infer_policy.py", "--walking", str(MICRO_WALK_ONNX), "--new-cmd-obs",
                *[policies.get(a, a) for a in argv]]  # fmt: skip
    try:
        os.chdir(MICRO_RL)  # the script's scene paths are relative to the repo root
        with contextlib.redirect_stdout(io.StringIO()):
            ip.main()
    finally:
        mujoco.viewer.launch_passive, time.time, time.sleep, sys.argv = saved[:4]
        os.chdir(saved[4])
    return {k: np.array(v) for k, v in rec.items()}


def run_micro_port(kw: dict, ticks: int, themed: bool = False, model=None) -> dict:
    from ducks import microduck as md
    from fetch_vendor import MICRO_POLICIES

    skill = kw.get("skill")
    command = md.const_command(kw.get("vx", 0.0))
    if "vx_window" in kw:  # vx inside [t0, t1), else 0
        t0, t1, vx = kw["vx_window"]
        command = lambda t: md.const_command(vx if t0 <= t < t1 else 0.0)(t)  # noqa: E731
    bam = kw.get("bam", True)
    skill_onnx = {skill: f"alpha_{skill}.onnx"} if skill else kw.get("skill_onnx", {})
    scene = kw.get("scene", "default")
    cfg = md.Config(
        command=command,
        events=kw.get("events", ()),
        skill_onnx={k: str(MICRO_POLICIES / f) for k, f in skill_onnx.items()},
        raw_accelerometer=kw.get("raw_accelerometer", False),
        bam=bam,
        scene=scene,
        onnx=str(MICRO_POLICIES / kw["onnx"]) if "onnx" in kw else None,
        action_scale=kw.get("action_scale"),
        ground_pick_period=kw.get("ground_pick_period", 4.0),
        behavior_s={**md.Config().behavior_s, **kw.get("behavior_s", {})},
    )
    if model is None:
        model = md.load_model(themed, bam=bam, scene=scene)
    sim = md.MicroduckSim(cfg, model=model)
    after = []

    def grab(s):
        if s.counter % s.decimation == 0:
            after.append((s.data.qpos.copy(), s.data.qvel.copy(), s.data.ctrl.copy()))

    recs = sim.run(ticks * sim.control_dt, on_physics=grab, stop_on_fall=False)
    return {
        "obs": np.array([r["obs"] for r in recs]),
        "action": np.array([r["action"] for r in recs]),
        "q_target": np.array([r["ctrl"] for r in recs]),
        "qpos": np.array([r["qpos"] for r in recs]),
        "qvel": np.array([r["qvel"] for r in recs]),
        "after_qpos": np.array([a[0] for a in after]),
        "after_qvel": np.array([a[1] for a in after]),
        "torque": np.array([a[2] for a in after]),  # data.ctrl: BAM torque, or the XML target
        "policy": np.array([r["policy"] for r in recs]),
    }


def micro_bam_gate() -> None:
    """microduck_rl tests/test_infer_policy_bam.py, on the port's model and MuJoCo."""
    from bam.model import load_model as bam_load
    from ducks import microduck as md

    sim = md.MicroduckSim(md.Config())
    m, ctrl = sim.model, sim.bam_ctrl
    bm = bam_load(motor_name=md.BAM_MOTOR, model=md.BAM_MODEL)
    kt, R = bm.kt.value, bm.R.value
    assert m.nu == 14 and len(ctrl.actuator) == 14
    assert (m.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED).all()
    assert (m.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE).all()
    assert np.allclose(m.actuator_gainprm[:, 0], 1.0)
    assert (m.actuator_forcelimited == 1).all()
    assert np.allclose(m.actuator_forcerange[:, 1], 7.4 * kt / R)
    dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
    assert np.allclose(m.dof_armature[dofs], bm.actuator.get_extra_inertia())
    assert np.allclose(m.dof_solref[dofs], md.STIFF_SOLREF_FRICTION)
    assert np.allclose(m.dof_solimp[dofs], md.STIFF_SOLIMP_FRICTION)
    assert ctrl.model.actuator.kp == md.BAM_KP_FW and ctrl.model.actuator.max_current is None
    for _ in range(100):
        sim._physics_step(None)
    assert not np.isnan(sim.data.qpos).any()
    assert (np.abs(sim.data.ctrl) <= m.actuator_forcerange[0, 1] + 1e-9).all()
    assert (m.dof_frictionloss[dofs] > 0).all()
    assert np.allclose(m.dof_damping[dofs], bm.friction_viscous.value)
    print(
        f"BAM gate OK on mujoco {mujoco.__version__}: 14 XL330 torque motors, "
        f"|tau| <= {m.actuator_forcerange[0, 1]:.3f} N m, friction rewritten every step"
    )


def main_micro() -> None:
    from ducks import microduck as md

    fetch(duck="micro", verbose=True)
    micro_bam_gate()
    ok = True
    for name, (argv, keys, ticks, kw) in MICRO_CASES.items():
        v = run_micro_vendor(argv, keys, ticks)
        p = run_micro_port(kw, ticks)
        assert v["obs"].shape == p["obs"].shape, (name, v["obs"].shape, p["obs"].shape)
        diffs = {k: float(np.abs(v[k] - p[k]).max()) for k in
                 ("obs", "action", "q_target", "qpos", "qvel", "after_qpos", "after_qvel",
                  "torque")}  # fmt: skip
        same_policy = bool((v["policy"] == p["policy"]).all())
        switches = [f"{i}:{p['policy'][i]}" for i in range(1, ticks)
                    if p["policy"][i] != p["policy"][i - 1]]  # fmt: skip
        print(
            f"[{name}] {ticks} control steps; policy switches {switches or 'none'}; "
            f"same policy every step: {same_policy}"
        )
        print("   max |vendor - port|: " + ", ".join(f"{k} {d:.3g}" for k, d in diffs.items()))
        print(
            f"   base x after {ticks * 0.02:.0f} s: vendor {v['after_qpos'][-1, 0]:.4f} m, "
            f"port {p['after_qpos'][-1, 0]:.4f} m"
        )
        exact = all(diffs[k] == 0 for k in ("obs", "action", "q_target"))
        ok &= exact and same_policy and max(diffs.values()) <= 1e-12
    # the themed scene, and two sims from one template model, must not change physics
    walk = MICRO_CASES["walk 0.15 m/s"][3]
    base = run_micro_port(walk, 300)
    themed = run_micro_port(walk, 300, themed=True)
    template = md.load_model()
    first = run_micro_port(walk, 300, model=template)
    second = run_micro_port(walk, 300, model=template)
    d_theme = float(np.abs(themed["after_qpos"] - base["after_qpos"]).max())
    d_reuse = float(np.abs(first["after_qpos"] - second["after_qpos"]).max())
    print(f"max |qpos_themed - qpos_port| = {d_theme:.3g}")
    print(f"max |qpos run 2 - run 1| (one template model) = {d_reuse:.3g}")
    assert ok, "port diverges from infer_policy.py"
    assert d_theme == 0, "themed scene changes physics"
    assert d_reuse == 0, "a reused template model changes physics"
    print(
        "PARITY OK: port == infer_policy.py bit for bit in all cases; themed scene == vendor "
        "physics"
    )


def main(duck: str = "open") -> None:
    get_duck(duck).require("check_parity")
    if duck == "micro":
        return main_micro()
    fetch(verbose=True)  # vendor/ is gitignored: clone it on a fresh checkout
    v_obs, v_q = run_vendor()
    p_obs, p_q = run_port(themed=False)
    t_obs, t_q = run_port(themed=True)
    print(f"vendor: {len(v_obs)} control steps, {len(v_q)} physics steps")
    print(f"port:   {len(p_obs)} control steps, {len(p_q)} physics steps")
    assert v_obs.shape == p_obs.shape, (v_obs.shape, p_obs.shape)
    assert v_q.shape == p_q.shape, (v_q.shape, p_q.shape)
    d_obs, d_q = np.abs(v_obs - p_obs).max(), np.abs(v_q - p_q).max()
    d_theme = np.abs(t_q - p_q).max()
    print(f"max |obs_vendor - obs_port|  = {d_obs:.3g}")
    print(f"max |qpos_vendor - qpos_port| = {d_q:.3g}")
    print(f"max |qpos_themed - qpos_port| = {d_theme:.3g}")
    secs = N_PHYSICS * 0.002
    print(f"base x after {secs:.0f} s: vendor {v_q[-1, 0]:.4f} m, port {p_q[-1, 0]:.4f} m")
    assert d_obs == 0 and d_q == 0, "port diverges from vendor"
    assert d_theme == 0, "themed scene changes physics"
    print("PARITY OK: port == vendor bit for bit; themed scene == vendor physics")


if __name__ == "__main__":
    main(add_duck_arg(argparse.ArgumentParser()).parse_args().duck)
