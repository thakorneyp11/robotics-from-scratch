"""Microduck skills showcase: every published policy, each in its own scene, rendered headless.

uv run python skills.py --duck micro                 video + GIF + metrics (about 3 min)
uv run python skills.py --duck micro --no-media      metrics only (seconds)
uv run python skills.py --duck micro --only roulade --out /tmp/x.mp4 --stills /tmp/st

Writes
  media/micro/skills.mp4      WIDE 1280x720, 25 fps: one chapter per skill, each with a 0.25x
                              slow-motion replay of its key moment (rendered at 10 ms of sim
                              per frame, not blended)
  media/micro/skills.gif      every skill at once, a labelled 3x3 grid
  data/micro/skills.parquet   one row per run: the skill's success criterion and its metrics

The sim is ducks/microduck.py in "reference" mode: infer_policy.py bit for bit (check_parity.py
covers the walk, sit-stand, ground pick, kick, roulade and roller/crouch paths). What comes from
where is printed on screen:
  - one-shot windows, phase periods and the roller's action scale: manifest.json (the policy
    set itself, which is what robotd reads); infer_policy.py's own defaults are shown where they
    differ, and run as extra rows of the parquet
  - the sit cycle: robotd's (seat settles ramp_s, rise for unwind_s, then the gait)
  - the roller joystick: robotd's twist slew limit on vx (1 m/s^2)
Policies run single-threaded (ORT_THREADS) so a training run on the same box keeps its CPUs.

The Microduck meshes are CC BY-NC-SA 4.0 (Pollen Robotics): every rendered frame carries the
attribution line, and the media are non-commercial.
"""

import argparse
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import common  # noqa: F401  (headless GL; import before mujoco)
from common import cards, compose, render, theme, video

import imageio_ffmpeg
import mujoco
import numpy as np
import pandas as pd
from ducks import add_duck_arg, data_dir, get_duck, media_dir
from fetch_vendor import MICRO_HF_REPO, MICRO_HF_REV, MICRO_HF_SHA256, MICRO_POLICIES, MICRO_RL
from PIL import Image, ImageDraw

H, W = render.WIDE
FPS = 25
SLOW = 0.25
DUCK_W = 768  # left: the render; right: the panel
PANEL_W = W - DUCK_W
CELL = 256  # GIF grid cell
GIF_FPS = 12.5
ORT_THREADS = 1
ATTRIBUTION = "Microduck © Pollen Robotics · meshes CC BY-NC-SA 4.0"
GAP = 6


# --- facts from the vendor files ----------------------------------------------------------------
def _grep(path: Path, pattern: str) -> tuple[re.Match, str]:
    text = path.read_text()
    m = re.search(pattern, text, re.M)
    if m is None:
        raise RuntimeError(f"{path.name}: no match for {pattern!r}; did the vendor pin change?")
    return m, f"{path.name}:{text.count(chr(10), 0, m.start()) + 1}"


def vendor_facts() -> dict:
    """Window lengths, periods and scales: manifest.json, and infer_policy.py's defaults."""
    man = json.loads((MICRO_POLICIES / "manifest.json").read_text())
    by_file = {p["file"]: p for p in man["policies"]}
    ip = MICRO_RL / "scripts" / "infer_policy.py"
    arg = r'add_argument\("--{}", type=float, default=([\d.]+)'
    f = {"manifest": by_file}
    for key, flag in (("ip_kick", "kick-duration"), ("ip_roulade", "roulade-duration"),
                      ("ip_pick_period", "ground-pick-period")):  # fmt: skip
        m, f[key + "_ref"] = _grep(ip, arg.format(flag))
        f[key] = float(m[1])
    m, f["ip_end_phase_ref"] = _grep(ip, r"if new_phase >= ([\d.]+):")
    f["ip_end_phase"] = float(m[1])
    _, f["ip_ball_ref"] = _grep(ip, r"def _place_ball")
    _, f["ip_roller_ref"] = _grep(ip, r"model\.dof_frictionloss\[dof_adr\] = 0\.003")
    sit = by_file["alpha_sitstand.onnx"]
    f["sit_ramp"], f["sit_rise"] = sit["ramp_s"], sit["unwind_s"]
    f["kick_s"] = by_file["ball_kick_left.onnx"]["duration_s"]
    assert by_file["ball_kick_right.onnx"]["duration_s"] == f["kick_s"]
    f["roulade_s"] = by_file["roulade.onnx"]["duration_s"]
    f["roulade_chain"] = by_file["roulade.onnx"].get("chain", False)
    pick = by_file["alpha_ground_pick.onnx"]["command"]
    f["pick_period"], f["pick_end"] = pick["period_s"], pick["end_phase"]
    crouch = by_file["roller_crouch.onnx"]
    f["crouch_period"], f["crouch_end"] = crouch["command"]["period_s"], crouch["command"][
        "end_phase"]  # fmt: skip
    f["roller_scale"] = by_file["roller.onnx"]["action_scale"]
    f["crouch_scale"] = crouch["action_scale"]
    assert f["pick_end"] == f["crouch_end"] == f["ip_end_phase"]  # the port hardcodes 0.7
    return f


# --- commands -----------------------------------------------------------------------------------
def cmd(vx=0.0, vy=0.0, wz=0.0, head=(0, 0, 0, 0), body=(0, 0, 0, 0, 0, 0)) -> np.ndarray:
    return np.array([vx, vy, wz, *head, *body], dtype=np.float64)


def schedule(segs: list[tuple[float, np.ndarray]], vx_accel: float | None = None) -> Callable:
    """Piecewise-constant joystick; with vx_accel, vx is slew-limited (robotd's roller)."""
    dt, n = 0.02, 3000
    out, prev = np.zeros((n, 13)), 0.0
    for i in range(n):
        t = i * dt
        c = next(c for t0, c in reversed(segs) if t >= t0 - 1e-9).copy()
        if vx_accel:
            c[0] = prev + np.clip(c[0] - prev, -vx_accel * dt, vx_accel * dt)
            prev = c[0]
        out[i] = c
    return lambda t: out[min(int(round(t / dt)), n - 1)]


# --- runs ---------------------------------------------------------------------------------------
@dataclass
class Run:
    name: str
    cfg: dict  # Config kwargs
    seconds: float
    ball: str | None = None  # pre-place the ball at the kick offset ("left"/"right") at t=0


@dataclass
class Rec:
    """One captured run: state every physics step, the policy loop every control step."""

    run: Run
    model: mujoco.MjModel
    t: np.ndarray  # (n,) control-step times
    policy: np.ndarray
    command: np.ndarray  # (n, 13)
    qpos: np.ndarray  # (n, nq) at each control step (what the obs saw)
    pq: np.ndarray  # (m, nq) after every physics step
    pv: np.ndarray  # (m, nv)
    wheel: np.ndarray  # (n,) mean |wheel speed|, rad/s
    d: dict = field(default_factory=dict)  # derived series, per control step

    def k(self, t: float) -> int:
        return int(np.clip(int(t / 0.02 + 1e-9), 0, len(self.t) - 1))

    def p(self, t: float) -> int:
        return int(np.clip(round(t / 0.005) - 1, 0, len(self.pq) - 1))


_MODELS: dict[str, mujoco.MjModel] = {}


def themed(scene: str) -> mujoco.MjModel:
    from ducks import microduck as md

    if scene not in _MODELS:
        _MODELS[scene] = md.load_model(themed=True, scene=scene)
    return _MODELS[scene]


def capture(run: Run) -> Rec:
    from ducks import microduck as md

    scene = run.cfg.get("scene", "default")
    cfg = md.Config(ort_threads=ORT_THREADS, **run.cfg)
    sim = md.MicroduckSim(cfg, model=themed(scene))
    if run.ball:
        sim.place_ball(run.ball)
        mujoco.mj_forward(sim.model, sim.data)
    pq, pv = [], []

    def grab(s):
        pq.append(s.data.qpos.copy())
        pv.append(s.data.qvel.copy())

    recs = sim.run(run.seconds, on_physics=grab, stop_on_fall=False)
    r = Rec(run, themed(scene), np.array([x["t"] for x in recs]),
            np.array([x["policy"] for x in recs]), np.array([x["command"] for x in recs]),
            np.array([x["qpos"] for x in recs]), np.array(pq), np.array(pv),
            np.array([np.abs(x["wheel_vel"]).mean() if len(x["wheel_vel"]) else 0.0
                      for x in recs]))  # fmt: skip
    derive(r, sim)
    return r


def derive(r: Rec, sim) -> None:
    """Per-control-step series: trunk height/tilt/yaw, signed forward speed, mouth tip height,
    forward rotation, path length, ball position/speed."""
    m, d = r.model, mujoco.MjData(r.model)
    trunk, mouth = m.body("trunk_base").id, m.site("mouth_tip").id
    bq = sim.base_q
    z, tilt, yaw, mz, up = [], [], [], [], []
    for q in r.qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        R = d.xmat[trunk].reshape(3, 3)
        z.append(d.xpos[trunk][2])
        tilt.append(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        yaw.append(np.arctan2(R[1, 0], R[0, 0]))
        mz.append(d.site_xpos[mouth][2])
        up.append(R[:, 2].copy())
    yaw, up = np.unwrap(np.array(yaw)), np.array(up)
    # forward rotation: the trunk's up axis swung over in the vertical plane of the heading
    # at t=0 (independent of spin about the up axis); a full forward roll is +360
    h = np.array([np.cos(yaw[0]), np.sin(yaw[0]), 0.0])
    rot = np.unwrap(np.arctan2(up @ h, up[:, 2]))
    xy = r.qpos[:, bq : bq + 2]
    vel = np.r_[[0.0], np.diff(xy[:, 0]) * np.cos(yaw[1:]) + np.diff(xy[:, 1]) * np.sin(yaw[1:])]
    vel = vel / 0.02
    w = 25  # 0.5 s causal mean
    fwd = np.array([vel[max(0, i - w + 1) : i + 1].mean() for i in range(len(vel))])
    path = np.r_[[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    r.d.update(z=np.array(z), tilt=np.array(tilt), yaw=yaw, mouth=np.array(mz),
               rot=np.degrees(rot), fwd=fwd, path=path, xy=xy)  # fmt: skip
    if sim.ball_q is not None:
        ball = r.qpos[:, sim.ball_q : sim.ball_q + 3]
        bvel = r.pv[np.clip(np.arange(len(r.t)) * 4 - 1, 0, len(r.pv) - 1),
                    sim.ball_v : sim.ball_v + 3]  # fmt: skip
        r.d.update(ball=ball, ball_speed=np.linalg.norm(bvel[:, :2], axis=1))


# --- the skills ---------------------------------------------------------------------------------
@dataclass
class Skill:
    key: str
    title: str
    files: list[str]  # the ONNX this chapter runs, in order of appearance
    nets: dict[str, str]  # Skills.current_policy label -> ONNX file
    runs: list[Run]  # runs[0..n_shown) are rendered; the rest are metrics-only variants
    n_shown: int
    timing: list[str]  # lines: window / period, with sources
    command: list[str]  # what the 13-D command means for this skill
    used: list[int]  # command slots this skill reads (highlighted)
    live: Callable  # (rec, k) -> [(label, value, unit, accent)]
    metrics: Callable  # (rec, facts) -> dict
    criterion: str
    success: Callable  # (metrics) -> bool
    result: Callable  # (metrics) -> list[str] shown on screen
    slow: tuple[int, float, float, str]  # (shown run index, t0, t1, what)
    gif: tuple[int, float, float]  # (shown run index, t0, t1)
    cam: dict  # azimuth, elevation, distance, z, track
    note: Callable | None = None  # (all of this skill's rows) -> lines: variants, caveats


def common_metrics(r: Rec) -> dict:
    return {"max_tilt_deg": float(r.d["tilt"].max()), "end_tilt_deg": float(r.d["tilt"][-1]),
            "end_trunk_z_m": float(r.d["z"][-1])}  # fmt: skip


def window(r: Rec, t0: float, t1: float) -> np.ndarray:
    return (r.t >= t0) & (r.t < t1)


def twist_live(r: Rec, k: int, extra=()) -> list:
    return [("forward speed", f"{r.d['fwd'][k]:+.2f}", "m/s", False),
            ("trunk height", f"{r.d['z'][k] * 100:.1f}", "cm", False),
            ("tilt", f"{r.d['tilt'][k]:.0f}", "deg", False), *extra]  # fmt: skip


def skills(F: dict) -> list[Skill]:
    P = lambda f: str(MICRO_POLICIES / f)  # noqa: E731
    TW = (
        "twist (vx m/s, vy m/s, wz rad/s) · head 4 joint offsets (rad) · body x y z (m) r p y (rad)"
    )
    out = []

    # 1. walk: velstand, the walk slot
    walk = schedule([(0, cmd()), (0.5, cmd(0.3)), (4.5, cmd(0.2, 0, 0.6)), (6.5, cmd()),
                     (7.5, cmd(body=(0, 0, 0, 0, 0.3, 0))), (8.7, cmd(body=(0, 0, 0, 0.3, 0, 0))),
                     (9.9, cmd())])  # fmt: skip

    def walk_metrics(r: Rec, F) -> dict:
        w = window(r, 0.5, 4.5)
        dx = r.d["xy"][w][-1] - r.d["xy"][w][0]
        turn = window(r, 4.5, 6.5)
        p, rl = window(r, 8.0, 8.7), window(r, 9.2, 9.9)
        return {**common_metrics(r), "walk_dist_m": float(np.linalg.norm(dx)),
                "walk_speed_mps": float(np.linalg.norm(dx) / 4.0),
                "turn_deg": float(np.degrees(r.d["yaw"][turn][-1] - r.d["yaw"][turn][0])),
                "body_pitch_tilt_deg": float(r.d["tilt"][p].mean()),
                "body_roll_tilt_deg": float(r.d["tilt"][rl].mean())}  # fmt: skip

    out.append(Skill(
        "walk", "Walk and stand", ["velstand.onnx"], {"walking": "velstand.onnx"},
        [Run("velstand", {"command": walk}, 11.0)], 1,
        ["perpetual · the manifest's walk slot", "stands still at zero command (no stand net)"],
        [TW, "Walks on the twist; standing, body roll/pitch tilt the trunk."],
        [0, 1, 2, 10, 11],
        lambda r, k: twist_live(r, k, [("yaw", f"{np.degrees(r.d['yaw'][k]):+.0f}", "deg",
                                         False)]),  # fmt: skip
        walk_metrics,
        "walks >= 0.2 m in 4 s at 0.3 m/s, tilt < 30 deg throughout",
        lambda m: m["walk_dist_m"] >= 0.2 and m["max_tilt_deg"] < 30,
        lambda m: [f"walked {m['walk_dist_m']:.2f} m in 4 s ({m['walk_speed_mps']:.2f} m/s)",
                   f"turned {m['turn_deg']:+.0f} deg in 2 s at wz 0.6",
                   f"body pitch 0.3 rad: tilt {m['body_pitch_tilt_deg']:.0f} deg; "
                   f"roll 0.3: {m['body_roll_tilt_deg']:.0f} deg"],
        (0, 2.0, 3.0, "two steps"), (0, 0.5, 5.5),
        dict(azimuth=150, elevation=-14, distance=0.68, z=0.1, track=True),
    ))  # fmt: skip

    # 2. the earlier pair: alpha_walking + alpha_stand, infer_policy's |twist| switch
    alpha = schedule([(0, cmd()), (1.0, cmd(0.3)), (4.5, cmd()),
                      (5.5, cmd(body=(0, 0, -0.03, 0, 0, 0))),
                      (6.7, cmd(body=(0, 0, 0, 0.3, 0, 0))),
                      (7.9, cmd(body=(0, 0, 0, 0, -0.3, 0))), (9.1, cmd())])  # fmt: skip

    def alpha_metrics(r: Rec, F) -> dict:
        w = window(r, 1.0, 4.5)
        dx = r.d["xy"][w][-1] - r.d["xy"][w][0]
        z0 = r.d["z"][window(r, 5.0, 5.5)].mean()
        zl = r.d["z"][window(r, 6.2, 6.7)].mean()
        return {**common_metrics(r), "walk_dist_m": float(np.linalg.norm(dx)),
                "body_z_drop_cm": float((z0 - zl) * 100),
                "body_roll_tilt_deg": float(r.d["tilt"][window(r, 7.4, 7.9)].mean()),
                "body_pitch_tilt_deg": float(r.d["tilt"][window(r, 8.6, 9.1)].mean()),
                "switches": float((r.policy[1:] != r.policy[:-1]).sum())}  # fmt: skip

    out.append(Skill(
        "alpha", "alpha_walking + alpha_stand", ["alpha_walking.onnx", "alpha_stand.onnx"],
        {"walking": "alpha_walking.onnx", "standing": "alpha_stand.onnx"},
        [Run("alpha pair", {"command": alpha, "onnx": P("alpha_walking.onnx"),
                            "skill_onnx": {"standing": P("alpha_stand.onnx")}}, 9.6)], 1,
        ["perpetual pair, the set before velstand", "infer_policy.py: |twist| <= 0.05 -> stand net",
         "robotd no longer loads alpha_stand"],
        [TW, "Walk net on a twist; the stand net reads body z/roll/pitch."],
        [0, 1, 2, 9, 10, 11],
        lambda r, k: twist_live(r, k),
        alpha_metrics,
        "walks >= 0.2 m, hands over to alpha_stand at zero twist, tilt < 30 deg",
        lambda m: m["walk_dist_m"] >= 0.2 and m["switches"] >= 2 and m["max_tilt_deg"] < 30,
        lambda m: [f"walked {m['walk_dist_m']:.2f} m in 3.5 s; {m['switches']:.0f} net switches",
                   f"body z -3 cm: trunk {m['body_z_drop_cm']:+.1f} cm lower",
                   f"body roll 0.3: tilt {m['body_roll_tilt_deg']:.0f} deg; pitch -0.3: "
                   f"{m['body_pitch_tilt_deg']:.0f} deg"],
        (0, 4.3, 5.3, "walk -> stand hand-off"), (0, 3.5, 8.5),
        dict(azimuth=150, elevation=-14, distance=0.68, z=0.1, track=True),
    ))  # fmt: skip

    # 3. sit and stand: alpha_sitstand with robotd's cycle
    T_SIT, T_STAND = 4.0, 7.0
    sit_cmd = schedule([(0, cmd()), (0.5, cmd(0.3)), (2.5, cmd()), (9.5, cmd(0.3))])
    sit_cfg = {"command": sit_cmd, "skill_onnx": {"sitstand": P("alpha_sitstand.onnx")},
               "events": ((T_SIT, "sit"), (T_STAND, "sit"))}  # fmt: skip
    sweep = []  # the same cycle over 18 timings, with and without robotd's hand-off
    for rise, who in ((F["sit_rise"], "robotd"), (None, "infer_policy")):
        for walk_s in (0.0, 2.0, 3.0):
            for settle in (1.0, 2.0, 3.0):
                for seat in (2.0, 4.0):
                    ts = walk_s + settle
                    c = schedule([(0, cmd(0.3 if walk_s else 0.0)), (walk_s, cmd())])
                    sweep.append(Run(
                        f"sweep {who}: walk {walk_s:g} s, settle {settle:g} s, seat {seat:g} s",
                        {"command": c, "sit_rise_s": rise,
                         "events": ((ts, "sit"), (ts + seat, "sit")),
                         "skill_onnx": {"sitstand": P("alpha_sitstand.onnx")}},
                        ts + seat + 4))  # fmt: skip

    def sit_note(rows: list[dict]) -> list[str]:
        rd = [r for r in rows if r["run"].startswith("sweep robotd")]
        ip = [r for r in rows if r["run"].startswith("sweep infer_policy")]
        up = lambda rs: sum(r["end_tilt_deg"] < 15 for r in rs)  # noqa: E731
        tip = sum(r["rise_max_tilt_deg"] > 60 for r in ip)
        return [
            f"The same cycle over {len(ip)} timings (walk 0-3 s, settle 1-3 s, seat 2-4 s):",
            f"sitstand's rise tipped past 60 deg in {tip}/{len(ip)}.",
            f"Upright at the end: robotd (hands to velstand) {up(rd)}/{len(rd)}, "
            f"infer_policy.py (keeps sitstand) {up(ip)}/{len(ip)}.",
        ]

    def sit_metrics(r: Rec, F) -> dict:
        (t_sit, _), (t_stand, _) = r.run.cfg["events"]
        z_stand = r.d["z"][window(r, t_sit - 0.5, t_sit)].mean()
        z_seat = r.d["z"][window(r, t_stand - 0.5, t_stand)].mean()
        after = r.t >= t_stand
        return {**common_metrics(r), "stand_z_cm": float(z_stand * 100),
                "seat_z_cm": float(z_seat * 100), "sit_drop_cm": float((z_stand - z_seat) * 100),
                "rise_max_tilt_deg": float(r.d["tilt"][after].max()),
                "seated_max_tilt_deg": float(r.d["tilt"][(r.t >= t_sit) & ~after].max()),
                }  # fmt: skip

    out.append(Skill(
        "sit", "Sit and stand", ["alpha_sitstand.onnx", "velstand.onnx"],
        {"walking": "velstand.onnx", "sit": "alpha_sitstand.onnx"},
        [Run("robotd cycle", {**sit_cfg, "sit_rise_s": F["sit_rise"]}, 11.5),
         Run("infer_policy (sitstand keeps the stand)", sit_cfg, 11.5), *sweep], 1,
        [f"scripted · seat settles {F['sit_ramp']:g} s, rise {F['sit_rise']:g} s (manifest)",
         "then robotd hands back to velstand;", "infer_policy.py keeps sitstand running"],
        [TW, "vx slot = posture flag: 1 sit, 0 stand. Head slots live."],
        [0, 3, 4, 5, 6],
        lambda r, k: [("trunk height", f"{r.d['z'][k] * 100:.1f}", "cm", True),
                      ("tilt", f"{r.d['tilt'][k]:.0f}", "deg", False),
                      ("posture flag", f"{r.command[k][0]:.0f}" if r.policy[k] == "sit" else "-",
                       "", False)],  # fmt: skip
        sit_metrics,
        "trunk drops >= 3 cm seated; ends upright (tilt < 15 deg, z >= 10 cm)",
        lambda m: m["sit_drop_cm"] >= 3 and m["end_tilt_deg"] < 15 and m["end_trunk_z_m"] >= 0.1,
        lambda m: [f"seat {m['sit_drop_cm']:.1f} cm lower ({m['stand_z_cm']:.1f} -> "
                   f"{m['seat_z_cm']:.1f} cm)",
                   f"rise: tilt peaks at {m['rise_max_tilt_deg']:.0f} deg; "
                   f"end {m['end_tilt_deg']:.0f} deg"],
        (0, T_STAND, T_STAND + 1.2, "the rise"), (0, 3.5, 8.5),
        dict(azimuth=135, elevation=-12, distance=0.7, z=0.09, track=True),
        note=sit_note,
    ))  # fmt: skip

    # 4. ground pick
    def pick_metrics(r: Rec, F) -> dict:
        i = int(np.argmin(r.d["mouth"]))
        return {**common_metrics(r), "mouth_min_cm": float(r.d["mouth"][i] * 100),
                "mouth_min_t_s": float(r.t[i] - 1.5),
                "stand_z_cm": float(r.d["z"][window(r, 1.0, 1.5)].mean() * 100)}  # fmt: skip

    def pick_live(r: Rec, k: int) -> list:
        ph = (np.degrees(np.arctan2(r.command[k][1], r.command[k][0])) % 360) / 360
        return [("mouth tip height", f"{r.d['mouth'][k] * 100:.1f}", "cm", True),
                ("phase", f"{ph:.2f}" if r.policy[k] == "ground_pick" else "-", "", False),
                ("trunk height", f"{r.d['z'][k] * 100:.1f}", "cm", False),
                ("tilt", f"{r.d['tilt'][k]:.0f}", "deg", False)]  # fmt: skip

    out.append(Skill(
        "pick", "Ground pick", ["alpha_ground_pick.onnx", "velstand.onnx"],
        {"walking": "velstand.onnx", "ground_pick": "alpha_ground_pick.onnx"},
        [Run("ground pick", {"skill_onnx": {"ground_pick": P("alpha_ground_pick.onnx")},
                             "events": ((1.5, "ground_pick"),)}, 6.5)], 1,
        [f"phase clock, period {F['pick_period']:g} s, ends at {F['pick_end']:g}",
         f"= {F['pick_period'] * F['pick_end']:g} s (manifest = infer_policy.py)"],
        [TW, "twist slots = phase clock (cos 2πφ, sin 2πφ, 0); rest zero."],
        [0, 1, 2],
        pick_live, pick_metrics,
        "mouth tip within 5 cm of the floor, upright at the end (tilt < 15 deg)",
        lambda m: m["mouth_min_cm"] < 5 and m["end_tilt_deg"] < 15,
        lambda m: [f"mouth tip down to {m['mouth_min_cm']:.1f} cm, "
                   f"{m['mouth_min_t_s']:.1f} s into the pick",
                   f"back to velstand: tilt {m['end_tilt_deg']:.1f} deg"],
        (0, 2.2, 3.2, "the reach"), (0, 1.0, 6.0),
        dict(azimuth=115, elevation=-8, distance=0.58, z=0.08, track=False),
    ))  # fmt: skip

    # 5-6. kicks
    def kick_metrics(r: Rec, F) -> dict:
        k0 = r.k(r.run.cfg["events"][0][0])
        b0, b1 = r.d["ball"][k0], r.d["ball"][-1]
        dv = b1[:2] - b0[:2]
        ang = np.degrees(np.arctan2(dv[1], dv[0]) - r.d["yaw"][k0])
        return {**common_metrics(r), "ball_peak_mps": float(r.d["ball_speed"][k0:].max()),
                "ball_travel_m": float(np.linalg.norm(dv)),
                "ball_dir_deg": float((ang + 180) % 360 - 180)}  # fmt: skip

    def kick_live(r: Rec, k: int) -> list:
        k0 = r.k(r.run.cfg["events"][0][0])
        dist = np.linalg.norm(r.d["ball"][k][:2] - r.d["ball"][k0][:2]) if k >= k0 else 0.0
        return [("ball speed", f"{r.d['ball_speed'][k]:.2f}", "m/s", True),
                ("ball travel", f"{dist:.2f}", "m", False),
                ("tilt", f"{r.d['tilt'][k]:.0f}", "deg", False),
                ("trunk height", f"{r.d['z'][k] * 100:.1f}", "cm", False)]  # fmt: skip

    def kick_note(rows: list[dict]) -> list[str]:
        out = [
            f"{r['run']}: ball {r['ball_travel_m']:.2f} m, peak {r['ball_peak_mps']:.2f} m/s"
            for r in rows
            if not r["run"].startswith("sweep")
        ]
        s = [r for r in rows if r["run"].startswith("sweep")]
        bt = [r["ball_travel_m"] for r in s]
        out.append(f"{len(s)} trigger times 1-3 s: pass {sum(r['success'] for r in s)}/{len(s)}, "
                   f"ball {min(bt):.2f}-{max(bt):.2f} m")  # fmt: skip
        return out

    for side in ("left", "right"):
        f = f"ball_kick_{side}.onnx"
        kcfg = lambda t, w, side=side, f=f: {  # noqa: E731
            "scene": "ball", "skill_onnx": {f"kick_{side}": P(f)}, "events": ((t, f"kick_{side}"),),
            "behavior_s": {"kick_left": w, "kick_right": w, "roulade": F["roulade_s"]}}  # fmt: skip
        runs = [
            Run(f"window {w:g} s ({src})", kcfg(1.5, w), 6.0, ball=side)
            for w, src in ((F["kick_s"], "manifest"), (F["ip_kick"], "infer_policy.py"))
        ]
        runs += [
            Run(f"sweep @ {t:.1f} s", kcfg(t, F["kick_s"]), t + 4.5, ball=side)
            for t in (1.0, 1.5, 2.0, 2.5, 3.0)
        ]
        out.append(Skill(
            f"kick_{side}", f"Kick, {side} foot", [f, "velstand.onnx"],
            {"walking": "velstand.onnx", f"kick_{side}": f}, runs, 1,
            [f"one-shot · window {F['kick_s']:g} s (manifest)",
             f"infer_policy.py default {F['ip_kick']:g} s ({F['ip_kick_ref']})",
             "ball 70 mm / 15 g, placed as infer_policy.py does"],
            [TW, "All zero: the kick nets were trained on a zero command."],
            [],
            kick_live, kick_metrics,
            "ball travels >= 0.3 m within 45 deg of the heading; tilt < 30 deg",
            lambda m: (m["ball_travel_m"] >= 0.3 and abs(m["ball_dir_deg"]) < 45
                       and m["max_tilt_deg"] < 30),
            lambda m: [f"ball: peak {m['ball_peak_mps']:.2f} m/s, {m['ball_travel_m']:.2f} m "
                       f"in 4.5 s", f"direction {m['ball_dir_deg']:+.0f} deg off the heading",
                       f"robot tilt peaked at {m['max_tilt_deg']:.1f} deg"],
            (0, 1.45, 2.25, "the kick"), (0, 1.0, 6.0),
            dict(azimuth=115, elevation=-12, distance=0.85, z=0.07, x=0.22, track=False),
            note=kick_note,
        ))  # fmt: skip

    # 7. roulade: one press (manifest window) vs the button held (robotd chains windows)
    rcfg = {"skill_onnx": {"roulade": P("roulade.onnx")}, "events": ((1.0, "roulade"),)}
    rbs = {"kick_left": F["kick_s"], "kick_right": F["kick_s"], "roulade": F["roulade_s"]}

    def roll_metrics(r: Rec, F) -> dict:
        i = r.policy == "roulade"
        return {**common_metrics(r), "rotation_deg": float(r.d["rot"][-1]),
                "rotation_max_deg": float(r.d["rot"].max()),
                "roulade_net_s": float(i.sum() * 0.02),
                "travel_m": float(np.linalg.norm(r.d["xy"][-1] - r.d["xy"][0]))}  # fmt: skip

    trig = np.round(np.arange(1.0, 3.01, 0.2), 1)
    rsweep = [Run(f"sweep {lab} @ {t:.1f} s", {**rcfg, "events": ((t, "roulade"),),
                                                "behavior_s": rbs, "chain": ch}, t + 4.0)
              for lab, ch in (("one press", 0), ("held", 1)) for t in trig]  # fmt: skip

    def roll_note(rows: list[dict]) -> list[str]:
        out = [
            f"{r['run']}: {r['rotation_deg']:.0f} deg, end tilt {r['end_tilt_deg']:.0f} deg"
            for r in rows
            if not r["run"].startswith("sweep")
        ]
        for lab in ("one press", "held"):
            s = [r for r in rows if r["run"].startswith(f"sweep {lab}")]
            out.append(
                f"{lab}, triggered at {len(s)} times {trig[0]:g}-{trig[-1]:g} s: "
                f"full roll {sum(r['success'] for r in s)}/{len(s)}"
            )
        return out

    out.append(Skill(
        "roulade", "Roulade (forward roll)", ["roulade.onnx", "velstand.onnx"],
        {"walking": "velstand.onnx", "roulade": "roulade.onnx"},
        [Run(f"one press: {F['roulade_s']:g} s window (manifest)",
             {**rcfg, "behavior_s": rbs}, 5.0),
         Run(f"button held: 2 x {F['roulade_s']:g} s (robotd chain)",
             {**rcfg, "behavior_s": rbs, "chain": 1}, 5.0),
         Run(f"infer_policy.py: one {F['ip_roulade']:g} s window",
             {**rcfg, "behavior_s": {**rbs, "roulade": F["ip_roulade"]}}, 5.0), *rsweep], 2,
        [f"one-shot · window {F['roulade_s']:g} s, chains while held (manifest)",
         f"infer_policy.py default {F['ip_roulade']:g} s ({F['ip_roulade_ref']})"],
        [TW, "All zero."],
        [],
        lambda r, k: [("forward rotation", f"{r.d['rot'][k]:.0f}", "deg", True),
                      ("trunk height", f"{r.d['z'][k] * 100:.1f}", "cm", False),
                      ("tilt", f"{r.d['tilt'][k]:.0f}", "deg", False)],  # fmt: skip
        roll_metrics,
        "ends a full turn forward (rotation >= 330 deg) and upright (tilt < 15 deg)",
        lambda m: m["rotation_deg"] >= 330 and m["end_tilt_deg"] < 15,
        lambda m: [f"rotation: peak {m['rotation_max_deg']:.0f} deg, final "
                   f"{m['rotation_deg']:.0f} deg; end tilt {m['end_tilt_deg']:.0f} deg",
                   f"roulade net ran {m['roulade_net_s']:.2f} s"],
        (1, 1.2, 2.2, "over the head"), (1, 0.5, 5.0),
        dict(azimuth=120, elevation=-12, distance=0.62, z=0.08, track=True),
        note=roll_note,
    ))  # fmt: skip

    # 8. roller
    roll_kw = {"scene": "rollers", "onnx": P("roller.onnx"), "action_scale": F["roller_scale"]}
    roller = schedule([(0, cmd()), (0.5, cmd(0.6)), (5.0, cmd(0.6, 0, 0.3)), (6.5, cmd(0.6)),
                       (8.0, cmd()), (9.5, cmd(-0.5)), (12.0, cmd())], vx_accel=1.0)  # fmt: skip
    probes = [
        Run(
            f"probe vx {vx:+.1f} from standstill, 8 s",
            {**roll_kw, "command": schedule([(0, cmd(vx))], vx_accel=1.0)},
            8.0,
        )
        for vx in (0.2, 0.4, 0.6, -0.5)
    ]

    def roller_metrics(r: Rec, F) -> dict:
        m = {
            **common_metrics(r),
            "path_m": float(r.d["path"][-1]),
            "top_speed_mps": float(r.d["fwd"].max()),
            "wheel_peak_rad_s": float(r.wheel.max()),
        }
        if r.run.name.startswith("probe"):
            h = np.array([np.cos(r.d["yaw"][0]), np.sin(r.d["yaw"][0])])
            m["net_m"] = float((r.d["xy"][-1] - r.d["xy"][0]) @ h)  # along the start heading
            return m
        turn = window(r, 5.0, 6.5)
        m["turn_deg"] = float(np.degrees(r.d["yaw"][turn][-1] - r.d["yaw"][turn][0]))
        coast = np.flatnonzero((r.t >= 8.0) & (np.abs(r.d["fwd"]) < 0.02))
        m["stop_s"] = float(r.t[coast[0]] - 8.0) if len(coast) else float("nan")
        m["back_speed_mps"] = float(r.d["fwd"][window(r, 10.5, 12.0)].mean())
        return m

    out.append(Skill(
        "roller", "Roller skates", ["roller.onnx"], {"walking": "roller.onnx"},
        [Run("roller", {**roll_kw, "command": roller}, 12.5), *probes], 1,
        [f"perpetual · rollers scene · action scale {F['roller_scale']:g} (manifest)",
         "trained as Velocity-Swizzle (ONNX metadata)", "joystick vx slewed at 1 m/s² (robotd)"],
        [TW, "vx push (+) / back (-), 0 = coast; wz slot = heading error."],
        [0, 2],
        lambda r, k: twist_live(r, k, [("wheel speed", f"{r.wheel[k]:.1f}", "rad/s", True)]),
        roller_metrics,
        "covers >= 1 m of path, tilt < 30 deg throughout",
        lambda m: m["path_m"] >= 1.0 and m["max_tilt_deg"] < 30,
        lambda m: [f"path {m['path_m']:.2f} m, top speed {m['top_speed_mps']:.2f} m/s",
                   f"cmd[2] +0.3 for 1.5 s: turned {m['turn_deg']:+.0f} deg",
                   f"vx 0: stopped in {m['stop_s']:.1f} s; vx -0.5: "
                   f"{m['back_speed_mps']:+.2f} m/s"],
        (0, 3.0, 3.8, "the swizzle"), (0, 0.5, 5.5),
        dict(azimuth=150, elevation=-14, distance=0.7, z=0.09, track=True),
        note=lambda rows: ["vx held 8 s from standstill, m along the heading: " + " · ".join(
                               f"{r['run'].split()[2]}: {r['net_m']:+.2f}"
                               for r in rows if r["run"].startswith("probe")),
                           "Swizzle cfg (pinned): vx < 0 = go backward, not brake."],
    ))  # fmt: skip

    # 9. crouch on rollers: the roller's ground-pick slot
    T_CROUCH = 5.0
    crouch = schedule([(0, cmd()), (0.5, cmd(0.6)), (T_CROUCH, cmd())], vx_accel=1.0)

    def crouch_metrics(r: Rec, F) -> dict:
        i = r.policy == "ground_pick"
        k0 = r.k(T_CROUCH)
        z0 = r.d["z"][window(r, T_CROUCH - 0.5, T_CROUCH)].mean()
        return {**common_metrics(r), "entry_speed_mps": float(r.d["fwd"][k0]),
                "glide_m": float(r.d["path"][i][-1] - r.d["path"][i][0]),
                "crouch_drop_cm": float((z0 - r.d["z"][i].min()) * 100),
                "stand_z_cm": float(z0 * 100)}  # fmt: skip

    def crouch_live(r: Rec, k: int) -> list:
        ph = (np.degrees(np.arctan2(r.command[k][1], r.command[k][0])) % 360) / 360
        return twist_live(r, k, [("phase", f"{ph:.2f}" if r.policy[k] == "ground_pick" else "-",
                                  "", False)])  # fmt: skip

    out.append(Skill(
        "crouch", "Roller crouch", ["roller_crouch.onnx", "roller.onnx"],
        {"walking": "roller.onnx", "ground_pick": "roller_crouch.onnx"},
        [Run("crouch at speed", {**roll_kw, "command": crouch,
                                  "skill_onnx": {"ground_pick": P("roller_crouch.onnx")},
                                  "ground_pick_period": F["crouch_period"],
                                  "events": ((T_CROUCH, "ground_pick"),)}, 10.5)], 1,
        [f"phase clock, period {F['crouch_period']:g} s, ends at {F['crouch_end']:g} "
         f"(manifest)", f"action scale {F['crouch_scale']:g}; robotd's ground-pick slot",
         "on rollers"],
        [TW, "twist slots = phase clock (cos 2πφ, sin 2πφ, 0); rest zero."],
        [0, 1, 2],
        crouch_live, crouch_metrics,
        "trunk drops >= 3 cm and comes back (end within 1 cm), tilt < 30 deg",
        lambda m: (m["crouch_drop_cm"] >= 3 and abs(m["end_trunk_z_m"] * 100 - m["stand_z_cm"])
                   < 1 and m["max_tilt_deg"] < 30),
        lambda m: [f"entered at {m['entry_speed_mps']:.2f} m/s; glided {m['glide_m'] * 100:.0f} cm",
                   f"trunk {m['crouch_drop_cm']:.1f} cm lower, then back up"],
        (0, T_CROUCH - 0.2, T_CROUCH + 0.8, "the drop"), (0, 3.0, 8.0),
        dict(azimuth=150, elevation=-14, distance=0.62, z=0.08, track=True),
    ))  # fmt: skip
    return out


# --- metrics ------------------------------------------------------------------------------------
def measure(sk: Skill, F: dict) -> tuple[list[Rec], list[dict]]:
    recs, rows = [], []
    for i, run in enumerate(sk.runs):
        r = capture(run)
        if i < sk.n_shown:
            recs.append(r)
        m = sk.metrics(r, F)
        probe = run.name.startswith("probe")  # a command sweep, not an attempt at the skill
        rows.append({"skill": sk.key, "run": run.name, "shown": i < sk.n_shown,
                     "onnx": " + ".join(sk.files), "scene": run.cfg.get("scene", "default"),
                     "seconds": run.seconds, "criterion": "-" if probe else sk.criterion,
                     "success": None if probe else bool(sk.success(m)), **m})  # fmt: skip
    return recs, rows


# --- drawing ------------------------------------------------------------------------------------
def _text(draw, xy, s, size, color=theme.FG, mono=False, weight="regular", anchor="la"):
    draw.text(xy, s, font=theme.font(size, mono=mono, weight=weight), fill=theme.rgb(color),
              anchor=anchor)  # fmt: skip


def _wrap(draw, s: str, size: int, width: int, mono=False) -> list[str]:
    fnt = theme.font(size, mono=mono)
    lines, line = [], ""
    for word in s.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return [*lines, line]


def attribute(frame: np.ndarray) -> np.ndarray:
    """Every rendered Microduck frame passes through here: the meshes' licence line."""
    h = frame.shape[0]
    size = 13 if h >= 400 else 11
    return compose.label(frame, ATTRIBUTION, pos="bl", size=size, color=theme.FG,
                         weight="regular", pill_alpha=0.7, margin=8)  # fmt: skip


class Cam:
    """Fixed, or tracking the trunk through a zero-phase low-pass (no jitter, no lag)."""

    def __init__(self, r: Rec, spec: dict, tau: float = 0.7):
        self.spec = spec
        xy = r.pq[:, :2].copy()
        if spec.get("track"):
            a = 1 - np.exp(-0.005 / tau)
            for rng in (range(1, len(xy)), range(len(xy) - 2, -1, -1)):
                step = 1 if rng.step == 1 else -1
                for i in rng:
                    xy[i] = xy[i - step] + a * (xy[i] - xy[i - step])
        else:
            xy[:] = r.pq[0, :2]
        self.xy = xy

    def at(self, p: int, spec: dict | None = None) -> mujoco.MjvCamera:
        s = spec or self.spec
        x, y = self.xy[p]
        return render.free_camera(lookat=(x + s.get("x", 0.0), y, s["z"]), distance=s["distance"],
                                  azimuth=s["azimuth"], elevation=s["elevation"])  # fmt: skip


class Painter:
    """Renders recorded states: duck view + chapter panel."""

    def __init__(self):
        self.renderers: dict = {}
        self.datas: dict = {}

    def duck(self, r: Rec, p: int, cam: mujoco.MjvCamera, size: tuple[int, int]) -> np.ndarray:
        key = (id(r.model), size)
        if key not in self.renderers:
            self.renderers[key] = render.Renderer(r.model, size)
            self.datas[id(r.model)] = mujoco.MjData(r.model)
        d = self.datas[id(r.model)]
        d.qpos[:] = r.pq[p]
        d.qvel[:] = r.pv[p]
        mujoco.mj_forward(r.model, d)
        return self.renderers[key].render(d, camera=cam)

    def close(self):
        for rr in self.renderers.values():
            rr.close()


def net_label(sk: Skill, policy: str) -> str:
    return sk.nets.get(policy, policy)


def panel(sk: Skill, num: int, total: int, r: Rec, k: int, run_label: str, res: list[str],
          ok: bool, note: list[str]) -> np.ndarray:  # fmt: skip
    img = Image.new("RGB", (PANEL_W, H), theme.rgb(theme.BG))
    dr = ImageDraw.Draw(img)
    x, w = 26, PANEL_W - 52
    dr.rectangle((0, 0, 2, H), fill=theme.rgb(theme.PANEL))
    _text(dr, (x, 24), f"MICRODUCK SKILLS  {num}/{total}", 14, theme.MUTED, mono=True)
    _text(dr, (x, 46), sk.title, 30, theme.FG, weight="semibold")
    y = 88
    _text(dr, (x, y), "  ".join(sk.files), 15, theme.ACCENT_2, mono=True)
    y += 26
    for line in sk.timing:
        _text(dr, (x, y), line, 14, theme.MUTED)
        y += 19
    # the command
    y += 12
    _text(dr, (x, y), "COMMAND  13-D", 13, theme.MUTED, mono=True)
    y += 20
    for line in _wrap(dr, sk.command[1], 15, w):
        _text(dr, (x, y), line, 15, theme.FG)
        y += 20
    c = r.command[k]
    groups = (("twist", range(0, 3)), ("head ", range(3, 7)), ("body ", range(7, 13)))
    for name, idx in groups:
        _text(dr, (x, y + 2), name, 13, theme.MUTED, mono=True)
        cx = x + 52
        for i in idx:
            col = theme.ACCENT if i in sk.used else theme.MUTED
            _text(dr, (cx, y), f"{c[i]:+.2f}", 15, col, mono=True)
            cx += 63
        y += 21
    # live
    y += 14
    _text(dr, (x, y), "LIVE", 13, theme.MUTED, mono=True)
    net = net_label(sk, r.policy[k])
    gait = r.policy[k] in ("walking", "standing")
    _text(dr, (x + 64, y - 2), net, 15, theme.FG if gait else theme.ACCENT, mono=True)
    y += 24
    for label, val, unit, acc in sk.live(r, k):
        _text(dr, (x, y + 4), label, 15, theme.MUTED)
        _text(dr, (x + 250, y), val, 22, theme.ACCENT if acc else theme.FG, mono=True,
              anchor="ra")  # fmt: skip
        _text(dr, (x + 258, y + 6), unit, 14, theme.MUTED)
        y += 28
    if note:
        y += 8
        _text(dr, (x, y), "COMPARED (measured)", 13, theme.MUTED, mono=True)
        y += 20
        for line in note:
            for sub in _wrap(dr, line, 14, w):
                _text(dr, (x, y), sub, 14, theme.FG)
                y += 18
    # the result of this run
    assert y <= H - 190, f"{sk.key}: panel text runs into the result box ({y})"
    y = H - 176
    dr.rounded_rectangle((x - 10, y - 10, x + w + 10, y + 96), radius=10,
                         fill=theme.rgb(theme.PANEL))  # fmt: skip
    _text(dr, (x, y), "MEASURED · " + run_label, 13, theme.MUTED, mono=True)
    yy = y + 20
    for line in res[:3]:
        _text(dr, (x, yy), line, 14, theme.FG)
        yy += 19
    _text(dr, (x, yy + 2), ("PASS  " if ok else "FAIL  ") + sk.criterion, 12,
          theme.ACCENT if ok else theme.BAD, mono=False)  # fmt: skip
    # the network timeline
    timeline(dr, sk, r, k, x, H - 62, w)
    return np.asarray(img)


def timeline(dr, sk: Skill, r: Rec, k: int, x: int, y: int, w: int) -> None:
    n = len(r.t)
    sx = lambda i: x + w * i / n  # noqa: E731
    starts = [0, *np.flatnonzero(r.policy[1:] != r.policy[:-1]) + 1, n]
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        gait = r.policy[a] in ("walking", "standing")
        dr.rectangle((sx(a), y, sx(b) - 2, y + 10),
                     fill=theme.rgb(theme.MUTED if gait else theme.ACCENT))  # fmt: skip
        name = net_label(sk, r.policy[a]).removesuffix(".onnx")
        fnt = theme.font(11, mono=True)
        if dr.textlength(name, font=fnt) < sx(b) - sx(a) - 4:
            dr.text((sx(a), y + 15), name, font=fnt, fill=theme.rgb(theme.MUTED))
    cx = sx(k)
    dr.rectangle((cx - 1, y - 5, cx + 1, y + 15), fill=theme.rgb(theme.FG))
    _text(dr, (x + w, y - 20), f"t {r.t[k]:4.1f} s", 12, theme.MUTED, mono=True, anchor="ra")


def duck_overlay(frame: np.ndarray, sk: Skill, r: Rec, k: int, tag: str, slow: bool):
    f = compose.label(frame, tag, pos="tl", size=18, color=theme.ACCENT if slow else theme.FG,
                      mono=True)  # fmt: skip
    net = net_label(sk, r.policy[k])
    gait = r.policy[k] in ("walking", "standing")
    f = compose.label(f, net, pos="tr", size=16, mono=True,
                      color=theme.FG if gait else theme.ACCENT)  # fmt: skip
    return attribute(f)


def chapter_frames(sk: Skill, num: int, total: int, recs: list[Rec], rows: list[dict],
                   pnt: Painter):  # fmt: skip
    """Yields the chapter's frames: each shown run in real time, then the slow replay."""
    cams = [Cam(r, sk.cam) for r in recs]
    note = sk.note(rows) if sk.note else []
    res = [(sk.result(row), row["success"], note) for row in rows[: sk.n_shown]]
    lead = len(recs) > 1
    for j, r in enumerate(recs):
        label = r.run.name if lead else "this run"
        tag = f"{'AB'[j]} · {r.run.name}" if lead else "real time"
        for i in range(int(round(r.run.seconds * FPS))):
            t = i / FPS
            p, k = r.p(t), r.k(t)
            duck = pnt.duck(r, p, cams[j].at(p), (H, DUCK_W))
            yield np.concatenate(
                [
                    duck_overlay(duck, sk, r, k, tag, False),
                    panel(sk, num, total, r, k, label, *res[j]),
                ],
                axis=1,
            )
    j, t0, t1, what = sk.slow
    r = recs[j]
    n = int(round((t1 - t0) / SLOW * FPS))
    for i in range(n):
        t = t0 + i * SLOW / FPS
        p, k = r.p(t), r.k(t)
        duck = pnt.duck(r, p, cams[j].at(p), (H, DUCK_W))
        tag = f"{SLOW:g}x slow motion · {what}"
        yield np.concatenate([duck_overlay(duck, sk, r, k, tag, True),
                              panel(sk, num, total, r, k, r.run.name if lead else "this run",
                                    *res[j])], axis=1)  # fmt: skip


def gif_cell(sk: Skill, recs: list[Rec], pnt: Painter) -> list[np.ndarray]:
    j, t0, t1 = sk.gif
    r = recs[j]
    a, b = r.p(t0), r.p(t1)
    spec = dict(sk.cam, distance=sk.cam["distance"] * 1.3)
    cam = Cam(r, spec)
    cam.xy[:] = r.pq[a:b, :2].mean(0)  # fixed per cell: GIFs hate moving checkerboards
    out = []
    for t in np.arange(t0, t1, 1 / GIF_FPS):
        p, k = r.p(t), r.k(t)
        f = pnt.duck(r, p, cam.at(p), (CELL, CELL))
        f = compose.label(f, sk.title, pos="tl", size=13, margin=6)
        net = net_label(sk, r.policy[k]).removesuffix(".onnx")
        gait = r.policy[k] in ("walking", "standing")
        f = compose.label(f, net, pos="bl", size=11, mono=True, margin=6,
                          color=theme.FG if gait else theme.ACCENT)  # fmt: skip
        out.append(f)
    return out


def text_card(title: str, lines: list[str]) -> np.ndarray:
    img = Image.new("RGB", (W, H), theme.rgb(theme.BG))
    dr = ImageDraw.Draw(img)
    _text(dr, (96, 80), title, 40, theme.FG, weight="semibold")
    y = 160
    for line in lines:
        acc = line.startswith("!")
        line = line.lstrip("!")
        for sub in _wrap(dr, line, 22, W - 192):
            _text(dr, (96, y), sub, 22, theme.ACCENT if acc else theme.FG)
            y += 32
        y += 12
    return np.asarray(img)


class Mp4:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.gen = imageio_ffmpeg.write_frames(
            str(path), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", quality=None,
            output_params=["-crf", "20"], macro_block_size=1, ffmpeg_log_level="error",
        )  # fmt: skip
        self.gen.send(None)
        self.n = 0

    def add(self, frames) -> None:
        for f in frames:
            assert f.shape == (H, W, 3), f.shape
            self.gen.send(np.ascontiguousarray(f))
            self.n += 1

    def close(self) -> None:
        self.gen.close()


# --- main ---------------------------------------------------------------------------------------
def print_table(df: pd.DataFrame, sks: list[Skill]) -> None:
    by = {s.key: s for s in sks}
    print("\n== Microduck skills (shown runs; data/micro/skills.parquet has every run)")
    for _, row in df[df.shown].iterrows():
        sk = by[row.skill]
        m = {c: row[c] for c in df.columns if isinstance(row[c], float) and not np.isnan(row[c])}
        print(f"[{'PASS' if row.success else 'FAIL'}] {sk.title} · {row.run}")
        for line in sk.result(m):
            print(f"       {line}")
    print("\n== other runs (variants and sweeps)")
    for sk in sks:
        if sk.note:
            for line in sk.note(df[df.skill == sk.key].to_dict("records")):
                print(f"  {sk.key:10s} {line}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_duck_arg(p)
    p.add_argument("--only", default="", help="comma-separated skill keys")
    p.add_argument("--no-media", action="store_true", help="metrics only")
    p.add_argument("--no-gif", action="store_true")
    p.add_argument("--out", default=None, help="video path (default media/micro/skills.mp4)")
    p.add_argument("--stills", default=None, help="dir: save a few frames per chapter")
    a = p.parse_args()
    if a.duck != "micro":
        sys.exit("skills.py is Microduck-only: Open Duck publishes one walking policy")
    duck = get_duck("micro")
    duck.fetch(verbose=False)
    F = vendor_facts()
    sks = skills(F)
    if a.only:
        keep = a.only.split(",")
        sks = [s for s in sks if s.key in keep]
    total = 9

    measured = {}
    rows = []
    for sk in sks:
        recs, rr = measure(sk, F)
        measured[sk.key] = (recs, rr)
        rows += rr
    df = pd.DataFrame(rows)
    if not a.only:
        out = data_dir("micro") / "skills.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out)
        print(f"wrote {out} ({len(df)} runs)")
    print_table(df, sks)
    if a.no_media:
        return

    pnt = Painter()
    keys = [s.key for s in skills(F)]
    path = Path(a.out) if a.out else media_dir("micro") / "skills.mp4"
    mp4 = Mp4(path)
    stills = Path(a.stills) if a.stills else None
    if stills:
        stills.mkdir(parents=True, exist_ok=True)
    if not a.only:
        mp4.add(video.fade([cards.title_frame(1, "Microduck skills", "Nine published policies, "
                                              "one at a time, in simulation", size=(H, W))]
                           * int(2.5 * FPS), n_in=8))  # fmt: skip
        intro = text_card("How to read this", [
            f"Policies: huggingface.co/{MICRO_HF_REPO} @ {MICRO_HF_REV[:7]} (Apache-2.0), "
            f"{len(MICRO_HF_SHA256) - 1} ONNX files, each obs[1,61] -> action[1,14].",
            "Sim: ducks/microduck.py, a port of microduck_rl's infer_policy.py that matches it "
            "bit for bit (check_parity.py), with the BAM model of the XL330 servos. "
            "Policy at 50 Hz, physics at 200 Hz.",
            "Timing: one-shot windows and phase periods from manifest.json, the file robotd "
            "reads. Where infer_policy.py's defaults differ, the panel says so.",
            "Action scale 1.0 as in infer_policy.py; roller and crouch 0.8 (manifest).",
            "Orange = a skill network driving; grey = the gait. Every number on screen is "
            "measured from the run shown.",
            f"!{ATTRIBUTION}. Media non-commercial.",
        ])  # fmt: skip
        mp4.add(video.fade([intro] * int(7 * FPS), n_in=6, n_out=6))
    for sk in sks:
        recs, rr = measured[sk.key]
        num = keys.index(sk.key) + 1
        frames = list(chapter_frames(sk, num, total, recs, rr, pnt))
        frames = video.fade(frames, n_in=5, n_out=5)
        if stills:
            for q in (0.05, 0.3, 0.55, 0.8, 0.97):
                i = int(q * (len(frames) - 1))
                video.write_png(stills / f"{num:02d}_{sk.key}_{i:04d}.png", frames[i])
        mp4.add(frames)
        print(f"chapter {num} {sk.key}: {len(frames) / FPS:.1f} s", flush=True)
    if not a.only:
        mp4.add(video.fade([cards.end_frame(1, size=(H, W))] * int(2.5 * FPS), n_in=8))
    mp4.close()
    print(f"wrote {path} ({mp4.n / FPS:.1f} s)")

    if a.no_gif or a.only:
        pnt.close()
        return
    cells = [gif_cell(sk, measured[sk.key][0], pnt) for sk in sks]
    pnt.close()
    n = min(len(c) for c in cells)
    grid = compose.grid([c[:n] for c in cells], cols=3, gap=GAP)
    gh, gw = grid[0].shape[:2]
    band = 30
    frames = []
    for g in grid:
        f = compose.solid((gh + band, gw))
        f[:gh] = g
        f = compose.label(f, ATTRIBUTION, pos=(8, gh + 6), size=13, pill=False, weight="regular")
        frames.append(f)
    gif = media_dir("micro") / "skills.gif"
    video.write_gif(gif, frames, fps=GIF_FPS, gif_fps=GIF_FPS, width=gw)
    print(
        f"wrote {gif} ({gif.stat().st_size / 1e6:.2f} MB, {len(frames)} frames, {gw}x{gh + band})"
    )


if __name__ == "__main__":
    main()
