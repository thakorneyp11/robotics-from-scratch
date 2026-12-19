"""A one-leg stance the kit's ankle can hold, for the GUIDE motion only (pose table, resets, shaping).

The kit's PD loop clips targets to the joint limits, so an ankle can deliver at most kp * gain * (limit - angle) each
way. The Temple reference's one-leg poses need about twice that about the stance ankle's pitch axis. Per one-foot tick
this rotates the body about the stance ankle (the stance foot held where it was) until the gravity torque about each
ankle axis sits mid-range of what that ankle can deliver there, cut by the sole's edges. The swing foot leaves the floor only once the centre of mass is over
the stance sole and is back down before it leaves. The scored reference is kept apart in DanceEnv, as with the turn.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import kit
from .reference import FOOT_BODIES, Motion

HEEL, TOE, SIDE = 0.05, 0.12, 0.025  # sole edges from the ankle, m (measured on the model)
EDGE = 12  # ticks over which the lean and the swing-foot hold blend in and out
INSIDE = 0.01  # m: the centre of mass may sit this far outside the sole and still count as over it
LEG = {0: slice(0, 6), 1: slice(6, 12)}  # joint indices of the left and right leg in the 23


class _Kin:
    def __init__(self, gain: float = 1.0):
        c = kit.interface()
        names = c["joint_order"]
        self.kp = np.asarray(c["kp"]) * gain
        self.lim = np.asarray(c["output"]["joint_limits"])
        self.model = mujoco.MjModel.from_xml_path(str(kit.asset()))
        self.data = mujoco.MjData(self.model)
        self.foot = [self.model.body(n).id for n in FOOT_BODIES]
        self.weight = float(self.model.body_mass.sum()) * 9.81
        self.ank = [
            [names.index(f"{s}_ankle_pitch_joint"), names.index(f"{s}_ankle_roll_joint")]
            for s in ("left", "right")
        ]
        self.jid = [
            [
                self.model.joint(f"{s}_ankle_pitch_joint").id,
                self.model.joint(f"{s}_ankle_roll_joint").id,
            ]
            for s in ("left", "right")
        ]
        self.sole = np.array([[HEEL, TOE], [SIDE, SIDE]]) * self.weight

    def pose(self, q: np.ndarray) -> None:
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def held(self, q: np.ndarray, f: int, d: np.ndarray) -> np.ndarray:
        """q with d added to foot f's ankle (pitch, roll) and the root moved so that foot keeps its world pose."""
        self.pose(q)
        p0, r0 = (
            self.data.xpos[self.foot[f]].copy(),
            self.data.xmat[self.foot[f]].reshape(3, 3).copy(),
        )
        q2 = q.copy()
        q2[7 + np.array(self.ank[f])] += d
        self.pose(q2)
        p1, r1 = (
            self.data.xpos[self.foot[f]].copy(),
            self.data.xmat[self.foot[f]].reshape(3, 3).copy(),
        )
        fix = r0 @ r1.T
        root = Rotation.from_quat(q[[4, 5, 6, 3]])
        q2[:3] = p0 + fix @ (q[:3] - p1)
        q2[3:7] = (Rotation.from_matrix(fix) * root).as_quat()[[3, 0, 1, 2]]
        return q2

    def budget(self, q: np.ndarray, f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gravity torque about foot f's ankle pitch and roll axes, and the most the ankle can deliver each way."""
        self.pose(q)
        need, lo, hi = np.zeros(2), np.zeros(2), np.zeros(2)
        for i in range(2):
            anchor, axis = self.data.xanchor[self.jid[f][i]], self.data.xaxis[self.jid[f][i]]
            need[i] = self.weight * np.dot(
                np.cross(self.data.subtree_com[1] - anchor, [0, 0, -1.0]), axis
            )
            a, (low, high) = q[7 + self.ank[f][i]], self.lim[self.ank[f][i]]
            lo[i] = -min(self.kp[self.ank[f][i]] * (a - low), self.sole[i][0])
            hi[i] = min(self.kp[self.ank[f][i]] * (high - a), self.sole[i][1])
        return need, lo, hi

    def com_from_ankle(self, q: np.ndarray, f: int) -> np.ndarray:
        """Centre of mass from foot f's ankle, m, horizontal (forward, left) in the foot's heading."""
        self.pose(q)
        r = self.data.xmat[self.foot[f]].reshape(3, 3)
        fwd = r[:2, 0] / np.linalg.norm(r[:2, 0])
        v = (self.data.subtree_com[1] - self.data.xpos[self.foot[f]])[:2]
        return np.array([v @ fwd, v @ [-fwd[1], fwd[0]]])

    def over_sole(self, q: np.ndarray, f: int) -> bool:
        """Is the centre of mass over foot f's sole (in the foot's own frame, within INSIDE)?"""
        self.pose(q)
        r = self.data.xmat[self.foot[f]].reshape(3, 3)
        x, y, _ = r.T @ (self.data.subtree_com[1] - self.data.xpos[self.foot[f]])
        return -HEEL - INSIDE <= x <= TOE + INSIDE and abs(y) <= SIDE + INSIDE


def ankle_offsets(motion: Motion, kin: _Kin | None = None) -> np.ndarray:
    """[ticks, 2] change to the stance ankle's (pitch, roll), radians, that puts the gravity torque mid-range; zero on
    ticks with both or no feet down. Two passes over the two axes on a 0.25 degree grid, as ankle_mid.py does."""
    kin = kin or _Kin()
    grid = np.radians(np.arange(-25, 25.01, 0.25))
    out = np.zeros((len(motion.qpos), 2))
    for t, st in enumerate(motion.stance):
        if st.sum() != 1:
            continue
        f, q, d = int(np.argmax(st)), motion.qpos[t].astype(float), np.zeros(2)
        for _ in range(2):
            for i in range(2):
                best = None
                for g in grid:
                    dd = d.copy()
                    dd[i] = g
                    a = q[7 + kin.ank[f][i]] + g
                    low, high = kin.lim[kin.ank[f][i]]
                    if not low <= a <= high:
                        continue
                    n, lo, hi = kin.budget(kin.held(q, f, dd), f)
                    if hi[i] <= lo[i]:
                        continue
                    e = abs(n[i] - (lo[i] + hi[i]) / 2)
                    if best is None or e < best[0]:
                        best = (e, g)
                if best is not None:
                    d[i] = best[1]
        out[t] = d
    return out


def _segments(stance: np.ndarray) -> list[tuple[int, int, int]]:
    """(first, last, stance foot) for each run of ticks with exactly one foot down."""
    one = stance.sum(1) == 1
    foot = np.argmax(stance, 1)
    segs, t = [], 0
    while t < len(stance):
        if one[t]:
            s = t
            while t + 1 < len(stance) and one[t + 1] and foot[t + 1] == foot[s]:
                t += 1
            segs.append((s, t, int(foot[s])))
        t += 1
    return segs


def _ramp(n: int, a: int, b: int, before: int = EDGE, after: int = EDGE) -> np.ndarray:
    """1 inside [a, b], smoothstep down to 0 over `before` ticks ahead of a and `after` ticks past b."""
    k = np.arange(n)
    u = np.clip(
        np.minimum((k - (a - before)) / max(before, 1), ((b + after) - k) / max(after, 1)), 0, 1
    )
    return u * u * (3 - 2 * u)


def cached_offsets(motion: Motion, kin: _Kin) -> np.ndarray:
    """ankle_offsets, kept in ~/.cache keyed by the motion and the kit contract (the solve takes about 3 minutes)."""
    key = hashlib.sha256(
        motion.qpos.astype(np.float64).tobytes()
        + motion.stance.tobytes()
        + kin.kp.tobytes()
        + kin.lim.tobytes()
    ).hexdigest()[:16]
    path = Path.home() / ".cache" / "g1dance" / f"lean-{key}.npy"
    if path.exists():
        return np.load(path)
    d = ankle_offsets(motion, kin)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, d)
    return d


def lean_motion(motion: Motion, offsets: np.ndarray | None = None, entry: int = 0) -> Motion:
    """The guide motion with a holdable one-leg stance. base_up follows the leaned body, so the shaping and the pose
    table agree; DanceEnv keeps the kit's base_up and joints for the scored terms.

    entry 0: the lean blends in over the first EDGE ticks of each one-foot phase and out over its last EDGE (first
    version). entry > 0: the weight moves over the stance foot in the `entry` ticks before lift-off, with both feet down,
    so the lean is full at lift-off, and blends out over the same length after touch-down; each length is cut to half
    the two-feet gap next to it so neighbouring phases never overlap."""
    kin = _Kin()
    d = cached_offsets(motion, kin) if offsets is None else offsets
    n = len(motion.qpos)
    qpos = motion.qpos.astype(float).copy()
    segs = _segments(motion.stance)
    for i, (a, b, f) in enumerate(segs):
        if b - a < 2 * EDGE:
            continue
        seg = uniform_filter1d(d[a : b + 1], size=9, axis=0, mode="nearest")
        if entry > 0:
            gap_in = a - (segs[i - 1][1] + 1 if i > 0 else 0)
            gap_out = (segs[i + 1][0] if i + 1 < len(segs) else n) - (b + 1)
            pre = min(entry, gap_in if i == 0 else gap_in // 2)
            post = min(entry, gap_out if i + 1 == len(segs) else gap_out // 2)
            w = _ramp(
                n, a, b, pre, post
            )  # full lean at lift-off, the weight shift done with both feet down
        else:
            pre = post = EDGE
            w = _ramp(
                n, a + EDGE, b - EDGE
            )  # full lean inside the phase, blending in and out at its two ends
        full = np.zeros((n, 2))
        full[a : b + 1] = seg
        full[max(0, a - pre) : a] = seg[0]
        full[b + 1 : b + 1 + post] = seg[-1]
        lean = full * w[:, None]
        # Swing foot: up only once the centre of mass is over the stance sole, down before it leaves.
        leaned = [kin.held(motion.qpos[t].astype(float), f, lean[t]) for t in range(a, b + 1)]
        over = np.array([kin.over_sole(q, f) for q in leaned])
        if over.any():
            up_from, up_to = a + int(np.argmax(over)), b - int(np.argmax(over[::-1]))
        else:
            up_from, up_to = b, b
        swing = LEG[1 - f]
        blend = (
            EDGE if entry > 0 else EDGE / 2
        )  # retimed: the swing leg rises later (over the sole later), so slower
        hold_in, hold_out = motion.qpos[a - 1, 7:][swing], motion.qpos[min(b + 1, n - 1), 7:][swing]
        for t in range(max(0, a - pre), min(n, b + 1 + post)):
            q = (
                kin.held(motion.qpos[t].astype(float), f, lean[t])
                if np.any(lean[t])
                else motion.qpos[t].astype(float)
            )
            if a <= t <= b:
                # blend the swing leg from its pose at lift-off to the reference after up_from, and back before up_to
                s_in = np.clip((t - up_from) / blend, 0, 1)
                s_out = np.clip((up_to - t) / blend, 0, 1)
                s_in, s_out = s_in * s_in * (3 - 2 * s_in), s_out * s_out * (3 - 2 * s_out)
                legs = q[7:].copy()
                target = legs[swing]
                held = hold_in if t - a < b - t else hold_out
                legs[swing] = held + (target - held) * min(s_in, s_out)
                q[7:] = legs
            qpos[t] = q
    return _finish(motion, qpos)


def shift_support(
    motion: Motion, ahead: float, left: float, entry: int = 0, foot: int = 0
) -> Motion:
    """A leaned guide (lean_motion's output) whose longest stance on `foot` (0 left, 1 right) has the centre of mass exactly `ahead` and `left`
    metres from the standing ankle, horizontally in the foot's heading. Only that ankle changes; the foot stays put and
    the body turns about it. Where that needs more ankle roll than the joint has (ticks 194-219 at 3.5 cm), the roll stops
    at its limit, the pitch still sets `ahead`, and the centre of mass stays a little to the right of `left`. Blended in over `entry` ticks before the stance and out after it, as lean_motion does. Why:
    a balance controller holds these poses 2-4 cm ahead of the ankle, best against noise at 4 cm; lean_motion alone leaves the centre of mass at about 0."""
    kin, n, goal = _Kin(), len(motion.qpos), np.array([ahead, left])
    segs = _segments(motion.stance)
    i = max(
        (k for k in range(len(segs)) if segs[k][2] == foot), key=lambda k: segs[k][1] - segs[k][0]
    )
    a, b, f = segs[i]
    gap_out = (segs[i + 1][0] if i + 1 < len(segs) else n) - (b + 1)
    gap_in = (a - segs[i - 1][1] - 1) // 2 if i > 0 else a
    pre, post = min(max(entry, EDGE), gap_in), min(max(entry, EDGE), gap_out // 2)

    def miss(q: np.ndarray, d: np.ndarray) -> np.ndarray:
        return kin.com_from_ankle(kin.held(q, f, d), f) - goal

    turn, d = np.zeros((n, 2)), np.zeros(2)
    for t in range(a, b + 1):
        q = motion.qpos[t].astype(float)
        for _ in range(20):
            e = miss(q, d)
            if np.abs(e).max() < 1e-6:
                break
            slope = np.stack([(miss(q, d + 1e-4 * np.eye(2)[k]) - e) / 1e-4 for k in range(2)], 1)
            d = d - np.linalg.solve(slope, e)
        else:
            raise RuntimeError(f"tick {t}: no ankle angles put the centre of mass at {goal}")
        turn[t] = d
        stop = np.clip(q[7 + kin.ank[f][1]] + d[1], *kin.lim[kin.ank[f][1]]) - q[7 + kin.ank[f][1]]
        if stop != d[1]:  # the roll is at its limit: solve the pitch alone
            p = np.array([d[0], stop])
            for _ in range(20):
                e = miss(q, p)[0]
                if abs(e) < 1e-6:
                    break
                p[0] -= e / ((miss(q, p + [1e-4, 0.0])[0] - e) / 1e-4)
            turn[t] = p
    turn[a - pre : a], turn[b + 1 : b + 1 + post] = turn[a], turn[b]
    turn *= _ramp(n, a, b, pre, post)[:, None]
    qpos = motion.qpos.astype(float).copy()
    for t in np.flatnonzero(np.any(turn != 0, axis=1)):
        own = qpos[t, 7 + np.array(kin.ank[f])]
        qpos[t] = kin.held(qpos[t], f, np.clip(own + turn[t], *kin.lim[kin.ank[f]].T) - own)
    return _finish(motion, qpos)


def plant(
    motion: Motion,
    planted: Motion,
    foot: int,
    first: int,
    last: int,
    before: int = 0,
    after: int = EDGE,
) -> Motion:
    """The guide with one foot (0 left, 1 right) kept at its pose in `planted` (the motion before any lean) over ticks
    first-last. Only that leg changes; the correction eases in over `before` ticks and out over `after`."""
    kin, qpos = _Kin(), motion.qpos.astype(float).copy()
    body, legs, lim = kin.foot[foot], 7 + np.arange(23)[LEG[foot]], kin.lim[LEG[foot]]

    def pose(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kin.pose(q)
        return kin.data.xpos[body].copy(), kin.data.xmat[body].reshape(3, 3).copy()

    def solve(t: int, guess: np.ndarray) -> np.ndarray:
        p0, r0 = pose(planted.qpos[t].astype(float))
        own = qpos[t, legs].copy()

        def miss(d: np.ndarray) -> np.ndarray:
            q = qpos[t].copy()
            q[legs] = own + d
            p, r = pose(q)
            return np.concatenate([p - p0, 0.1 * Rotation.from_matrix(r @ r0.T).as_rotvec()])

        # bounded by the joint limits; a pose out of reach ends at its nearest
        low, high = np.minimum(lim[:, 0] - own, 0.0), np.maximum(lim[:, 1] - own, 0.0)
        return least_squares(
            miss,
            np.clip(guess, low + 1e-6, high - 1e-6),
            bounds=(low, high),
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
        ).x

    fix, d = {}, np.zeros(6)
    for t in range(first, last + 1):
        fix[t] = d = solve(t, d)
    ease = lambda u: u * u * (3 - 2 * u)
    for j in range(1, before + 1):
        fix[first - j] = fix[first] * ease(1 - j / (before + 1))
    for j in range(1, after + 1):
        fix[last + j] = fix[last] * ease(1 - j / (after + 1))
    for t, d in fix.items():
        qpos[t, legs] = np.clip(qpos[t, legs] + d, lim[:, 0], lim[:, 1])
    return _finish(motion, qpos)


def flat_sole(motion: Motion, planted: Motion, until: int) -> Motion:
    """A leaned guide whose right foot stays where the reference has it planted up to tick `until` (the lean about the left
    foot otherwise lifts it up to 2.4 cm before lift-off)."""
    moved = np.flatnonzero(np.any(np.abs(motion.qpos - planted.qpos) > 1e-9, axis=1))
    return plant(motion, planted, 1, int(moved[moved <= until].min()), until)


def land(motion: Motion, planted: Motion, down: int = 450, hold: int = 464) -> Motion:
    """The landing after the first stand. The right foot is down at its place in the dance from tick `down` (the lean alone
    brings it down at 454), and the left foot stays down until tick `hold`, so the weight crosses with both feet on the
    floor; the left foot is then up by tick 480, as the dance asks."""
    motion = shift_support(
        motion, 0.035, -0.0075, 40, foot=1
    )  # the right stand as steady as the left one, mirrored
    motion = plant(motion, planted, 1, down, 460, before=12, after=4)
    return plant(motion, planted, 0, 456, hold, before=4, after=9)


def _finish(motion: Motion, qpos: np.ndarray) -> Motion:
    """motion with these poses: speeds by differences, and base_up turned by the same correction as the body."""
    sign = np.cumprod(
        np.concatenate([[1.0], np.where((qpos[1:, 3:7] * qpos[:-1, 3:7]).sum(1) < 0, -1.0, 1.0)])
    )
    qpos[:, 3:7] *= sign[:, None]
    rot = Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
    spin = (rot[:-1].inv() * rot[1:]).as_rotvec() * motion.fps
    qvel = np.concatenate(
        [
            np.gradient(qpos[:, :3], 1 / motion.fps, axis=0),
            np.vstack([spin, spin[-1:]]),
            np.gradient(qpos[:, 7:], 1 / motion.fps, axis=0),
        ],
        axis=1,
    )
    old = Rotation.from_quat(motion.qpos[:, [4, 5, 6, 3]])
    up = (rot * old.inv()).apply(
        motion.base_up
    )  # the kit's lean, turned by the same correction as the body
    return replace(motion, qpos=qpos, qvel=qvel, base_up=up)
