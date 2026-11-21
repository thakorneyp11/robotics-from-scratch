"""skills.mp4 + skills.gif: each trick in turn, from the best final checkpoints, CPU BAM sim.

  high jump at 1.0 A and at 1.75 A · stand on one foot · the jump onto one foot (it lands, then
  puts the other foot down) · a gap jump at 5 cm from standing · the planner refusing 15 cm ·
  the planner overridden: a jump into the pit (a film-only table, not a measurement)

Each chapter: the duck (a replay.py replay in the "as trained" CPU sim, or a gap_trial.py
trial), and beside it the policy, its command, live numbers from that replay and what was
measured. Every number is read from the replay on screen or from data/results.json.

  uv run --no-sync python skills.py [--quick]   -> media/skills.mp4, media/skills.gif
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import theme

import gap_perception as gp
import media
import numpy as np
import pandas as pd
import replay as rp
import results as rs
import story as st
from ducks import microduck as md
from gap_geometry import TOE_X

OUT = st.MEDIA / "skills.mp4"
GIF = st.MEDIA / "skills.gif"
KICK = "MICRODUCK JUMP SKILLS"
SIM_NOTE = f"CPU BAM sim, '{media.FILM_SIM}' setting, +/-1 deg backlash"


def pick_seed(run: dict, it: int, by: str, **where) -> int:
    """The CPU replay seed (FILM_SIM setting) of this checkpoint that ranks first by `by`."""
    if not rs.OUT_EPISODES.exists():
        return 0
    ep = pd.read_parquet(rs.OUT_EPISODES)
    ep = ep[
        (ep.source == "cpu")
        & (ep.run == run["name"])
        & (ep.iter == it)
        & (ep.sim == media.FILM_SIM)
    ]
    for k, v in where.items():
        ep = ep[np.isclose(ep[k], v)] if isinstance(v, float) else ep[ep[k] == v]
    if not len(ep):
        return 0
    return int(ep.sort_values(["survived", by], ascending=False).iloc[0].seed)


def results_line(run: dict, it: int) -> str:
    """results.py's numbers for this checkpoint, in the metric its task is judged on."""
    g = st.row(run, it)
    if run["task"] == "jump_high":
        return (
            f"GPU eval: {round(g['survived'] * g['n'])}/{g['n']} survive, rise above take-off "
            f"{st.fmt(g.get('rise_to_surv_med_cm'), '.2f', 'cm')} (median, 50 Hz)"
        )
    if run["task"] == "gap":
        by = json.loads(g["success_by_width"])
        return "GPU eval success by width: " + "  ".join(
            f"{k} cm {v:.2f}" for k, v in by.items() if float(k) <= 15
        )
    return (
        f"GPU eval: commanded-foot hold {st.fmt(g.get('onefoot_surv_med_s'), '.2f', 's')} "
        f"median, {st.fmt(g.get('onefoot_max_s'), '.2f', 's')} max"
    )


def contact_times(out: dict, foot: float = 1.0) -> dict:
    """From the replay's contact log: the commanded foot alone (upright), its longest run after
    the flight, and when both feet are down again after it (s after the trigger)."""
    s, n0, dt = out["steps"], out["n_pre"], out["dt"]
    feet = np.asarray(s["feet"], bool)[n0:]
    sup, lift = (0, 1) if foot > 0 else (1, 0)
    alone = feet[:, sup] & ~feet[:, lift] & (np.asarray(s["tilt"])[n0:] < rp.UPRIGHT_TILT)
    to = out["summary"].get("takeoff_s", math.nan)
    a0 = int(round((to if np.isfinite(to) else 0.0) / dt)) + int(
        round(out["summary"]["flight_ms"] / 1000 / dt)
    )
    n, start = rp.longest_run(alone[a0:])
    start += a0
    both = np.flatnonzero(feet[start + n :].all(1)) if n else np.array([], int)
    return dict(
        hold_s=n * dt,
        hold_from=start * dt,
        both_at=(start + n + both[0]) * dt if both.size else math.nan,
    )


def live_replay(out: dict) -> callable:
    s = out["steps"]
    n0 = out["n_pre"]

    def live(ctx: st.Ctx) -> list[tuple[str, str]]:
        k = min(ctx.k, len(s["t"]) - 1)
        feet = s["feet"][k]
        pol = "jump skill" if s["policy"][k] == rp.SKILL else "VelStand (gait)"
        return [
            ("t after trigger", f"{(k - n0) * out['dt']:+5.2f} s"),
            ("running", pol),
            ("trunk height", f"{100 * s['trunk_z'][k]:5.1f} cm"),
            ("tilt", f"{s['tilt'][k]:5.1f} deg"),
            ("feet down", f"L {'●' if feet[0] else '○'}   R {'●' if feet[1] else '○'}"),
        ]

    return live


def live_trial(arr: dict) -> callable:
    tilt = st.tilt_deg(arr["quat"])

    def live(ctx: st.Ctx) -> list[tuple[str, str]]:
        k = min(ctx.k, len(arr["state"]) - 1)
        wh = arr["w_hat"][k]
        return [
            ("planner", str(arr["state"][k])),
            ("d_hat / true d", f"{100 * arr['d_hat'][k]:5.1f} / {100 * arr['d_true'][k]:5.1f} cm"),
            ("w_hat", "  ?" if not np.isfinite(wh) else f"{100 * wh:5.1f} cm"),
            ("trunk height", f"{100 * arr['base'][k][2]:5.1f} cm"),
            ("tilt", f"{tilt[k]:5.1f} deg"),
        ]

    return live


def body(
    policy: list[str],
    live: callable,
    measured: list[str],
    verdict: str = "",
    verdict_color: str = theme.ACCENT,
    what: str = "this replay",
) -> callable:
    def draw(ax, ctx: st.Ctx):
        y = ctx.data["top"]
        for ln in policy:
            st.txt(ax, 24, y, ln, 10.5, theme.ACCENT_2, mono=True)
            y += 22
        y += 10
        st.txt(ax, 24, y, "LIVE", 11, theme.MUTED, mono=True)
        y += 26
        for name, v in live(ctx):
            st.txt(ax, 24, y, name, 12, theme.MUTED)
            st.txt(ax, 200, y, v, 13, theme.FG, mono=True)
            y += 26
        ml = [w for ln in measured for w in textwrap.wrap(ln, 74)]
        vl = textwrap.wrap(verdict, 70) if verdict else []
        hb = 30 + 19 * len(ml) + 21 * len(vl) + 10
        yb = st.PH - 64 - hb
        st.box(ax, 16, yb, st.PW - 32, hb)
        st.txt(ax, 28, yb + 16, f"MEASURED · {what}", 10, theme.MUTED, mono=True)
        for j, ln in enumerate(ml):
            st.txt(ax, 28, yb + 38 + 19 * j, ln, 10, theme.FG)
        for j, ln in enumerate(vl):
            st.txt(
                ax, 28, yb + 42 + 19 * len(ml) + 21 * j, ln, 11, verdict_color, weight="semibold"
            )

    return draw


def jump_chapter(task: str, amps: float, quick: bool) -> st.Chapter:
    run = st.slot(task, amps)
    it = run["best_iter"]
    by = "com_rise_to_cm" if task == "jump_high" else "onefoot_s"
    seed = pick_seed(run, it, by)
    film, out = st.replay(run, it, seed=seed)
    s = out["summary"]
    tt, ep = out["t_trigger"], rp.EPISODE_S[task]
    to = s["takeoff_s"] if np.isfinite(s.get("takeoff_s", math.nan)) else 0.3
    cam = media.JUMP_CAM if task == "jump_high" else dict(media.JUMP_CAM, azimuth=150.0)
    real_end = tt + (1.5 if quick else ep + 0.3)

    def clip():
        parts = [st.film_clip(film, tt - 0.3, real_end, cam)]
        if task == "jump_high":
            parts.append(st.film_clip(film, tt + to - 0.3, tt + to + 0.8, cam, speed=0.25))
        elif task == "onefoot":
            parts.append(st.film_clip(film, tt + to - 0.1, tt + to + 1.4, cam, speed=0.4))
        return st.chain(*parts)

    onnx = st.rel(media.onnx(run, it))
    cmd = (
        "command zeros(13)"
        if task == "jump_high"
        else "command: twist vy = +1 (stand on the left foot)"
    )
    pol = [onnx, f"{rs.TITLES[task]}, {amps:.2f} A, iteration {it}", cmd]
    if task == "jump_high":
        title = f"High jump · {amps:.2f} A"
        why = (
            "The real robot's servos run at this current limit."
            if amps == 1.0
            else "mjlab's default current limit for the Microduck."
        )
        text = (
            f"One constant command, one {ep:.0f} s episode, triggered from standing like a "
            f"Roulade key press. {why}"
        )
        meas = [
            media.fmt_jump(s) + " (200 Hz)",
            f"peak servo current {s['current_peak_A']:.2f} A",
            results_line(run, it),
        ]
        verdict = "jumps and lands" if s["survived"] else "falls"
    elif task == "onefoot_stand":
        title = f"Stand on one foot · {amps:.2f} A"
        text = (
            "Stage A: no jump. The command picks a foot; the policy shifts its weight and "
            "lifts the other one for the rest of the episode."
        )
        meas = [
            f"commanded foot alone, upright: {s['onefoot_s']:.2f} s of the {ep:.0f} s episode",
            f"{'no fall' if s['survived'] else 'fell'} · end tilt {s['end_tilt_deg']:.0f} deg",
            results_line(run, it),
        ]
        verdict = f"holds the commanded foot {s['onefoot_s']:.1f} s"
    else:
        ct = contact_times(out)
        title = f"Jump onto one foot · {amps:.2f} A"
        both = (
            ""
            if not np.isfinite(ct["both_at"])
            else f", both feet down again {ct['both_at']:.2f} s after the trigger"
        )
        text = (
            "Stage B: jump, land on the commanded foot and hold it. It lands, holds the "
            "foot briefly, then puts the other foot down."
        )
        meas = [
            media.fmt_jump(s) + " (200 Hz)",
            f"commanded foot alone after the jump {ct['hold_s']:.2f} s{both}",
            results_line(run, it),
        ]
        confirm = st.const(st.HERE / "rfs_duck_tasks/tasks/onefoot_env_cfg.py", "CONFIRM_S")
        verdict = (
            f"not a one-foot landing: the task confirms one at {confirm:.0f} s; "
            "no GPU episode got there"
        )
    return st.Chapter(
        title,
        text,
        [st.fn_ref("replay.py", "run"), SIM_NOTE],
        clip,
        body(
            pol, live_replay(out), meas, verdict, theme.ACCENT if task != "onefoot" else theme.BAD
        ),
        kicker=KICK,
    )


def gap_replay_chapter(quick: bool) -> st.Chapter:
    run = st.slot("gap", 1.0)
    it, w = run["best_iter"], 0.05
    seed = pick_seed(run, it, "com_travel_cm", width_cm=100 * w)
    film, out = st.replay(run, it, seed=seed, width=w, d=rs.CPU_GAP_D)
    s, sc = out["summary"], out["scene"]
    tt, ep = out["t_trigger"], rp.EPISODE_S["gap"]
    to = s["takeoff_s"] if np.isfinite(s.get("takeoff_s", math.nan)) else 0.3
    cam = dict(media.GAP_CAM, lookat=(sc["edge_x"] + w / 2, 0.0, 0.0), distance=0.85)

    def clip():
        return st.chain(
            st.film_clip(film, tt - 0.3, tt + (1.5 if quick else ep + 0.3), cam),
            st.film_clip(film, tt + to - 0.3, tt + to + 0.9, cam, speed=0.25),
        )

    cmd = gp.gap_command(w, sc["edge_x"] - TOE_X)
    pol = [
        st.rel(media.onnx(run, it)),
        f"gap jump, 1.00 A, iteration {it} · command [w, d] = [{cmd[3]:.3f}, {cmd[4]:.3f}]",
    ]
    meas = [
        f"outcome: {s['outcome']} (gap {s['width_cm']:.0f} cm, from standing, "
        f"{100 * rs.CPU_GAP_D:.1f} cm toe to edge)",
        f"flight {s['flight_ms']:.0f} ms · COM travel {s['com_travel_cm']:.1f} cm",
        results_line(run, it),
    ]
    return st.Chapter(
        "Gap jump · 5 cm",
        "The gap skill alone, triggered from standing with the true gap in "
        "its command: no perception, no planner. The success test: both soles past the far "
        "edge, standing, for half a second.",
        [st.fn_ref("replay.py", "gap_outcome"), SIM_NOTE],
        clip,
        body(
            pol,
            live_replay(out),
            meas,
            "across" if s["outcome"] == "success" else s["outcome"],
            theme.ACCENT if s["outcome"] == "success" else theme.BAD,
        ),
        kicker=KICK,
    )


def trial_chapter(width: float, forced: bool, quick: bool) -> st.Chapter:
    row, film, arr, scene, spec = st.gap_trial(width, forced=forced)
    t_end = len(film.qpos) * md.SIM_DT
    jj = np.flatnonzero(arr["state"] == "jump")
    t_dec = jj[0] * st.CTRL_DT if jj.size else row["t_decision"]
    ov = media.gap_overlay(arr, scene, None, arr["com"])
    cam = st.gap_cam(scene, distance=0.9)
    pc = gp.PlannerConfig()

    def clip():
        a = st.film_clip(
            film,
            0.0 if not quick else max(t_dec - 2.0, 0),
            max(t_dec - 0.3, 0.1),
            cam,
            speed=2.0,
            overlay=ov,
        )
        b = st.film_clip(
            film, max(t_dec - 0.3, 0.1), t_end, cam, speed=0.5 if forced else 1.0, overlay=ov
        )
        return st.chain(a, b)

    pol = [
        "velstand.onnx (walk) -> "
        + (
            "/".join(st.rel(spec.gap_onnx).split("/")[-2:])
            if row["decision"] == "jump"
            else "no jump"
        ),
        f"table: {st.rel(spec.table)}",
    ]
    meas = [
        f"at the decision: w_hat {100 * row['w_hat']:.1f} cm (true {100 * width:.0f}), "
        f"d_hat {100 * row['d_hat']:.1f} cm",
        ("FAKE table" if forced else "table") + f" rate at w_hat + {100 * pc.margin:.0f} cm: "
        f"{row['rate']:.2f} (bar "
        f"{pc.min_success:.2f}) -> {row['decision']} ({row['reason']})",
        f"outcome: {row['outcome']}",
    ]
    if forced:
        title = f"Planner overridden · {100 * width:.0f} cm"
        text = (
            "FILM ONLY, NOT A MEASUREMENT: the planner reads a fake table that rates every gap "
            "feasible, so it jumps a gap the policy cannot clear."
        )
        verdict, col = "into the pit" if row["outcome"] == "fell" else row["outcome"], theme.BAD
    else:
        title = f"The planner refuses · {100 * width:.0f} cm"
        text = (
            "Walk up, look down with the ToF, stop, scan, estimate the gap, and look its "
            "width up in the table measured on the gap policy. Too wide: it stays put."
        )
        verdict, col = row["outcome"], theme.ACCENT
    return st.Chapter(
        title,
        text,
        [st.fn_ref("gap_trial.py", "run_trial") + " · " + st.fn_ref("gap_perception.py", "decide")],
        clip,
        body(pol, live_trial(arr), meas, verdict, col, "this trial"),
        kicker=KICK,
    )


def chapters(quick: bool = False) -> list[st.Chapter]:
    return [
        jump_chapter("jump_high", 1.0, quick),
        jump_chapter("jump_high", 1.75, quick),
        jump_chapter("onefoot_stand", 1.0, quick),
        jump_chapter("onefoot", 1.0, quick),
        gap_replay_chapter(quick),
        trial_chapter(0.15, False, quick),
        trial_chapter(0.20, True, quick),
    ]


def make(quick: bool = False) -> dict:
    data: dict = {}
    chs = chapters(quick)
    for c in chs:
        c.kicker = KICK
    st.film(
        OUT,
        chs,
        "duck-jump: the skills",
        "Each trick from its best checkpoint, replayed in the CPU BAM sim.",
        data,
    )
    # the GIF: a few seconds of each chapter's action
    wins = [(a + n // 3, min(round(3.0 * st.FPS), n // 2)) for a, n in data["spans"]]
    st.write_gif(GIF, st.mp4_windows(OUT, wins), width=640, gif_fps=10)
    return dict(mp4=OUT, seconds=st.seconds(OUT), gif_mb=GIF.stat().st_size / 1e6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    print(make(ap.parse_args().quick))
