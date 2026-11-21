"""how_it_works.mp4: the deeper walkthrough of 02, in nine chapters.

  1 step 0: the open-loop ceiling      4 the gap task                7 planner + table
  2 the high-jump reward               5 gap v1's collapse, the fix  8 results and caveats
  3 one foot                           6 perception                  9 recap

Same layout as explainer.mp4 (the duck or an existing film on the left, the chapter on the
right). Every number is read at render time from data/results.json, data/ceiling_hop.parquet,
data/diag/*/rows.jsonl, data/training/*/metrics.jsonl or a replay/trial rendered here; films
reused from ceiling.py and charts from media.py / training_video.py are named on screen.

  uv run --no-sync python how_it_works.py   -> media/how_it_works.mp4
"""

from __future__ import annotations

import json

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import theme

import gap_geometry as gg
import gap_perception as gp
import media
import numpy as np
import pandas as pd
import results as rs
import story as st
import training_video as tv
from ducks import microduck as md

OUT = st.MEDIA / "how_it_works.mp4"
SEC = 24.0  # seconds per chapter
DATA = st.HERE / "data"


def kv(ax, x, y, rows, kw=230, size=12):
    for name, v in rows:
        st.txt(ax, x, y, name, 11, theme.MUTED)
        st.txt(ax, x + kw, y, v, size, theme.FG, mono=True)
        y += 24
    return y


def repeat(make, seconds):
    """A clip factory repeated until it fills `seconds`."""
    first = make()
    clips, n = [first], first.n
    while n < seconds * st.FPS:
        c = make()
        clips.append(c)
        n += c.n
    return st.chain(*clips)


def metrics(name: str) -> list[dict]:
    p = DATA / "training" / name / "metrics.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def diag_table(name: str) -> pd.DataFrame:
    """Per checkpoint x action mode: mean action_rate_l2 return and mean total return of the
    episodes that survive to the timeout, mean total of those that end early (diag_gap_rewards)."""
    d = pd.DataFrame(
        [
            json.loads(x)
            for x in (DATA / "diag" / name / "rows.jsonl").read_text().splitlines()
            if x.strip()
        ]
    )
    d["ar"] = d.terms.map(lambda t: t["action_rate_l2"])
    d["fall"] = d.terms.map(lambda t: t["fall"])
    d["surv"] = d.ended == "time_out"
    return d.groupby(["iter", "mode"]).apply(
        lambda g: pd.Series(
            dict(
                ar=g[g.surv].ar.mean(),
                ret_surv=g[g.surv].total.mean(),
                ret_end=g[~g.surv].total.mean(),
                fall=g[~g.surv].fall.mean(),
                n_surv=int(g.surv.sum()),
                n=len(g),
            )
        ),
        include_groups=False,
    )


# --- chapters -----------------------------------------------------------------------------------
def ch_ceiling() -> st.Chapter:
    ce = st.res()["ceiling"]
    img = st.load_png(st.MEDIA / "ceiling_chart.png")

    def body(ax, c):
        y = c.data["top"]
        rows = []
        for key, name in (("1.00A", "1.0 A (real robot)"), ("1.75A", "1.75 A (mjlab)")):
            r, ru = ce.get(f"rise@{key}", {}), ce.get(f"rise_upright@{key}", {})
            d = ce.get(f"distance@{key}", {})
            rows.append(
                (
                    name,
                    f"rise {r.get('com_rise_cm', np.nan):.1f} cm · upright "
                    f"{ru.get('com_rise_cm', np.nan):.1f} cm · long "
                    f"{d.get('dist_trunk_cm', np.nan):.1f} cm",
                )
            )
        y = kv(ax, 24, y, rows, kw=150, size=11)
        st.txt(
            ax,
            24,
            y + 4,
            "best open-loop jumps found (CMA-ES): COM rise above take-off, "
            "the same landing upright, longest jump",
            9.5,
            theme.MUTED,
        )
        st.image(ax, img, 24, y + 22, st.PW - 48)

    return st.Chapter(
        "Step 0: what the servos allow",
        "Before any learning: a 14-number scripted jump (crouch, push, land), searched with "
        "CMA-ES in 01's CPU sim with BAM XL330 servos, at the real robot's current limit and "
        "at mjlab's. These are lower bounds on the hardware, not its maximum.",
        [st.fn_ref("ceiling.py", "cma_run"), st.fn_ref("ceiling.py", "Jump")],
        lambda: st.chain(
            st.mp4_clip(st.MEDIA / "ceiling_rise_1.00A.mp4", SEC / 2),
            st.mp4_clip(st.MEDIA / "ceiling_rise_1.75A.mp4", SEC / 2),
        ),
        body,
        seconds=SEC,
        key=lambda c: 0,
    )


def ch_reward() -> st.Chapter:
    v2, v1 = st.slot("jump_high", 1.0), st.history("jump_high")
    last = v1["iters"][-1]
    g200, glast = st.row(v1, v1["best_iter"]), st.row(v1, last)
    fd, od = st.replay(v1, last, seed=0)
    fb, ob = st.replay(v2, v2["best_iter"], seed=media.pick_seed(st.res(), v2, v2["best_iter"]))

    def clip():
        tt = od["t_trigger"]
        return st.chain(
            st.film_clip(fd, tt - 0.2, tt + 2.0, media.JUMP_CAM, speed=0.5),
            st.film_clip(
                fb, ob["t_trigger"] - 0.2, ob["t_trigger"] + 2.0, media.JUMP_CAM, speed=0.5
            ),
        )

    def surv(r):
        g = st.row(r, r["iters"][-1])
        return f"{round(g['survived'] * g['n'])}/{g['n']}"

    def body(ax, c):
        y = c.data["top"]
        a = c.panel.inset(60, y, st.PW - 84, 150)
        for r, col, lab in (
            (v1, theme.BAD, "v1: height frontier"),
            (v2, theme.ACCENT, "v2: + clawback on a fall"),
        ):
            x, s = tv.series(r, "survived")
            a.plot(x, 100 * s, "-o", color=col, ms=3, lw=2, label=lab)
        a.set_ylabel("% survive (GPU)", fontsize=8, color=theme.MUTED)
        a.legend(fontsize=8, frameon=False)
        y += 182
        y = kv(
            ax,
            24,
            y,
            [
                (
                    f"v1 iteration {v1['best_iter']}",
                    f"{round(g200['survived'] * g200['n'])}/"
                    f"{g200['n']} survive, COM {g200['com_rise_med_cm']:+.2f} cm",
                ),
                (
                    f"v1 iteration {last}",
                    f"{round(glast['survived'] * glast['n'])}/{glast['n']} "
                    f"survive, COM {glast['com_rise_med_cm']:+.2f} cm",
                ),
                (
                    "above take-off instead",
                    f"{g200['rise_to_surv_med_cm']:.2f} -> "
                    f"{glast['rise_to_med_cm']:.2f} cm (survivors -> jumpers)",
                ),
                (f"v2 iteration {v2['iters'][-1]}", f"{surv(v2)} survive"),
            ],
            kw=190,
            size=11,
        )
        st.txt(
            ax,
            24,
            y + 4,
            "COM above standing (eval) vs above take-off: GPU eval medians.",
            9.5,
            theme.MUTED,
        )
        st.txt(
            ax,
            24,
            y + 26,
            f"left: v1 iteration {last} (real time x0.5), then v2 iteration "
            f"{v2['best_iter']}; CPU sim",
            9.5,
            theme.MUTED,
        )

    return st.Chapter(
        "The high-jump reward",
        "v1 paid for the highest trunk the episode reached. A dive reaches it too: the duck "
        "learned to throw itself forward, and 'COM above standing' rewarded leg extension. v2 "
        "pays only for COM height a fall cannot keep: a fall claws the frontier back.",
        [
            st.ref(st.HERE / "rfs_duck_tasks/tasks/mdp.py", r"def .*clawback", "clawback"),
            st.fn_ref(
                st.HERE / "rfs_duck_tasks/tasks/jump_high_env_cfg.py", "make_jump_high_env_cfg"
            ),
        ],
        lambda: repeat(clip, SEC),
        body,
        seconds=SEC,
        key=lambda c: 0,
    )


def ch_onefoot() -> st.Chapter:
    sa, sb = st.slot("onefoot_stand", 1.0), st.slot("onefoot", 1.0)
    fa, oa = st.replay(sa, sa["best_iter"])
    fb, ob = st.replay(sb, sb["best_iter"])
    hop = pd.read_parquet(DATA / "ceiling_hop.parquet")
    n_cand = int((hop.kind == "candidate").sum())
    best = hop[hop.kind == "hop_best"]
    confirm = st.const(st.HERE / "rfs_duck_tasks/tasks/onefoot_env_cfg.py", "CONFIRM_S")
    cam = dict(media.JUMP_CAM, azimuth=150.0)

    def clip():
        return st.chain(
            st.film_clip(fa, oa["t_trigger"], oa["t_trigger"] + 4.0, cam),
            st.film_clip(fb, ob["t_trigger"], ob["t_trigger"] + 4.0, cam),
        )

    def body(ax, c):
        y = c.data["top"]
        ga, gb = st.row(sa, sa["best_iter"]), st.row(sb, sb["best_iter"])
        y = kv(
            ax,
            24,
            y,
            [
                ("stage A (stand)", f"hold {ga['onefoot_surv_med_s']:.2f} s median (GPU)"),
                (
                    "stage B (jump + land)",
                    f"hold {gb['onefoot_surv_med_s']:.2f} s median, "
                    f"{gb['onefoot_max_s']:.2f} s max",
                ),
                ("a landing is confirmed at", f"{confirm:.0f} s (CONFIRM_S)"),
            ],
            kw=200,
            size=11,
        )
        st.txt(
            ax,
            24,
            y + 6,
            f"one-legged hop search (ceiling.py --hop): {n_cand:,} open-loop "
            "hops from a one-foot stance",
            10,
            theme.MUTED,
        )
        y += 30
        st.txt(
            ax,
            24,
            y,
            "flight >=   limit    candidates   longest hold after",
            10,
            theme.MUTED,
            mono=True,
        )
        for _, r in best.sort_values(["objective", "limit_key"]).iterrows():
            if r.limit_key == "none":
                continue
            y += 21
            hold = "none flew" if not r.n_ok else f"{r.hold_s:.2f} s"
            st.txt(
                ax,
                24,
                y,
                f"{r.objective[5:]:>5s} ms   {r.limit_key:6s} {int(r.n_ok):>10,d}   {hold}",
                10.5,
                theme.ACCENT if r.limit_key == "1.00A" else theme.FG,
                mono=True,
            )
        st.txt(
            ax,
            24,
            y + 28,
            "left: stage A, then stage B (best checkpoints, 1.0 A, CPU sim)",
            9.5,
            theme.MUTED,
        )

    return st.Chapter(
        "One foot",
        "Stage A, standing on the commanded foot, works. Stage B, jump and land on it, never "
        "earned its landing bonus: it lands, holds the foot briefly, puts the other one down. "
        "An open-loop hop search asks whether the trick exists at all at these currents.",
        [
            st.fn_ref(st.HERE / "rfs_duck_tasks/tasks/mdp_onefoot.py", "onefoot_landing_bonus"),
            st.fn_ref("ceiling.py", "hop_report"),
        ],
        lambda: repeat(clip, SEC),
        body,
        seconds=SEC,
        key=lambda c: 0,
    )


def ch_gap_task() -> st.Chapter:
    run = st.slot("gap", 1.0)
    film, out = st.replay(run, run["best_iter"], width=0.10, d=rs.CPU_GAP_D)
    sc = out["scene"]
    cam = dict(media.GAP_CAM, lookat=(sc["edge_x"] + 0.05, 0.0, 0.0), distance=0.85)
    m = metrics(run["name"])

    def body(ax, c):
        y = c.data["top"]
        y = kv(
            ax,
            24,
            y,
            [
                ("gap width w", f"{100 * gg.W_MIN:.0f}-{100 * gg.W_MAX:.0f} cm (curriculum)"),
                ("toe -> edge d", f"{100 * gg.D_RANGE[0]:.1f}-{100 * gg.D_RANGE[1]:.1f} cm"),
                ("pit depth", f"{100 * gg.GAP_DEPTH:.0f} cm"),
                ("command", f"[w, d] in actor obs {gg.CMD_WIDTH_SLOT}, {gg.CMD_DIST_SLOT}"),
                (
                    "success",
                    f"past the far edge, standing (trunk > {100 * gg.SUCCESS_MIN_TRUNK_Z:.0f}"
                    f" cm), {gg.HOLD_S} s",
                ),
            ],
            kw=150,
            size=11,
        )
        if m:
            a = c.panel.inset(64, y + 10, st.PW - 90, 150)
            a.plot(
                [x["iteration"] for x in m],
                [x["Curriculum/gap_levels/mean"] for x in m],
                color=theme.ACCENT,
                lw=1.5,
            )
            a.set_xlabel("PPO iteration", fontsize=8, color=theme.MUTED)
            a.set_ylabel("gap level, mean", fontsize=8, color=theme.MUTED)
            st.txt(
                ax,
                24,
                y + 186,
                f"curriculum level over training ({run['name']}, metrics.jsonl)",
                9.5,
                theme.MUTED,
            )
        st.txt(
            ax,
            24,
            y + 208,
            f"left: iteration {run['best_iter']} at a 10 cm gap from "
            f"standing, CPU sim: {out['summary']['outcome']}",
            9.5,
            theme.MUTED,
        )

    tt = out["t_trigger"]
    return st.Chapter(
        "The gap task",
        "Rfs-JumpGap: two platforms and a pit, spawned a short distance from the edge. The gap "
        "width and distance are in the command; refusing is allowed. Wider gaps come in as the "
        "policy succeeds.",
        [
            st.ref(st.HERE / "rfs_duck_tasks/tasks/jump_gap_env_cfg.py", r"TASK_ID", "TASK_ID"),
            st.fn_ref("gap_geometry.py", "gap_width"),
        ],
        lambda: repeat(lambda: st.film_clip(film, tt - 0.2, tt + 3.2, cam, speed=0.5), SEC),
        body,
        seconds=SEC,
        key=lambda c: 0,
    )


def ch_collapse() -> st.Chapter:
    v1 = tv.gap_v1_runs()
    v1a = next(r for r in v1 if r["amps"] == 1.0)
    v2 = st.slot("gap", 1.0)
    t1, t2 = diag_table("jump_gap_1a0"), diag_table("jump_gap_v2_1a0")
    m1, m2 = metrics(v1a["name"]), metrics(v2["name"])
    last = v1a["iters"][-1]
    film, out = st.replay(v1a, last, width=0.05, d=rs.CPU_GAP_D)
    sc = out["scene"]
    cam = dict(media.GAP_CAM, lookat=(sc["edge_x"] + 0.03, 0.0, 0.0), distance=0.8)

    def body(ax, c):
        y = c.data["top"]
        a = c.panel.inset(60, y, 220, 120)
        x, s = tv.series(v1a, "success_w_gt0", v1a["rows"])
        a.plot(x, s, "-o", color=theme.BAD, ms=3, lw=1.5, label="v1")
        x, s = tv.series(v2, "success_w_gt0")
        a.plot(x, s, "-o", color=theme.ACCENT, ms=3, lw=1.5, label="v2")
        a.set_title("success, gaps > 0 (GPU)", fontsize=8, color=theme.MUTED, loc="left")
        a.legend(fontsize=7, frameon=False)
        b = c.panel.inset(330, y, 176, 120)
        for mm, col in ((m1, theme.BAD), (m2, theme.ACCENT)):
            b.plot([q["iteration"] for q in mm], [q["Policy/mean_std"] for q in mm], color=col)
        b2 = b.twinx()
        for mm, col in ((m1, theme.BAD), (m2, theme.ACCENT)):
            b2.plot(
                [q["iteration"] for q in mm],
                [q["Curriculum/action_rate_weight"] for q in mm],
                color=col,
                ls="--",
            )
        b2.tick_params(colors=theme.MUTED, labelsize=7)
        b.set_title(
            "noise std (solid), action_rate weight (dashed)",
            fontsize=7,
            color=theme.MUTED,
            loc="left",
        )
        c.panel.insets.append(b2)
        y += 150
        st.txt(
            ax,
            24,
            y,
            "per episode, surviving / ending early (diag_gap_rewards.py, GPU):",
            10,
            theme.MUTED,
        )
        y += 22
        st.txt(
            ax,
            24,
            y,
            "run  iter  actions    action_rate  return    return",
            9.5,
            theme.MUTED,
            mono=True,
        )
        st.txt(
            ax,
            24,
            y + 15,
            "                     (survivors)  surv.     ended",
            9.5,
            theme.MUTED,
            mono=True,
        )
        y += 34
        for tag, t, col in (("v1", t1, theme.BAD), ("v2", t2, theme.ACCENT)):
            for (it, mode), r in t.iterrows():
                if tag == "v1" and it not in (400, 600, 1000):
                    continue
                st.txt(
                    ax,
                    24,
                    y,
                    f"{tag}  {it:5d}  {mode:9s} {r.ar:+8.1f}   {r.ret_surv:+7.1f}"
                    f"  {r.ret_end:+7.1f}",
                    9.5,
                    col if mode == "sampled" else theme.FG,
                    mono=True,
                )
                y += 17

    tt = out["t_trigger"]
    return st.Chapter(
        "Gap v1: learned, collapsed",
        "v1 learned to cross, then dropped its trunk at once on any real gap. Noise-free, "
        "crossing pays far more than falling. Under its own exploration noise, the action-rate "
        "penalty of a surviving episode costs more than the fall: ending early wins. v2 keeps "
        "that weight constant and lowers PPO's entropy bonus, so the noise shrinks.",
        [
            st.fn_ref("diag_gap_rewards.py", "main"),
            st.ref(
                st.HERE / "rfs_duck_tasks/tasks/jump_gap_env_cfg.py",
                r'rewards\["action_rate_l2"\]\.weight',
                "ACTION_RATE_W",
            ),
        ],
        lambda: repeat(lambda: st.film_clip(film, tt - 0.2, tt + 3.2, cam, speed=0.5), SEC),
        body,
        seconds=SEC + 4,
        key=lambda c: 0,
        text_width=56,
    )


def ch_perception() -> st.Chapter:
    row, film, arr, scene, spec = st.gap_trial(0.05)
    ov = media.gap_overlay(arr, scene, None, arr["com"])
    cam = st.gap_cam(scene, distance=0.95)
    gt_ = st.res()["gap_trials"]
    img = st.load_png(st.MEDIA / "sensor_map.png")
    t_dec = row["t_decision"]

    def body(ax, c):
        y = c.data["top"]
        rows = []
        for key in ("gap@1.00A", "gap@1.75A"):
            v = gt_.get(key, {}).get("v1", {})
            if v:
                rows.append(
                    (
                        f"{key[4:]} trials (n {v['n']})",
                        f"|w err| {v['abs_err_w_med_cm']:.2f}"
                        f" cm · |d err| {v['abs_err_d_med_cm']:.2f} cm",
                    )
                )
        y = kv(ax, 24, y, rows, kw=170, size=11)
        st.txt(
            ax,
            24,
            y,
            "median errors at the decision, estimates only (v1), gap_trial.py",
            9.5,
            theme.MUTED,
        )
        st.image(ax, img[:600], 24, y + 18, st.PW - 48)
        st.txt(
            ax,
            24,
            y + 18 + (st.PW - 48) * 600 / img.shape[1] + 14,
            "media/sensor_map.png",
            9.5,
            theme.MUTED,
            mono=True,
        )

    return st.Chapter(
        "Perception",
        "The 8x8 ToF returns go into an edge map in the odometry frame. The width comes from "
        "frames that see both edges, so odometry drift cannot stretch it; the distance to the "
        "edge rides on leg odometry once the edge leaves the view.",
        [
            st.fn_ref("gap_perception.py", "EdgeMap"),
            st.fn_ref("gap_perception.py", "StateEstimator"),
        ],
        lambda: repeat(lambda: st.film_clip(film, 0.0, t_dec, cam, speed=1.0, overlay=ov), SEC),
        body,
        seconds=SEC,
        key=lambda c: 0,
    )


def ch_planner() -> st.Chapter:
    row, film, arr, scene, spec = st.gap_trial(0.15)
    ov = media.gap_overlay(arr, scene, None, arr["com"])
    cam = st.gap_cam(scene, distance=0.95)
    res = st.res()
    pc = gp.PlannerConfig()
    t_end = len(film.qpos) * md.SIM_DT

    def body(ax, c):
        y = c.data["top"]
        a = c.panel.inset(64, y, st.PW - 90, 170)
        for key, col in (("gap@1.00A", theme.ACCENT), ("gap@1.75A", theme.FG)):
            t = res["gap_tables"][key]
            a.plot(
                100 * np.array(t["widths_m"]),
                t["success_rate"],
                "-o",
                color=col,
                ms=3,
                label=key[4:],
            )
        a.axhline(pc.min_success, color=theme.MUTED, ls="--")
        a.set_xlabel("gap width (cm)", fontsize=8, color=theme.MUTED)
        a.legend(fontsize=8, frameon=False)
        y += 228
        st.txt(
            ax,
            24,
            y,
            f"jump if table(w_hat + {100 * pc.margin:.0f} cm) >= "
            f"{pc.min_success:.2f}, width confidence >= {pc.min_conf_w}, d in D_RANGE",
            10,
            theme.FG,
        )
        y += 30
        for key in ("gap@1.00A", "gap@1.75A"):
            for mode, name in (("v0", "true w, d"), ("v1", "estimated")):
                v = res["gap_trials"].get(key, {}).get(mode)
                if not v:
                    continue
                oc = ", ".join(f"{k} {n}" for k, n in v["outcomes"].items())
                st.txt(
                    ax,
                    24,
                    y,
                    f"{key[4:]} {name:9s} jumped {v['jumped']}/{v['n']}: {oc}",
                    9.5,
                    theme.FG,
                    mono=True,
                )
                y += 20
        st.txt(
            ax,
            24,
            y + 10,
            f"left: 15 cm, rate {row['rate']:.2f} -> {row['decision']}",
            9.5,
            theme.MUTED,
        )

    return st.Chapter(
        "Planner + feasibility table",
        "The table is the gap policy's measured success by width (GPU eval of its best "
        "checkpoint). The planner adds a margin to the estimated width and jumps only above the "
        "bar. At 1.75 A the policy's 10 cm rate drags 5 cm + margin below it: it refuses all.",
        [st.fn_ref("gap_perception.py", "decide"), st.fn_ref("results.py", "gap_table")],
        lambda: repeat(lambda: st.film_clip(film, 0.0, t_end, cam, speed=1.5, overlay=ov), SEC),
        body,
        seconds=SEC,
        key=lambda c: 0,
    )


def ch_results() -> st.Chapter:
    row, film, arr, scene, spec = st.gap_trial(0.05)
    cam = st.gap_cam(scene, distance=0.7)
    jj = np.flatnonzero(arr["state"] == "jump")
    t0 = jj[0] * st.CTRL_DT
    res = st.res()
    jh, jh75 = st.slot("jump_high", 1.0), st.slot("jump_high", 1.75)

    def body(ax, c):
        y = c.data["top"]
        g1 = st.row(jh, jh["best_iter"])
        c1 = st.row(jh, jh["best_iter"], "cpu", "reference")
        g7 = st.row(jh75, jh75["best_iter"])
        c7 = st.row(jh75, jh75["best_iter"], "cpu", "reference")
        tr1, tr7 = res["gap_trials"]["gap@1.00A"]["v1"], res["gap_trials"]["gap@1.75A"]["v1"]
        lines_ = [
            (
                "High jump, 1.0 A",
                f"{g1['rise_to_surv_med_cm']:.2f} cm GPU (50 Hz), "
                f"{c1['rise200_surv_med_cm']:.2f} cm CPU ref (200 Hz)",
                theme.ACCENT,
            ),
            (
                "High jump, 1.75 A",
                f"{g7['rise_to_surv_med_cm']:.2f} cm GPU, "
                f"{c7['rise200_surv_med_cm']:.2f} cm CPU ref: height transfers less than survival",
                theme.FG,
            ),
            (
                "Gap loop, 1.0 A",
                f"jumped {tr1['jumped']} of {tr1['n']}: "
                f"{', '.join(f'{k} {n}' for k, n in tr1['outcomes'].items())}",
                theme.ACCENT,
            ),
            ("Gap loop, 1.75 A", f"refused {tr7['refused']} of {tr7['n']}", theme.FG),
            (
                "This landing",
                f"{row['outcome']}: " + st.landing_text(st.landing_stats(arr, scene)),
                theme.BAD,
            ),
        ]
        for name, v, col in lines_:
            st.txt(ax, 24, y, name, 12, col, weight="semibold")
            y = st.lines(ax, 24, y + 22, v, 62, 11, theme.FG, step=19) + 10
        st.txt(
            ax,
            24,
            y + 4,
            "'across_unconfirmed': on the landing side at the end, but the half-second",
            9.5,
            theme.MUTED,
        )
        st.txt(ax, 24, y + 22, "standing hold of the success test was not met.", 9.5, theme.MUTED)

    return st.Chapter(
        "Results and caveats",
        "The high jump works and survives the CPU sim; its height depends on the sim setting. "
        "The gap loop jumps 5 cm from the ToF alone, but no landing holds the standing test, and "
        "at 1.75 A the planner refuses every gap.",
        [st.fn_ref("report.py", "main"), st.fn_ref("results.py", "gap_trials")],
        lambda: repeat(
            lambda: st.film_clip(film, t0 - 0.3, len(film.qpos) * md.SIM_DT, cam, speed=0.4), SEC
        ),
        body,
        seconds=SEC,
        key=lambda c: 0,
    )


def ch_recap() -> st.Chapter:
    img = st.load_png(st.MEDIA / "chart.png")
    best = st.res()["best"]

    def body(ax, c):
        y = c.data["top"]
        for key, b in best.items():
            st.txt(ax, 24, y, f"{key:20s} {b['run']} it {b['iter']}", 10, theme.FG, mono=True)
            y += 20
        st.txt(
            ax, 24, y + 12, "left: media/chart.png (RL vs the open-loop limit)", 9.5, theme.MUTED
        )
        st.txt(
            ax,
            24,
            y + 34,
            "every number: uv run --no-sync python report.py --rl",
            10,
            theme.ACCENT_2,
            mono=True,
        )

    return st.Chapter(
        "Recap",
        "Measure the ceiling first. Pay for what a fall cannot keep. Check the reward under the "
        "policy's own noise. Let a measured table, not the policy, decide what to attempt. "
        "Best checkpoints by results.py's rule per task:",
        [st.fn_ref("media.py", "chart")],
        lambda: st.still_clip(img, SEC),
        body,
        seconds=SEC,
        key=lambda c: 0,
    )


def make() -> dict:
    chs = [
        ch_ceiling(),
        ch_reward(),
        ch_onefoot(),
        ch_gap_task(),
        ch_collapse(),
        ch_perception(),
        ch_planner(),
        ch_results(),
        ch_recap(),
    ]
    st.film(
        OUT,
        chs,
        "duck-jump: how it works",
        "The ceiling, three rewards, a collapse, and a planner.",
        {},
    )
    return dict(mp4=str(OUT), seconds=st.seconds(OUT))


if __name__ == "__main__":
    print(st.dump(make()))
