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
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

OUT = st.MEDIA / "how_it_works.mp4"
SEC = 24.0  # seconds per chapter
DATA = st.HERE / "data"


PITCH = 27  # px between key/value rows (the text itself is st.MIN_PT, 1/40 of the frame)


def kv(ax, x, y, rows, kw=230):
    """Name (MUTED) / value (mono FG) rows; returns the y below them."""
    for name, v in rows:
        st.txt(ax, x, y, name, color=theme.MUTED)
        st.txt(ax, x + kw, y, v, color=theme.FG, mono=True)
        y += PITCH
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

    def body(ax, c):
        y = st.header(ax, 24, c.data["top"], st.PW - 48, "best open-loop jump found (cm)")
        st.txt(ax, 24, y, f"{'limit':<16}{'rise':>7}{'upright':>9}{'long':>7}", color=theme.MUTED,
               mono=True)  # fmt: skip
        y += PITCH
        for key, name in (("1.00A", "1.0 A (real)"), ("1.75A", "1.75 A (mjlab)")):
            r, ru = ce.get(f"rise@{key}", {}), ce.get(f"rise_upright@{key}", {})
            d = ce.get(f"distance@{key}", {})
            st.txt(
                ax,
                24,
                y,
                f"{name:<16}{r.get('com_rise_cm', np.nan):>7.1f}"
                f"{ru.get('com_rise_cm', np.nan):>9.1f}{d.get('dist_trunk_cm', np.nan):>7.1f}",
                mono=True,
            )
            y += PITCH
        y = st.lines(
            ax,
            24,
            y + 12,
            "CMA-ES best: COM rise above take-off, the same landing upright, longest jump. "
            "Left: the best rise at 1.0 A, then at 1.75 A.",
            52,
            color=theme.MUTED,
            step=26,
        )
        st.txt(ax, 24, y + 8, "chart: media/ceiling_chart.png", color=theme.MUTED, mono=True)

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
        st.txt(ax, 24, y, "% surviving per checkpoint (GPU eval)", color=theme.MUTED)
        a = c.panel.inset(84, y + 20, st.PW - 160, 96)
        for r, col, lab in ((v1, theme.MUTED, "v1"), (v2, theme.ACCENT, "v2")):
            x, s = tv.series(r, "survived")
            a.plot(x, 100 * s, "-o", color=col, ms=3, lw=2)
            theme.end_label(a, x[-1], 100 * s[-1], lab, col, fontsize=st.MIN_PT)
        y = kv(
            ax,
            24,
            y + 166,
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
                    "above take-off",
                    f"{g200['rise_to_surv_med_cm']:.2f} -> {glast['rise_to_med_cm']:.2f} cm",
                ),
                (f"v2 iteration {v2['iters'][-1]}", f"{surv(v2)} survive"),
            ],
            kw=180,
        )
        st.lines(
            ax,
            24,
            y + 6,
            "GPU eval medians: COM above standing, and above take-off (survivors -> jumpers). "
            f"Left: v1 iteration {last} (real time x0.5), then v2 iteration "
            f"{v2['best_iter']}; CPU sim.",
            52,
            color=theme.MUTED,
            step=26,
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
                ("stage A, stand", f"hold {ga['onefoot_surv_med_s']:.2f} s median (GPU)"),
                (
                    "stage B, jump + land",
                    f"hold {gb['onefoot_surv_med_s']:.2f} s med, {gb['onefoot_max_s']:.2f} s max",
                ),
                ("landing confirmed at", f"{confirm:.0f} s (CONFIRM_S)"),
            ],
            kw=200,
        )
        y = st.header(
            ax, 24, y + 4, st.PW - 48, f"one-legged hop search: {n_cand:,} open-loop hops"
        )
        st.txt(ax, 24, y, f"{'flight >=':<11}{'limit':<7}{'flew':>7}  longest hold",
               color=theme.MUTED, mono=True)  # fmt: skip
        for _, r in best.sort_values(["objective", "limit_key"]).iterrows():
            if r.limit_key == "none":
                continue
            y += 24
            hold = "none flew" if not r.n_ok else f"{r.hold_s:.2f} s"
            st.txt(ax, 24, y, f"{r.objective[5:]:>5s} ms   {r.limit_key:<7}{int(r.n_ok):>7,d}  "
                   f"{hold}", mono=True)  # fmt: skip
        st.lines(
            ax,
            24,
            y + 32,
            "from a one-foot stance (ceiling.py --hop). Left: stage A, then B; best "
            "checkpoints, 1.0 A, CPU sim",
            52,
            color=theme.MUTED,
            step=26,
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
                ("success", f"past the far edge, standing {gg.HOLD_S} s"),
                ("standing", f"trunk > {100 * gg.SUCCESS_MIN_TRUNK_Z:.0f} cm"),
            ],
            kw=150,
        )
        if m:
            st.txt(ax, 24, y + 4, f"curriculum gap level, mean ({run['name']})", color=theme.MUTED)
            a = c.panel.inset(84, y + 24, st.PW - 108, 80)
            a.plot(
                [x["iteration"] for x in m],
                [x["Curriculum/gap_levels/mean"] for x in m],
                color=theme.ACCENT,
                lw=1.5,
            )
            a.set_xlabel("PPO iteration")
            y += 172
        st.lines(
            ax,
            24,
            y + 6,
            f"left: iteration {run['best_iter']} at a 10 cm gap from "
            f"standing, CPU sim: {out['summary']['outcome']}",
            52,
            color=theme.MUTED,
            step=26,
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


# the diag rows shown (the whole table no longer fits at the minimum text size): v1 at three
# checkpoints, before / during / after the collapse, and v2 at its best checkpoint
DIAG_V1_ITERS = (400, 600, 1000)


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

    def charts(ax, c, y):
        st.txt(ax, 24, y, "success over gaps > 0 (GPU eval)", color=theme.MUTED)
        a = c.panel.inset(84, y + 20, st.PW - 160, 90)
        for r, rows, col, lab in (
            (v1a, v1a["rows"], theme.MUTED, "v1"),
            (v2, None, theme.ACCENT, "v2"),
        ):
            x, s = tv.series(r, "success_w_gt0", rows) if rows else tv.series(r, "success_w_gt0")
            a.plot(x, s, "-o", color=col, ms=3, lw=1.5)
            theme.end_label(a, x[-1], s[-1], lab, col, fontsize=st.MIN_PT)
        y += 156
        st.txt(ax, 24, y, "noise std (solid), action_rate weight (dashed)", color=theme.MUTED)
        b = c.panel.inset(84, y + 20, st.PW - 168, 90)
        b2 = b.twinx()
        for mm, col in ((m1, theme.MUTED), (m2, theme.FG)):
            it = [q["iteration"] for q in mm]
            b.plot(it, [q["Policy/mean_std"] for q in mm], color=col)
            b2.plot(it, [q["Curriculum/action_rate_weight"] for q in mm], color=col, ls="--")
        b2.tick_params(labelsize=st.MIN_PT)
        b2.yaxis.set_major_locator(MaxNLocator(3))
        c.panel.insets.append(b2)
        st.txt(ax, 24, y + 152, "grey: v1, white / orange: v2", color=theme.MUTED)

    def table(ax, y):
        y = st.header(ax, 24, y, st.PW - 48, "returns per episode (GPU)")
        st.txt(ax, 24, y, f"{'run':<4}{'iter':>4} {'actions':<8}{'a_rate':>8}{'surv':>8}"
               f"{'ended':>8}", color=theme.MUTED, mono=True)  # fmt: skip
        for tag, t in (("v1", t1), ("v2", t2)):
            for (it, mode), r in t.iterrows():
                if (tag == "v1" and it not in DIAG_V1_ITERS) or (
                    tag == "v2" and it != v2["best_iter"]
                ):
                    continue
                y += 24
                st.txt(ax, 24, y, f"{tag:<4}{it:>4d} {mode:<8}{r.ar:>+8.1f}{r.ret_surv:>+8.1f}"
                       f"{r.ret_end:>+8.1f}", mono=True)  # fmt: skip
        st.lines(
            ax,
            24,
            y + 32,
            "a_rate: action_rate return of the episodes that survive; surv / ended: mean total "
            "return of those that survive / end early (diag_gap_rewards.py)",
            52,
            color=theme.MUTED,
            step=26,
        )

    def body(ax, c):
        if c.u < 0.5:
            charts(ax, c, c.data["top"])
        else:
            table(ax, c.data["top"])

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
        key=lambda c: c.u >= 0.5,
        text_width=56,
    )


def ch_perception() -> st.Chapter:
    row, film, arr, scene, spec = st.gap_trial(0.05)
    ov = media.gap_overlay(arr, scene, None, arr["com"])
    cam = st.gap_cam(scene, distance=0.95)
    gt_ = st.res()["gap_trials"]
    t_dec = row["t_decision"]

    def body(ax, c):
        y = st.header(ax, 24, c.data["top"], st.PW - 48, "median |error| at the decision")
        rows = []
        for key in ("gap@1.00A", "gap@1.75A"):
            v = gt_.get(key, {}).get("v1", {})
            if v:
                rows.append(
                    (
                        f"{key[4:]} trials (n {v['n']})",
                        f"w {v['abs_err_w_med_cm']:.2f} cm · d {v['abs_err_d_med_cm']:.2f} cm",
                    )
                )
        y = kv(ax, 24, y, rows, kw=180)
        y = st.lines(
            ax,
            24,
            y + 6,
            "estimates only (v1), gap_trial.py. Left: the 5 cm trial up to its decision: ToF "
            "rays, true edges (white), estimated edges (orange).",
            52,
            color=theme.MUTED,
            step=26,
        )
        st.txt(ax, 24, y + 8, "map: media/sensor_map.png", color=theme.MUTED, mono=True)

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
        st.txt(ax, 24, y, "feasibility table: success by gap width (cm)", color=theme.MUTED)
        a = c.panel.inset(84, y + 20, st.PW - 168, 76)
        for key, col in (("gap@1.00A", theme.FG), ("gap@1.75A", theme.MUTED)):
            t = res["gap_tables"][key]
            w = 100 * np.array(t["widths_m"])
            a.plot(w, t["success_rate"], "-o", color=col, ms=3)
            # both end at 0: nudge the labels apart
            dy = 0.18 if key == "gap@1.00A" else -0.12
            theme.end_label(a, w[-1], t["success_rate"][-1] + dy, key[4:], col, fontsize=st.MIN_PT)
        a.axhline(pc.min_success, color=theme.MUTED, ls="--")
        y = st.lines(
            ax,
            24,
            y + 150,
            f"jump if table(w_hat + {100 * pc.margin:.0f} cm) >= "
            f"{pc.min_success:.2f}, width confidence >= {pc.min_conf_w}, d in D_RANGE",
            52,
            step=26,
        )
        y += 6
        for key in ("gap@1.00A", "gap@1.75A"):
            for mode, name in (("v0", "true w, d"), ("v1", "estimated")):
                v = res["gap_trials"].get(key, {}).get(mode)
                if not v:
                    continue
                oc = ", ".join(f"{k} {n}" for k, n in v["outcomes"].items())
                head = f"{key[4:]} {name:9s} jumped {v['jumped']}/{v['n']}"
                if len(head) + len(oc) + 2 <= 46:
                    st.txt(ax, 24, y, f"{head}: {oc}", mono=True)
                else:
                    st.txt(ax, 24, y, f"{head}:", mono=True)
                    y += 24
                    st.txt(ax, 24, y, f"  {oc}", mono=True)
                y += 24
        st.txt(
            ax,
            24,
            y + 6,
            f"left: 15 cm, rate {row['rate']:.2f} -> {row['decision']}",
            color=theme.MUTED,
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
        text_width=56,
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
        page1 = [
            (
                "High jump, 1.0 A",
                f"{g1['rise_to_surv_med_cm']:.2f} cm GPU (50 Hz), "
                f"{c1['rise200_surv_med_cm']:.2f} cm CPU ref (200 Hz)",
                True,
            ),
            (
                "High jump, 1.75 A",
                f"{g7['rise_to_surv_med_cm']:.2f} cm GPU, "
                f"{c7['rise200_surv_med_cm']:.2f} cm CPU ref: height transfers less than survival",
                False,
            ),
            (
                "Gap loop, 1.0 A",
                f"jumped {tr1['jumped']} of {tr1['n']}: "
                f"{', '.join(f'{k} {n}' for k, n in tr1['outcomes'].items())}",
                False,
            ),
            ("Gap loop, 1.75 A", f"refused {tr7['refused']} of {tr7['n']}", False),
        ]
        page2 = [
            (
                "This landing",
                f"{row['outcome']}: " + st.landing_text(st.landing_stats(arr, scene)),
                False,
            )
        ]
        for name, v, lit in page1 if c.u < 0.5 else page2:
            y0 = y - 16
            st.box(ax, 24, y0, st.PW - 48, 0)
            st.txt(ax, 24, y, name, 14, theme.FG, weight="semibold")
            y = st.lines(ax, 24, y + 26, v, 52, step=24) + 18
            if lit:  # the headline result: the left accent bar, the text stays FG
                ax.add_patch(Rectangle((12, y0), 4, y - 22 - y0, color=theme.ACCENT, lw=0))
        if c.u >= 0.5:
            st.lines(
                ax,
                24,
                y,
                "'across_unconfirmed': on the landing side at the end, but the half-second "
                "standing hold of the success test was not met.",
                52,
                color=theme.MUTED,
                step=26,
            )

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
        key=lambda c: c.u >= 0.5,
    )


def ch_recap() -> st.Chapter:
    charts = [st.load_png(st.MEDIA / "charts" / f"chart_{k}.png") for k in ("rise", "gap")]
    best = st.res()["best"]

    def body(ax, c):
        y = st.header(ax, 24, c.data["top"], st.PW - 48, "best checkpoints")
        for key, b in best.items():
            st.txt(ax, 24, y, f"{key:<20s}{b['run']} it {b['iter']}", mono=True)
            y += 24
        st.txt(
            ax, 24, y + 12, "left: media/charts/chart_rise.png, chart_gap.png", color=theme.MUTED
        )
        st.txt(ax, 24, y + 44, "every number:", color=theme.MUTED)
        st.txt(ax, 24, y + 70, "uv run --no-sync python report.py --rl", color=theme.MUTED,
               mono=True)  # fmt: skip

    return st.Chapter(
        "Recap",
        "Measure the ceiling first. Pay for what a fall cannot keep. Check the reward under the "
        "policy's own noise. Let a measured table, not the policy, decide what to attempt. "
        "Best checkpoints by results.py's rule per task:",
        [st.fn_ref("media.py", "chart")],
        lambda: st.chain(*(st.still_clip(img, SEC / 2) for img in charts)),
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
