"""explainer.mp4: one gap attempt, stage by stage.

The attempt is media.py's 5 cm perception trial (gap_trial.run_trial: v1 = estimates only, the
measured 1.0 A feasibility table, the gap v2 policy at its best checkpoint, +/-1 deg backlash),
re-run here so every physics step can be rendered. Each chapter: the duck on the left (ToF rays,
true edges in white, estimated edge brackets in orange), and on the right what the stage does,
its live numbers from that trial's log, and where it lives in the code.

  ToF frame -> edge map -> odometry memory -> planner vs the feasibility table -> gap skill ->
  landing

  uv run --no-sync python explainer.py      -> media/explainer.mp4
"""

from __future__ import annotations

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import theme

import gap_perception as gp
import media
import numpy as np
import sensor_map as sm
import story as st
from ducks import microduck as md
from gap_geometry import D_RANGE, SUCCESS_MIN_TRUNK_Z
from matplotlib.patches import Rectangle

OUT = st.MEDIA / "explainer.mp4"
WIDTH = 0.05


def load() -> dict:
    row, film, arr, scene, spec = st.gap_trial(WIDTH)
    states = arr["state"]

    def t_of(state):
        i = np.flatnonzero(states == state)
        return (i[0] * st.CTRL_DT, (i[-1] + 1) * st.CTRL_DT) if i.size else (np.nan, np.nan)

    d = dict(
        row=row,
        film=film,
        arr=arr,
        scene=scene,
        spec=spec,
        ox=float(arr["odom_origin_world"][0]),
        table=gp.FeasibilityTable.load(spec.table),
        pc=gp.PlannerConfig(),
        t={s: t_of(s) for s in ("start", "approach", "settle", "scan", "jump")},
        t_end=len(film.qpos) * md.SIM_DT,
        tilt=st.tilt_deg(arr["quat"]),
    )
    d["k_dec"] = int(round(row["t_decision"] / st.CTRL_DT))
    return d


def frame_at(arr: dict, k: int) -> int:
    return max(int(np.searchsorted(arr["tof_k"], k, side="right")) - 1, 0)


PITCH = 27  # px between key/value rows (the text itself is st.MIN_PT, 1/40 of the frame)


def kv(ax, x, y, rows, kw=170):
    """Name (MUTED) / value (mono FG) rows; returns the y below them."""
    for name, v in rows:
        st.txt(ax, x, y, name, color=theme.MUTED)
        st.txt(ax, x + kw, y, v, color=theme.FG, mono=True)
        y += PITCH
    return y


def cm(v, spec="5.1f"):
    return "  ?" if v is None or not np.isfinite(v) else f"{100 * v:{spec}} cm"


def path_lines(p: str, n: int = 44) -> list[str]:
    """A file path split at '/' into lines of at most ~n characters."""
    out = [""]
    for part in p.split("/"):
        seg = part if not out[-1] else "/" + part
        if out[-1] and len(out[-1]) + len(seg) > n:
            out.append(seg)
        else:
            out[-1] += seg
    return out


# --- chapter bodies -----------------------------------------------------------------------------
STAGES = (
    ("ToF frame", "8x8 depth, 16.7 Hz", ("approach", "settle", "scan")),
    ("Edge map", "odometry-frame evidence grid", ("approach", "settle", "scan")),
    ("Odometry", "IMU + legs: where am I?", ("approach", "settle", "scan")),
    ("Planner", "stop, scan, look up the table", ("settle", "scan")),
    ("Gap skill", "ONNX, command [w, d]", ("jump",)),
    ("Landing", "standing past the far edge?", ("jump",)),
)
ROW = 40  # one stage row in the loop chapter


def body_loop(d):
    arr = d["arr"]

    def draw(ax, c: st.Ctx):
        k = min(c.k, len(arr["state"]) - 1)
        s = arr["state"][k]
        y = c.data["top"]
        for name, desc, on in STAGES:
            st.box(ax, 24, y, st.PW - 48, ROW, lit=s in on)
            st.txt(ax, 24, y + ROW / 2, name, 14, theme.FG, weight="semibold")
            st.txt(ax, 150, y + ROW / 2, desc, color=theme.MUTED)
            y += ROW
        st.box(ax, 24, y, st.PW - 48, 0)
        kv(
            ax,
            24,
            y + 26,
            [
                ("planner state", s),
                ("t", f"{k * st.CTRL_DT:5.2f} s"),
                ("true gap", cm(WIDTH, "4.1f")),
            ],
            kw=160,
        )

    return draw


# the zone classes, short enough for the HUD column (sensor_map.CLASSES order and greys)
TOF_NAMES = ("near platform", "pit", "far platform", "no target", "dropout")


def body_tof(d):
    arr, scene = d["arr"], d["scene"]

    def draw(ax, c: st.Ctx):
        k = min(c.k, len(arr["state"]) - 1)
        j = frame_at(arr, k)
        _, cls = sm.classify(arr, j, scene)
        dist = arr["tof_distance"][j]
        y0, cell = c.data["top"] + 6, 36
        for z in range(64):
            r, q = divmod(z, gp.COLS)
            col = sm.CLASSES[cls[z]][1]
            ax.add_patch(
                Rectangle((24 + q * cell, y0 + r * cell), cell, cell, fc=col, ec=theme.LINE, lw=1)
            )
            v = dist[z]
            if np.isfinite(v):
                st.txt(
                    ax,
                    24 + q * cell + cell / 2,
                    y0 + r * cell + cell / 2,
                    f"{100 * v:.0f}",
                    color=theme.BG if cls[z] in (0, 2) else theme.FG,
                    mono=True,
                    ha="center",
                )
        xl = 24 + 8 * cell + 18
        for i, (name, (_, col)) in enumerate(zip(TOF_NAMES, sm.CLASSES, strict=True)):
            yy = y0 + 9 + i * PITCH
            ax.add_patch(Rectangle((xl, yy - 7), 14, 14, fc=col, ec=theme.LINE, lw=1))
            st.txt(ax, xl + 22, yy, f"{name} {int((cls == i).sum())}")
        kv(
            ax,
            xl,
            y0 + 9 + 5 * PITCH + 18,
            [("frame", f"{j}"), ("head pitch", f"{arr['tof_pitch_est'][k]:5.1f} deg")],
            kw=104,
        )
        st.lines(
            ax,
            24,
            y0 + 8 * cell + 24,
            "zone distance (cm); grey = what the ray hit (true geometry, film only)",
            52,
            color=theme.MUTED,
        )

    return draw


def body_map(d):
    arr, ox, scene = d["arr"], d["ox"], d["scene"]
    pts = arr["tof_points_odom"]

    def draw(ax, c: st.Ctx):
        k = min(c.k, len(arr["state"]) - 1)
        j = frame_at(arr, k)
        top = c.data["top"]
        a = c.panel.inset(124, top + 4, st.PW - 148, 120)
        p = pts[: j + 1].reshape(-1, 3)
        p = p[np.isfinite(p).all(1)]
        hi = np.abs(p[:, 2]) < 0.01
        a.scatter(p[hi, 0], p[hi, 2], s=2, color=theme.FG)
        a.scatter(p[~hi, 0], p[~hi, 2], s=2, color=theme.MUTED)
        for x in (scene.edge_x - ox, scene.far_x - ox):
            a.axvline(x, color=theme.FG, lw=2)
        for key in ("near_lo", "near_hi", "far_lo", "far_hi"):
            v = arr[key][k]
            if np.isfinite(v):
                a.axvline(v, color=theme.ACCENT, lw=1.5, ls="--")
        a.axvline(arr["toe_est"][k], color=theme.FG, lw=1.5, ls=":")
        a.set_xlim(scene.edge_x - ox - 0.25, scene.far_x - ox + 0.12)
        a.set_ylim(-0.12, 0.03)
        a.set_xlabel("odometry x (m)")
        a.set_ylabel("z (m)")
        y = st.lines(
            ax,
            24,
            top + 206,
            "dots: white platform top, grey below it · lines: white true edges, orange "
            "estimated, dotted the toe",
            52,
            color=theme.MUTED,
            step=26,
        )
        kv(
            ax,
            24,
            y + 6,
            [
                ("d_hat (toe -> edge)", f"{cm(arr['d_hat'][k])}   true {cm(arr['d_true'][k])}"),
                ("w_hat", f"{cm(arr['w_hat'][k])}   true {cm(WIDTH)}"),
                ("confidence d / w", f"{arr['conf_d'][k]:.2f} / {arr['conf_w'][k]:.2f}"),
                ("width frames", f"{int(arr['w_frames'][k])}"),
            ],
            kw=190,
        )

    return draw


def body_odom(d):
    arr, ox = d["arr"], d["ox"]
    est = arr["base_est"][:, 0] + ox
    true = arr["base"][:, 0]
    row = d["row"]

    def draw(ax, c: st.Ctx):
        k = min(c.k, len(arr["state"]) - 1)
        top = c.data["top"]
        n = d["k_dec"] + 1
        lo, hi = min(true.min(), est.min()) - 0.01, max(true[:n].max(), est[:n].max()) + 0.01
        st.txt(ax, 24, top, "trunk x: odometry estimate (orange), truth (white)", color=theme.MUTED)
        st.spark(
            ax,
            24,
            top + 18,
            st.PW - 48,
            120,
            [true[: k + 1], est[: k + 1]],
            [theme.FG, theme.ACCENT],
            lo,
            hi,
            n_max=n,
        )
        y = kv(
            ax,
            24,
            top + 164,
            [
                ("odometry error now", f"{100 * (est[k] - true[k]):+5.2f} cm"),
                ("walked (odometry)", f"{100 * (est[k] - est[0]):5.1f} cm"),
                (
                    "toe -> edge, estimated",
                    cm(arr["d_hat"][k]) if arr["seen"][k] else "not seen yet",
                ),
            ],
            kw=230,
        )
        y = st.header(ax, 24, y - 6, st.PW - 48, "at the decision (this trial)")
        kv(
            ax,
            24,
            y,
            [
                ("since the edge was last in view", f"{row['t_since_edge_view']:.2f} s"),
                ("walked since then", cm(row["blind_travel"], ".1f")),
                ("odometry x error", f"{100 * row['odom_err_x']:+.2f} cm"),
            ],
            kw=310,
        )

    return draw


def body_plan(d):
    arr, tab, pc, row = d["arr"], d["table"], d["pc"], d["row"]

    def draw(ax, c: st.Ctx):
        k = min(c.k, len(arr["state"]) - 1)
        top = c.data["top"]
        a = c.panel.inset(100, top + 4, st.PW - 124, 120)
        a.plot(100 * tab.widths, tab.success, "-o", color=theme.FG, lw=2, ms=4)
        a.axhline(pc.min_success, color=theme.MUTED, ls="--", lw=1)
        wh = arr["w_hat"][k]
        if np.isfinite(wh):
            w = wh + pc.margin
            a.axvline(100 * wh, color=theme.FG, lw=1.2, ls=":")
            a.axvline(100 * w, color=theme.ACCENT, lw=1.5)
            a.plot(100 * w, tab.rate(w), "o", color=theme.ACCENT, ms=9)
        a.set_xlabel("gap width (cm)")
        a.set_ylabel("success")
        a.set_ylim(-0.05, 1.08)
        st.txt(
            ax,
            24,
            top + 206,
            "dotted: w_hat · orange: w_hat + margin, looked up",
            color=theme.MUTED,
        )
        rate = tab.rate(wh + pc.margin) if np.isfinite(wh) else np.nan
        y = kv(
            ax,
            24,
            top + 236,
            [
                ("planner state", str(arr["state"][k])),
                ("w_hat + margin", f"{cm(wh)} + {100 * pc.margin:.0f} cm"),
                (
                    "table rate there",
                    "  ?" if not np.isfinite(rate) else f"{rate:.2f}  (bar {pc.min_success:.2f})",
                ),
                ("width confidence", f"{arr['conf_w'][k]:.2f}  (bar {pc.min_conf_w:.2f})"),
                (
                    "d_hat in D_RANGE",
                    f"{cm(arr['d_hat'][k], '.1f')} in "
                    f"[{100 * D_RANGE[0]:.1f}, {100 * D_RANGE[1]:.1f}] cm",
                ),
            ],
            kw=180,
        )
        if k >= d["k_dec"]:
            st.box(ax, 24, y - 4, st.PW - 48, 0)
            st.txt(
                ax,
                24,
                y + 18,
                f"decision: {row['decision']} ({row['reason']})",
                16,
                theme.FG,
                weight="semibold",
            )

    return draw


def body_skill(d):
    arr, row, scene = d["arr"], d["row"], d["scene"]
    run = st.slot("gap", 1.0)
    onnx = path_lines(st.rel(media.onnx(run, run["best_iter"])))

    def draw(ax, c: st.Ctx):
        k = min(c.k, len(arr["state"]) - 1)
        y = c.data["top"]
        for ln in onnx:
            st.txt(ax, 24, y, ln, color=theme.MUTED, mono=True)
            y += 24
        st.txt(
            ax, 24, y + 8, "the 13-D command it sees, held for the whole jump:", color=theme.MUTED
        )
        cmd = gp.gap_command(row["jump_cmd_w"], row["jump_cmd_d"])
        # zeros in narrow cells, the two command slots (w, d) wide enough for their values
        narrow = 26
        wide = (st.PW - 48 - narrow * (len(cmd) - 2)) / 2
        y0, h = y + 30, 40
        x = 24
        for yy in (y0, y0 + h):
            ax.plot([24, st.PW - 24], [yy, yy], color=theme.LINE, lw=1)
        for i, v in enumerate(cmd):
            lit = i in (3, 4)
            cw = wide if lit else narrow
            if i:
                ax.plot([x, x], [y0, y0 + h], color=theme.LINE, lw=1)
            if lit:
                ax.add_patch(Rectangle((x + 1, y0 + 1), 4, h - 2, color=theme.ACCENT, lw=0))
                st.txt(ax, x + cw / 2 + 2, y0 + h / 2, f"{v:.3f}", color=theme.FG, mono=True,
                       ha="center")  # fmt: skip
                st.txt(ax, x + cw / 2 + 2, y0 + h + 20, "wd"[i - 3], color=theme.MUTED,
                       mono=True, ha="center")  # fmt: skip
            else:
                st.txt(ax, x + cw / 2, y0 + h / 2, "0", color=theme.MUTED, mono=True, ha="center")
            x += cw
        kv(
            ax,
            24,
            y0 + h + 56,
            [
                ("w command (w_hat)", cm(row["jump_cmd_w"], ".2f")),
                ("d command", cm(row["jump_cmd_d"], ".2f") + "  (trunk-nominal)"),
                ("trunk height", cm(arr["base"][k][2], ".1f")),
                ("COM past the near edge", cm(arr["com"][k][0] - scene.edge_x, "+.1f")),
                ("tilt", f"{d['tilt'][k]:5.1f} deg"),
            ],
            kw=230,
        )

    return draw


def body_land(d):
    arr, row, scene = d["arr"], d["row"], d["scene"]
    k0 = int(np.flatnonzero(arr["state"] == "jump")[0])
    z = arr["base"][:, 2]

    def draw(ax, c: st.Ctx):
        k = min(c.k, len(arr["state"]) - 1)
        top = c.data["top"]
        y = st.lines(
            ax,
            24,
            top,
            f"trunk height since the trigger (m); dashed: {100 * SUCCESS_MIN_TRUNK_Z:.0f} "
            "cm, the success test's 'standing'",
            52,
            color=theme.MUTED,
            step=26,
        )
        st.spark(
            ax,
            24,
            y - 4,
            st.PW - 48,
            100,
            [z[k0 : k + 1]],
            [theme.FG],
            0.0,
            0.14,
            n_max=len(z) - k0,
            hlines=[(SUCCESS_MIN_TRUNK_Z, theme.MUTED)],
        )
        y = kv(
            ax,
            24,
            y + 124,
            [
                ("trunk height", cm(z[k], ".1f")),
                ("trunk past the far edge", cm(arr["base"][k][0] - scene.far_x, "+.1f")),
                ("tilt", f"{d['tilt'][k]:5.1f} deg"),
            ],
            kw=240,
        )
        if k >= len(arr["state"]) - 2 or c.u > 0.75:
            o = row["outcome"]
            msg = "across, hold not confirmed: " if o == "across_unconfirmed" else ""
            msg += st.landing_text(st.landing_stats(arr, scene))
            col = theme.BAD if o in ("fell", "short", "walked_off") else theme.FG  # BAD: a failure
            st.box(ax, 24, y - 4, st.PW - 48, 0)
            st.txt(ax, 24, y + 18, f"outcome: {o}", 15, col, weight="semibold")
            st.lines(ax, 24, y + 48, msg, 52, step=26)

    return draw


# --- assembly -----------------------------------------------------------------------------------
def chapters(d: dict) -> list[st.Chapter]:
    arr, scene, film = d["arr"], d["scene"], d["film"]
    ov = media.gap_overlay(arr, scene, None, arr["com"])
    side = st.gap_cam(scene, distance=0.95)
    t = d["t"]
    t_jump = t["jump"][0]
    bx = arr["base"][:, 0]

    def near(t0, t1, **kw):
        k0, k1 = int(t0 / st.CTRL_DT), max(int(t1 / st.CTRL_DT), int(t0 / st.CTRL_DT) + 1)
        x = float(np.mean(bx[k0:k1]))
        return dict(
            dict(lookat=(x + 0.12, 0.0, 0.06), distance=0.62, azimuth=128.0, elevation=-22.0), **kw
        )

    gp_ref = "gap_perception.py"

    def clip(t0, t1, speed, cam):
        return lambda: st.film_clip(film, t0, t1, cam, speed=speed, overlay=ov)

    a0 = t["approach"][0]
    return [
        st.Chapter(
            "One attempt",
            "The duck walks up to a 5 cm gap with only its own sensors: a "
            "depth sensor in the head, an IMU, the joint encoders. It stops, looks, "
            "decides, and jumps. Each step of the loop runs every 20 ms on the CPU.",
            [st.fn_ref("gap_trial.py", "run_trial")],
            clip(0.0, d["t_end"], 1.0, side),
            body_loop(d),
        ),
        st.Chapter(
            "ToF frame",
            "The head carries an 8x8 time-of-flight sensor: 64 distances "
            "per frame, 16.7 frames a second, a few zones dropping out. Pitching the head "
            "down spreads the zones over the floor ahead and into the gap.",
            [st.fn_ref(gp_ref, "ToF"), st.fn_ref(gp_ref, "frame")],
            clip(a0 + 1.4, t["settle"][0] + 0.4, 0.33, near(a0 + 1.4, t["settle"][0])),
            body_tof(d),
            key=lambda c: frame_at(arr, c.k),
        ),
        st.Chapter(
            "Edge map",
            "Each return becomes a point in the odometry frame. A 1-D "
            "evidence grid along x keeps platform vs drop; the near edge sits between the "
            "last platform bin and the first drop bin, and frames that see both edges "
            "bracket the width.",
            [st.fn_ref(gp_ref, "EdgeMap"), st.fn_ref(gp_ref, "estimate")],
            clip(a0 + 1.4, t["scan"][1], 0.6, side),
            body_map(d),
            key=lambda c: frame_at(arr, c.k),
        ),
        st.Chapter(
            "Odometry memory",
            "Near the edge the sensor can no longer see the drop "
            "under its feet. The map remembers it, placed by leg odometry: IMU attitude "
            "plus the stance foot's kinematics, no ground-truth pose.",
            [st.fn_ref(gp_ref, "StateEstimator"), st.fn_ref(gp_ref, "LegOdometry")],
            clip(a0, t["settle"][1], 0.6, side),
            body_odom(d),
        ),
        st.Chapter(
            "Planner + table",
            "Stopped, it sweeps the head to see the far platform, "
            "then looks the estimated width up in a table measured on the gap policy "
            "(GPU eval), with a margin. Below the bar, or unsure, it refuses.",
            [st.fn_ref(gp_ref, "decide"), st.fn_ref(gp_ref, "FeasibilityTable")],
            clip(t["settle"][0], t_jump + 0.05, 0.4, side),
            body_plan(d),
            key=lambda c: (c.k, c.k >= d["k_dec"]),
        ),
        st.Chapter(
            "Gap skill",
            "Jump: the walking policy's session is swapped for the gap "
            "policy, and the estimated width and distance go into its command, frozen for "
            "the whole jump. From here it is one trained network.",
            [
                st.fn_ref(gp_ref, "gap_command"),
                st.ref("gap_trial.py", r"sk.session, sk.current_policy", "session switch"),
            ],
            clip(t_jump - 0.1, t_jump + 0.9, 0.15, st.gap_cam(scene, distance=0.7)),
            body_skill(d),
        ),
        st.Chapter(
            "Landing",
            "Success needs both soles past the far edge, standing upright, "
            "for half a second. The trial records where it ended up.",
            [
                st.fn_ref("gap_trial.py", "run_trial") + " (outcome)",
                st.ref("gap_geometry.py", r"^SUCCESS_MIN_TRUNK_Z", "SUCCESS_MIN_TRUNK_Z"),
            ],
            clip(t_jump + 0.4, d["t_end"], 0.35, st.gap_cam(scene, distance=0.7)),
            body_land(d),
            seconds=9.0,
        ),
    ]


def make() -> dict:
    d = load()
    st.film(
        OUT,
        chapters(d),
        "duck-jump, step by step",
        "One gap attempt: sense, estimate, plan, jump.",
        {},
    )
    r = d["row"]
    return dict(
        mp4=OUT,
        seconds=st.seconds(OUT),
        trial=d["spec"].id,
        tag=d["spec"].tag,
        outcome=r["outcome"],
        decision=r["decision"],
        rate=r["rate"],
    )


if __name__ == "__main__":
    print(st.dump(make()))
