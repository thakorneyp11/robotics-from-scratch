"""What the head's 8x8 ToF sensor sees at a gap: its 64 zone rays hitting the take-off platform,
the pit and the far platform, from a real gap_trial.py run, with the estimated vs true edges.

  uv run --no-sync python sensor_map.py      -> media/sensor_map.png

The trial is media.py's 15 cm refusal trial (gap_trial.run_trial, v1 = estimates only, the
measured 1.0 A feasibility table), re-run here so the duck can be rendered at the chosen ToF
frame. The frame shown is the one, while the duck stands and scans, whose returns cover all
three surfaces best. Everything drawn is that frame's rays (origin, direction, distance) and the
estimator's state at that control step.
"""

from __future__ import annotations

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import compose, theme, video

import gap_perception as gp
import matplotlib.pyplot as plt
import media
import numpy as np
import story as st
from ducks import microduck as md
from gap_geometry import GAP_DEPTH

OUT = st.MEDIA / "sensor_map.png"
WIDTH = 0.15
CLASSES = (
    ("near platform", theme.FG),
    ("pit", theme.BAD),
    ("far platform, top + face", theme.ACCENT_2),
    ("no target", theme.MUTED),
    ("dropout", theme.PANEL),
)


def classify(arr: dict, j: int, scene) -> tuple[np.ndarray, np.ndarray]:
    """Hit points (64, 3) world and a class index per zone (CLASSES order)."""
    o, dist, dirs = arr["tof_origin"][j], arr["tof_distance"][j], arr["tof_dirs"][j]
    status = arr["tof_status"][j]
    hit = o + dirs * np.nan_to_num(dist)[:, None]
    cls = np.full(64, 3)
    ok = np.isfinite(dist) & (status == gp.STATUS_VALID)
    top = np.abs(hit[:, 2]) < 0.006
    cls[ok & top & (hit[:, 0] <= scene.edge_x + 0.002)] = 0
    cls[ok & top & (hit[:, 0] >= scene.far_x - 0.002)] = 2
    cls[ok & ~top & (hit[:, 2] < 0)] = 1
    cls[ok & ~top & (hit[:, 2] < 0) & (np.abs(hit[:, 0] - scene.far_x) < 0.01)] = 2
    cls[status == gp.STATUS_FAILED] = 4
    return hit, cls


def pick_frame(arr: dict, scene) -> int:
    best, score = 0, -1
    for j, k in enumerate(arr["tof_k"]):
        if arr["state"][min(k, len(arr["state"]) - 1)] == "jump":
            continue
        h, c = classify(arr, j, scene)
        far_top = (c == 2) & (np.abs(h[:, 2]) < 0.006)
        s = min((c == 0).sum(), (c == 1).sum(), far_top.sum())
        if s > score:
            best, score = j, s
    return best


def draw(path=OUT) -> dict:
    row, film, arr, scene, spec = st.gap_trial(WIDTH)
    j = pick_frame(arr, scene)
    k = int(arr["tof_k"][j])
    hit, cls = classify(arr, j, scene)
    o = arr["tof_origin"][j]
    ox = float(arr["odom_origin_world"][0])
    est = {key: float(arr[key][k]) + ox for key in ("near_lo", "near_hi", "far_lo", "far_hi")}
    t = k * st.CTRL_DT

    # --- the rendered duck at that control step, rays drawn from the same arrays ----------------
    size = (600, 1280)
    cam = dict(
        lookat=(scene.edge_x + WIDTH / 2 - 0.06, 0.0, 0.02),
        distance=0.62,
        azimuth=128.0,
        elevation=-24.0,
    )
    ov = media.gap_overlay(arr, scene, None, np.zeros((0, 3)), rays=True)
    p0 = k * md.DECIMATION
    img = next(film.frames(p0 * md.SIM_DT, (p0 + 1) * md.SIM_DT, size, cam, overlay=ov))
    img = compose.label(
        img,
        f"gap {100 * WIDTH:.0f} cm · ToF frame {j} at t = {t:.2f} s "
        f"({arr['state'][k]}) · rays grey, returns white, true edges white, "
        "estimated edge brackets orange",
        pos="tl",
        size=16,
    )

    # --- side view, top view, the 8x8 grid ------------------------------------------------------
    theme.apply_mpl()
    fig = plt.figure(figsize=(12.8, 8.4), dpi=100)
    fig.patch.set_facecolor(theme.BG)
    fig.text(
        0.03,
        0.965,
        "What the 8x8 ToF sees at a gap",
        color=theme.ACCENT,
        fontsize=24,
        weight="semibold",
        va="top",
    )
    counts = " · ".join(f"{name} {int((cls == i).sum())}" for i, (name, _) in enumerate(CLASSES))
    fig.text(
        0.03,
        0.918,
        f"One frame, {gp.ROWS}x{gp.COLS} zones over {gp.FOV_DEG:.0f} deg: "
        f"{counts}.\nFrom gap_trial.py (v1: estimates only), trial {spec.id}, "
        f"{spec.max_current:.1f} A, the measured feasibility table.",
        color=theme.FG,
        fontsize=12.5,
        va="top",
        linespacing=1.5,
    )
    axs = fig.add_axes((0.05, 0.42, 0.42, 0.37))
    axt = fig.add_axes((0.55, 0.42, 0.42, 0.37))
    for ax, (a, b, lab) in ((axs, (0, 2, "z (m)")), (axt, (0, 1, "y (m)"))):
        for i, (name, c) in enumerate(CLASSES[:3]):
            m = cls == i
            for p in hit[m]:
                ax.plot([o[a], p[a]], [o[b], p[b]], color=theme.MUTED, lw=0.5, alpha=0.5)
            ax.scatter(hit[m, a], hit[m, b], s=18, color=c, label=name, zorder=3)
        ax.scatter(
            [o[a]], [o[b]], s=60, marker="s", color=theme.ACCENT, zorder=4, label="ToF (head)"
        )
        ax.set_xlabel("x (m), world")
        ax.set_ylabel(lab)
    # the platforms in the side view
    x_lo = min(o[0], hit[cls < 3, 0].min()) - 0.03
    x_hi = max(scene.far_x + 0.1, hit[cls < 3, 0].max() + 0.03)
    for xa, xb in ((x_lo, scene.edge_x), (scene.far_x, x_hi)):
        axs.fill_between([xa, xb], [-0.02, -0.02], [0, 0], color=theme.PANEL, zorder=0)
    axs.plot(
        [scene.edge_x, scene.edge_x, scene.far_x, scene.far_x],
        [0, -GAP_DEPTH / 3, -GAP_DEPTH / 3, 0],
        color=theme.MUTED,
        lw=1,
        ls=":",
    )
    for ax in (axs, axt):
        for x in (scene.edge_x, scene.far_x):
            ax.axvline(x, color=theme.FG, lw=2, alpha=0.9)
        for key in ("near_lo", "near_hi", "far_lo", "far_hi"):
            if np.isfinite(est[key]):
                ax.axvline(est[key], color=theme.ACCENT, lw=1.5, ls="--")
        ax.set_xlim(x_lo, x_hi)
    axs.set_ylim(min(-0.06, hit[cls < 3, 2].min() - 0.01), o[2] + 0.03)
    axs.set_title(
        "side view: true edges (white), estimated brackets (orange, dashed)",
        loc="left",
        fontsize=11,
    )
    axt.set_title("top view: the zones spread across the gap", loc="left", fontsize=11)
    axs.legend(loc="lower left", fontsize=9, frameon=False, ncol=2)
    # the 8x8 grid, coloured by class, with the distance in cm
    axg = fig.add_axes((0.05, 0.05, 0.22, 0.30))
    rgb = np.array([theme.rgba01(CLASSES[c][1]) for c in cls]).reshape(gp.ROWS, gp.COLS, 4)
    axg.imshow(rgb, interpolation="nearest")
    dist = arr["tof_distance"][j].reshape(gp.ROWS, gp.COLS)
    for r in range(gp.ROWS):
        for c in range(gp.COLS):
            v = dist[r, c]
            cc = cls.reshape(gp.ROWS, gp.COLS)[r, c]
            axg.text(
                c,
                r,
                "" if not np.isfinite(v) else f"{100 * v:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                family="JetBrains Mono",
                color=theme.BG if cc in (0, 2) else theme.FG,
            )
    axg.set_xticks([])
    axg.set_yticks([])
    axg.set_title("the 64 zones (cm)", loc="left", fontsize=11)
    # the numbers: this frame's estimate, and the decision
    e_w = est["far_lo"] - est["near_hi"], est["far_hi"] - est["near_lo"]
    lines = [
        (
            "near edge",
            f"true {100 * scene.edge_x:5.1f} cm   bracket "
            f"[{100 * est['near_lo']:.1f}, {100 * est['near_hi']:.1f}] cm",
        ),
        (
            "far edge",
            f"true {100 * scene.far_x:5.1f} cm   bracket "
            f"[{100 * est['far_lo']:.1f}, {100 * est['far_hi']:.1f}] cm",
        ),
        (
            "width, this frame's map",
            f"[{100 * e_w[0]:.1f}, {100 * e_w[1]:.1f}] cm (true {100 * WIDTH:.1f} cm)",
        ),
        (
            "at the decision",
            f"w_hat {100 * row['w_hat']:.1f} cm (err {100 * row['err_w']:+.2f})"
            f"   d_hat {100 * row['d_hat']:.1f} cm (err {100 * row['err_d']:+.2f})",
        ),
        (
            "decision",
            f"{row['decision']} ({row['reason']}), table rate {row['rate']:.2f} at "
            f"w_hat + {100 * gp.PlannerConfig().margin:.0f} cm -> {row['outcome']}",
        ),
    ]
    y = 0.33
    for name, v in lines:
        fig.text(0.31, y, name, color=theme.MUTED, fontsize=11.5, va="top")
        fig.text(0.47, y, v, color=theme.FG, fontsize=11.5, va="top", family="JetBrains Mono")
        y -= 0.045
    off = (
        0.5 * (est["near_lo"] + est["near_hi"]) - scene.edge_x,
        0.5 * (est["far_lo"] + est["far_hi"]) - scene.far_x,
    )
    fig.text(
        0.31,
        0.085,
        "The estimator works in its odometry frame; x here is world x (shifted "
        "by the trial's logged odom origin,\nan eval-only quantity). Both brackets sit "
        f"{100 * off[0]:+.1f} / {100 * off[1]:+.1f} cm from the true edges: "
        "the map is in the odometry "
        "frame, which drifts.",
        color=theme.MUTED,
        fontsize=10,
        va="top",
        linespacing=1.4,
    )
    fig.text(
        0.31,
        0.022,
        f"{st.fn_ref('gap_perception.py', 'ToF')} · "
        f"{st.fn_ref('gap_perception.py', 'zone_directions')} · "
        f"{st.fn_ref('gap_trial.py', 'run_trial')}",
        color=theme.ACCENT_2,
        fontsize=9.5,
        family="JetBrains Mono",
        va="top",
    )
    bottom = compose.figure_to_array(fig)
    plt.close(fig)
    if bottom.shape[1] != size[1]:
        bottom = compose.resize(bottom, (int(bottom.shape[0] * size[1] / bottom.shape[1]), size[1]))
    video.write_png(path, np.concatenate([img, bottom], axis=0))
    return dict(frame=j, k=k, t=t, trial=spec.id, tag=spec.tag, counts=counts)


if __name__ == "__main__":
    print(st.dump(draw()))
    print("wrote", OUT)
