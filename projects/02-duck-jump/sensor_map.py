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

OUT = st.MEDIA / "sensor_map.png"
WIDTH = 0.15
CLASSES = (
    ("near platform", theme.FG),
    ("pit", theme.DIM),
    ("far platform, top + face", theme.MUTED),
    ("no target", theme.LINE),
    ("dropout", theme.BG),
)
W, H = 1920, 1080
U = H / 40  # the smallest text, px
PT = 72 / 100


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
    rsize = (540, 960)
    cam = dict(lookat=(scene.edge_x + WIDTH / 2 - 0.06, 0.0, 0.02), distance=0.66, azimuth=128.0,
               elevation=-24.0)  # fmt: skip
    ov = media.gap_overlay(arr, scene, None, np.zeros((0, 3)), rays=True)
    p0 = k * md.DECIMATION
    img = next(film.frames(p0 * md.SIM_DT, (p0 + 1) * md.SIM_DT, rsize, cam, overlay=ov,
                           attrib=False))  # fmt: skip

    theme.apply_mpl()
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(theme.BG)
    bg = fig.add_axes((0, 0, 1, 1))
    bg.set_xlim(0, W)
    bg.set_ylim(H, 0)
    bg.axis("off")
    bg.imshow(img, extent=(0, rsize[1], rsize[0], 0), zorder=0)
    bg.plot([0, W], [rsize[0], rsize[0]], color=theme.LINE, lw=1)
    bg.plot([rsize[1], rsize[1]], [0, rsize[0]], color=theme.LINE, lw=1)

    def tx(x, y, s, size=1.0, color=theme.FG, mono=False, **kw):
        bg.text(x, y, s, fontsize=size * U * PT, color=color, va=kw.pop("va", "top"),
                **(dict(family=theme.MONO_FAMILY) if mono else {}), **kw)  # fmt: skip

    head = f"GAP {100 * WIDTH:.0f} CM · TOF FRAME {j} · T {t:.2f} S ({arr['state'][k]})"
    tx(24, rsize[0] - 1.6 * U, head.upper(), 1.0, theme.FG, mono=True)

    # side view (top right)
    rx = rsize[1] + 50
    tx(rx, 16, "What the 8x8 ToF sees at a gap", 1.5, weight="semibold")
    tx(rx, 16 + 1.9 * U, "side view · white lines true edges, orange dashed estimated", 1.0,
       theme.MUTED)  # fmt: skip
    axs = fig.add_axes(((rx + 70) / W, 1 - (rsize[0] - 70) / H, (W - rx - 110) / W,
                        (rsize[0] - 70 - 16 - 3.6 * U) / H))  # fmt: skip

    def views(ax, a, b):
        for i, (_name, c) in enumerate(CLASSES[:3]):
            m = cls == i
            for p in hit[m]:
                ax.plot([o[a], p[a]], [o[b], p[b]], color=theme.DIM, lw=0.5, alpha=0.6)
            ax.scatter(hit[m, a], hit[m, b], s=22, color=c, zorder=3, edgecolors="none")
        ax.scatter([o[a]], [o[b]], s=70, marker="s", color=theme.FG, zorder=4)
        for x in (scene.edge_x, scene.far_x):
            ax.axvline(x, color=theme.FG, lw=2)
        for key in ("near_lo", "near_hi", "far_lo", "far_hi"):
            if np.isfinite(est[key]):
                ax.axvline(est[key], color=theme.ACCENT, lw=1.8, ls="--")
        ax.set_xlim(x_lo, x_hi)
        ax.tick_params(labelsize=U * PT)
        theme.style_axes(ax)

    x_lo = min(o[0], hit[cls < 3, 0].min()) - 0.03
    x_hi = max(scene.far_x + 0.06, hit[cls < 3, 0].max() + 0.03)
    views(axs, 0, 2)
    axs.set_ylim(min(-0.06, hit[cls < 3, 2].min() - 0.01), o[2] + 0.03)
    axs.set_xlabel("")
    axs.set_xticklabels([])
    tx(rx + 70, rsize[0] - 8, "z vs x (m, world); ToF = square", 1.0, theme.MUTED, mono=True,
       va="bottom")  # fmt: skip

    # the 8x8 grid (bottom left)
    gy, cell = rsize[0] + 2.6 * U, 46
    tx(24, rsize[0] + 0.8 * U, "THE 64 ZONES (CM)", 1.0, theme.MUTED, mono=True)
    dist = arr["tof_distance"][j].reshape(gp.ROWS, gp.COLS)
    cg = cls.reshape(gp.ROWS, gp.COLS)
    for r in range(gp.ROWS):
        for c in range(gp.COLS):
            col = CLASSES[cg[r, c]][1]
            bg.add_patch(plt.Rectangle((24 + c * cell, gy + r * cell), cell - 1, cell - 1,
                                       fc=col, ec=theme.LINE, lw=1))  # fmt: skip
            v = dist[r, c]
            if np.isfinite(v):
                tx(24 + c * cell + cell / 2, gy + r * cell + cell / 2, f"{100 * v:.0f}", 0.72,
                   theme.BG if cg[r, c] in (0, 2) else theme.FG, mono=True, ha="center",
                   va="center")  # fmt: skip
    ly = gy
    lx = 24 + 8 * cell + 24
    for i, (name, col) in enumerate(CLASSES):
        bg.add_patch(plt.Rectangle((lx, ly + i * 1.5 * U + 4), U * 0.7, U * 0.7, fc=col,
                                   ec=theme.LINE, lw=1))  # fmt: skip
        tx(lx + U, ly + i * 1.5 * U, f"{name} {int((cls == i).sum())}", 1.0)

    # top view (bottom middle)
    axt = fig.add_axes((870 / W, 1 - (H - 130) / H, 420 / W, (H - rsize[0] - 3.0 * U - 130) / H))
    views(axt, 0, 1)
    tx(870, rsize[0] + 0.8 * U, "TOP VIEW · Y VS X", 1.0, theme.MUTED, mono=True)

    # the numbers (bottom right)
    pc = gp.PlannerConfig()
    off = (
        0.5 * (est["near_lo"] + est["near_hi"]) - scene.edge_x,
        0.5 * (est["far_lo"] + est["far_hi"]) - scene.far_x,
    )
    nx = 1370
    rows_ = [
        ("near edge", f"true {100 * scene.edge_x:.1f}, est "
                      f"[{100 * est['near_lo']:.1f}, {100 * est['near_hi']:.1f}] cm"),
        ("far edge", f"true {100 * scene.far_x:.1f}, est "
                     f"[{100 * est['far_lo']:.1f}, {100 * est['far_hi']:.1f}] cm"),
        ("at the decision", f"w_hat {100 * row['w_hat']:.1f} cm ({100 * row['err_w']:+.2f})"),
        ("", f"d_hat {100 * row['d_hat']:.1f} cm ({100 * row['err_d']:+.2f})"),
        ("decision", f"{row['decision']}, rate {row['rate']:.2f}"),
        ("", f"at w_hat + {100 * pc.margin:.0f} cm -> {row['outcome']}"),
    ]  # fmt: skip
    y = rsize[0] + 0.8 * U
    for name, v in rows_:
        if name:
            tx(nx, y, name.upper(), 1.0, theme.MUTED, mono=True)
            y += 1.3 * U
        tx(nx, y, v, 1.0, mono=True)
        y += 1.4 * U
    tx(nx, y + 0.3 * U, f"edges offset {100 * off[0]:+.1f} / {100 * off[1]:+.1f} cm:", 1.0,
       theme.MUTED)  # fmt: skip
    tx(nx, y + 1.6 * U, "the map lives in the drifting odometry frame", 1.0, theme.MUTED)
    tx(24, H - 1.6 * U, f"trial {spec.id} · v1 · {spec.max_current:.1f} A", 1.0, theme.MUTED,
       mono=True)  # fmt: skip
    out = compose.figure_to_array(fig)
    plt.close(fig)
    out = compose.label(out, media.ATTRIBUTION, pos="br", size=theme.min_text(H), color=theme.FG,
                        weight="regular", margin=10)  # fmt: skip
    video.write_png(path, out)
    return dict(frame=j, k=k, t=t, trial=spec.id, tag=spec.tag,
                counts={n: int((cls == i).sum()) for i, (n, _) in enumerate(CLASSES)})  # fmt: skip


if __name__ == "__main__":
    print(st.dump(draw()))
    print("wrote", OUT)
