"""One-page map of the jump stack: the gap loop (ToF -> estimator -> edge map -> planner -> gap
skill -> servos) as a numbered column, and the constant-command skills it sits beside, with where
each lives.

  uv run --no-sync python stack_map.py        -> media/stack_map.png

Parameters are imported from the code (gap_perception, gap_trial, gap_geometry, replay);
file:line locations are looked up in the source when the map is drawn; best checkpoints and the
feasibility table come from data/results.json (results.py). Layout in units of 1/40 of the image
height (the smallest text allowed).
"""

from __future__ import annotations

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import theme

import gap_perception as gp
import gap_trial as gt
import matplotlib.pyplot as plt
import replay as rp
import story as st

OUT = st.MEDIA / "stack_map.png"
MICRO = st.REPO / "projects" / "01-duck-brain" / "ducks" / "microduck.py"
TASKS = st.HERE / "rfs_duck_tasks" / "tasks"
W, H = 2000, 1000  # px
U = H / 40  # the smallest text, px
PT = 72 / 100  # px -> points at 100 dpi
MONO = dict(family=theme.MONO_FAMILY)


def pipeline() -> list[tuple[str, str, str, bool]]:
    """(name, what it does, where it lives, lit). Lit: the row the map is about."""
    ts, pc, em = gt.TrialSpec(0.05, 0.025), gp.PlannerConfig(), gp.EdgeMap()
    hz = 1 / (st.CTRL_DT * ts.tof_every)
    tab = st.res()["gap_tables"]["gap@1.00A"]
    pairs = zip(tab["widths_m"], tab["success_rate"], strict=True)
    rates = " · ".join(f"{100 * w:.0f} cm {r:.2f}" for w, r in pairs if 0 < w <= 0.2)
    run = st.slot("gap", 1.0)
    gpf = "gap_perception.py"
    return [
        ("ToF 8x8", f"{gp.ROWS}x{gp.COLS} zones, {gp.FOV_DEG:.0f} deg FOV, {hz:.1f} Hz, "
         f"{ts.dropout:.0%} dropouts; the vendor's tof.py model, in the head",
         f"{st.fn_ref(gpf, 'ToF')} · {st.fn_ref(gpf, 'frame')}", False),
        ("State estimator", "IMU attitude + leg odometry: pose in the odometry frame, no ground "
         "truth", f"{st.fn_ref(gpf, 'StateEstimator')} · {st.fn_ref(gpf, 'LegOdometry')}", False),
        ("Edge map", f"evidence grid along odometry x ({1000 * em.res:.1f} mm bins): the memory",
         f"{st.fn_ref(gpf, 'EdgeMap')} · {st.fn_ref(gpf, 'estimate')}", False),
        ("Planner", f"walk, look down, stop at d_hat <= {100 * pc.d_target:.1f} cm, scan; jump if "
         f"table(w_hat + {100 * pc.margin:.0f} cm) >= {pc.min_success:.0%}",
         f"{st.fn_ref(gpf, 'Planner')} · {st.fn_ref(gpf, 'decide')}", False),
        ("Feasibility table", f"measured on the gap policy (GPU eval): {rates}",
         f"{st.fn_ref(gpf, 'FeasibilityTable')} · {tab['path']}", False),
        ("Gap skill (ONNX)", f"{run['name']} it {run['best_iter']}, the planner's [w, d] in its "
         "command: sim only (see below)",
         f"{st.fn_ref(gpf, 'gap_command')} · "
         f"{st.ref('gap_trial.py', r'sk.session, sk.current_policy', 'session switch')}", True),
        ("BAM servos", f"01's MicroduckSim: BAM XL330 model, {ts.max_current:.1f} A current limit "
         "(the real robot's), +/-1 deg backlash", st.fn_ref(MICRO, "MicroduckSim"), False),
    ]  # fmt: skip


def skills() -> list[tuple[str, str, str, str]]:
    def best(task):
        return " · ".join(f"{a:.2f} A it {st.slot(task, a)['best_iter']}" for a in (1.0, 1.75))

    ep = rp.EPISODE_S
    return [
        ("VelStand", "the gait, 01's velstand.onnx; always on between skills", "",
         st.fn_ref(MICRO, "Skills")),
        ("JumpHigh", f"command zeros(13), one {ep['jump_high']:.0f} s episode", best("jump_high"),
         st.ref(TASKS / "jump_high_env_cfg.py", r"^TASK_ID", "TASK_ID")),
        ("OneFoot stand", f"twist vy = +1 left / -1 right, {ep['onefoot_stand']:.0f} s",
         best("onefoot_stand"),
         st.ref(TASKS / "onefoot_env_cfg.py", r"^STAND_TASK_ID", "STAND_TASK_ID")),
        ("JumpOneFoot", f"twist vy = +1 / -1, {ep['onefoot']:.0f} s", best("onefoot"),
         st.ref(TASKS / "onefoot_env_cfg.py", r"^JUMP_TASK_ID", "JUMP_TASK_ID")),
        ("JumpGap", f"[w, d] from the planner, {ep['gap']:.0f} s", best("gap"),
         st.ref(TASKS / "jump_gap_env_cfg.py", r"TASK_ID", "TASK_ID")),
    ]  # fmt: skip


def draw(path=OUT) -> None:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(theme.BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def t(x, y, s, size=1.0, color=theme.FG, mono=False, **kw):
        ax.text(x, y, s, fontsize=size * U * PT, color=color, va=kw.pop("va", "top"),
                **(MONO if mono else {}), **kw)  # fmt: skip

    def hair(x0, x1, y):
        ax.plot([x0, x1], [y, y], color=theme.LINE, lw=1, solid_capstyle="butt")

    x0, xr = 60, 1270
    t(x0, 1.0 * U, f"#ROBOTICSFROMSCRATCH {st.NN}", 1.0, theme.MUTED, mono=True)
    t(x0, 2.4 * U, "Microduck jumps: from ToF to servo", 2.2, weight="semibold")
    t(x0, 5.2 * U, "The gap loop runs on the CPU at 50 Hz (gap_trial.py); each skill is one "
      "constant command for one episode.", 1.0, theme.MUTED)  # fmt: skip

    top = 7.6 * U
    t(x0, top, "THE GAP LOOP · SENSE -> ESTIMATE -> PLAN -> ACT", 1.0, theme.MUTED, mono=True)
    row_h = 3.75 * U
    y = top + 1.7 * U
    for i, (name, what, where, lit) in enumerate(pipeline(), 1):
        hair(x0, xr - 60, y)
        if lit:
            ax.add_patch(plt.Rectangle((x0 - 24, y), 6, row_h, color=theme.ACCENT, lw=0))
        t(x0, y + 0.4 * U, f"{i:02d}", 1.0, theme.MUTED, mono=True)
        t(x0 + 70, y + 0.25 * U, name, 1.2, weight="semibold")
        t(x0 + 70, y + 1.55 * U, what, 1.0)
        t(x0 + 70, y + 2.6 * U, where, 1.0, theme.MUTED, mono=True)
        y += row_h
    hair(x0, xr - 60, y)

    t(xr, top, "TRIGGERED SKILLS", 1.0, theme.MUTED, mono=True)
    y = top + 1.7 * U
    srow = 5.15 * U
    for name, cmd, best, where in skills():
        hair(xr, W - 60, y)
        t(xr, y + 0.25 * U, name, 1.2, weight="semibold")
        t(xr, y + 1.55 * U, cmd, 1.0)
        if best:
            t(xr, y + 2.6 * U, best, 1.0, theme.MUTED, mono=True)
        t(xr, y + (3.65 if best else 2.6) * U, where, 1.0, theme.MUTED, mono=True)
        y += srow
    hair(xr, W - 60, y)

    t(x0, 36.6 * U, "Sim only: the real robot's firmware triggers a skill with a constant command "
      "(robotctl), so a per-jump gap width cannot reach the policy.", 1.0, theme.FG)  # fmt: skip
    t(x0, 38.0 * U, "Trained in mjlab (MuJoCo Warp) + rsl_rl PPO, rfs_duck_tasks/, warm-started "
      "from 01's VelStand. Best checkpoints: results.py's rule per task.",
      1.0, theme.MUTED)  # fmt: skip
    from common import compose, video

    video.write_png(path, compose.figure_to_array(fig))
    plt.close(fig)


if __name__ == "__main__":
    draw()
    print("wrote", OUT)
