"""One-page map of the jump stack: the gap loop (ToF -> estimator -> edge map -> planner -> gap
skill -> servos) and the constant-command skills it sits beside, with where each lives.

  uv run --no-sync python stack_map.py        -> media/stack_map.png

Parameters are imported from the code (gap_perception, gap_trial, gap_geometry, replay);
file:line locations are looked up in the source when the map is drawn; best checkpoints and the
feasibility table come from data/results.json (results.py).
"""

from __future__ import annotations

import common  # noqa: F401  (headless GL setup; import before mujoco)
from common import theme

import gap_geometry as gg
import gap_perception as gp
import gap_trial as gt
import matplotlib.pyplot as plt
import replay as rp
import story as st
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = st.MEDIA / "stack_map.png"
MICRO = st.REPO / "projects" / "01-duck-brain" / "ducks" / "microduck.py"
TASKS = st.HERE / "rfs_duck_tasks" / "tasks"


def pipeline() -> list[tuple[str, str, str]]:
    ts, pc, em = gt.TrialSpec(0.05, 0.025), gp.PlannerConfig(), gp.EdgeMap()
    hz = 1 / (st.CTRL_DT * ts.tof_every)
    tab = st.res()["gap_tables"]["gap@1.00A"]
    rates = " ".join(
        f"{100 * w:.0f}:{r:.2f}" for w, r in zip(tab["widths_m"], tab["success_rate"], strict=True)
    )
    run = st.slot("gap", 1.0)
    return [
        (
            "ToF 8x8",
            f"{gp.ROWS}x{gp.COLS} zones, {gp.FOV_DEG:.0f} deg FOV, every {ts.tof_every} control "
            f"steps ({hz:.1f} Hz), {ts.dropout:.0%} dropouts; vendor tof.py's model, in the head",
            f"{st.fn_ref('gap_perception.py', 'ToF')}  · {st.fn_ref('gap_perception.py', 'frame')}",
        ),
        (
            "State estimator",
            "IMU attitude + leg odometry + head kinematics -> pose in the odometry frame; "
            "no ground-truth pose",
            f"{st.fn_ref('gap_perception.py', 'StateEstimator')}  · "
            f"{st.fn_ref('gap_perception.py', 'LegOdometry')}",
        ),
        (
            "Edge map",
            f"1-D evidence grid along odom x ({1000 * em.res:.1f} mm bins) = the memory; width "
            "from frames that see both edges",
            f"{st.fn_ref('gap_perception.py', 'EdgeMap')}  · "
            f"{st.fn_ref('gap_perception.py', 'estimate')}",
        ),
        (
            "Planner",
            f"walk at vx {pc.vx}, look down, stop at d_hat <= {100 * pc.d_target:.1f} cm, scan; "
            f"jump if table(w_hat + {100 * pc.margin:.0f} cm) >= {pc.min_success:.0%}",
            f"{st.fn_ref('gap_perception.py', 'Planner')}  · "
            f"{st.fn_ref('gap_perception.py', 'decide')}",
        ),
        (
            "Feasibility table",
            f"measured: success by width (cm:rate) {rates}",
            f"{st.fn_ref('gap_perception.py', 'FeasibilityTable')}  · eval_gap.py -> {tab['path']}",
        ),
        (
            "Gap skill (ONNX)",
            f"jump: switch to {run['name']} it {run['best_iter']}, command [w, d] frozen "
            f"(obs {gg.CMD_WIDTH_SLOT}, {gg.CMD_DIST_SLOT})",
            f"{st.fn_ref('gap_perception.py', 'gap_command')}  · "
            f"{st.ref('gap_trial.py', r'sk.session, sk.current_policy', 'session switch')}",
        ),
        (
            "BAM servos",
            f"01's MicroduckSim: BAM XL330 model, current limit {ts.max_current:.1f} A (the real "
            "robot's), +/-1 deg backlash",
            f"{st.fn_ref(MICRO, 'MicroduckSim')}  (01-duck-brain/ducks)",
        ),
    ]


def skills() -> list[tuple[str, str, str, str]]:
    def best(task):
        out = []
        for a in (1.0, 1.75):
            r = st.slot(task, a)
            out.append(f"{a:.2f} A: {r['name']} it {r['best_iter']}")
        return " · ".join(out)

    return [
        (
            "VelStand",
            "the gait; 01's velstand.onnx (joystick twist)",
            "always on between skills",
            st.fn_ref(MICRO, "Skills"),
        ),
        (
            "JumpHigh",
            f"command zeros(13), one {rp.EPISODE_S['jump_high']:.0f} s episode",
            best("jump_high"),
            st.ref(TASKS / "jump_high_env_cfg.py", r"^TASK_ID", "TASK_ID"),
        ),
        (
            "OneFoot stand",
            f"twist vy = +1 left / -1 right, {rp.EPISODE_S['onefoot_stand']:.0f} s",
            best("onefoot_stand"),
            st.ref(TASKS / "onefoot_env_cfg.py", r"^STAND_TASK_ID", "STAND_TASK_ID"),
        ),
        (
            "JumpOneFoot",
            f"twist vy = +1 / -1, {rp.EPISODE_S['onefoot']:.0f} s; lands, then two feet",
            best("onefoot"),
            st.ref(TASKS / "onefoot_env_cfg.py", r"^JUMP_TASK_ID", "JUMP_TASK_ID"),
        ),
        (
            "JumpGap",
            f"[w, d] from the planner, {rp.EPISODE_S['gap']:.0f} s",
            best("gap"),
            st.ref(TASKS / "jump_gap_env_cfg.py", r"TASK_ID", "TASK_ID"),
        ),
    ]


def draw(path=OUT) -> None:
    W, H = 19.2, 12.0
    fig = plt.figure(figsize=(W, H), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_facecolor(theme.BG)
    mono = dict(family="JetBrains Mono")
    ax.text(
        0.6,
        0.55,
        f"#RoboticsFromScratch {st.NN}",
        color=theme.ACCENT,
        fontsize=15,
        va="top",
        **mono,
    )
    ax.text(
        0.6,
        1.0,
        "Microduck jumps: from ToF to servo",
        color=theme.FG,
        fontsize=34,
        weight="bold",
        va="top",
    )
    ax.text(
        0.6,
        1.85,
        "The gap loop on the CPU (gap_trial.py, 50 Hz), and the skills a constant "
        "command triggers. Orange: the gap loop's own code; blue: where it lives.",
        color=theme.MUTED,
        fontsize=15,
        va="top",
    )

    # --- the gap loop -------------------------------------------------------------------------
    x0, bw, top, rh = 1.3, 2.6, 3.0, 0.98
    ax.text(
        x0,
        top - 0.3,
        "THE GAP LOOP   sense -> estimate -> plan -> act",
        color=theme.MUTED,
        fontsize=12,
        weight="bold",
        va="bottom",
        **mono,
    )
    for i, (name, text, where) in enumerate(pipeline()):
        y = top + i * rh
        lit = name != "Feasibility table"
        ax.add_patch(
            FancyBboxPatch(
                (x0, y + 0.06),
                bw,
                rh - 0.24,
                boxstyle="round,pad=0,rounding_size=0.12",
                fc=theme.PANEL,
                ec=theme.ACCENT if lit else theme.MUTED,
                lw=2.0,
            )
        )
        ax.text(
            x0 + bw / 2,
            y + rh / 2 - 0.06,
            name,
            ha="center",
            va="center",
            fontsize=14,
            color=theme.ACCENT if lit else theme.FG,
            weight="semibold",
        )
        if i < 6 and name not in ("Planner", "Feasibility table"):
            ax.add_patch(
                FancyArrowPatch(
                    (x0 + bw / 2, y + rh - 0.18),
                    (x0 + bw / 2, y + rh + 0.06),
                    arrowstyle="-|>",
                    mutation_scale=12,
                    color=theme.MUTED,
                    lw=1.2,
                )
            )
        ax.text(x0 + bw + 0.3, y + 0.28, text, color=theme.FG, fontsize=11.5, va="center")
        ax.text(
            x0 + bw + 0.3, y + 0.6, where, color=theme.ACCENT_2, fontsize=10, va="center", **mono
        )
    # the table feeds the planner (row 4 -> row 3), the planner hands off to the skill (3 -> 5)
    yp, yt, ys = top + 3 * rh, top + 4 * rh, top + 5 * rh
    ax.add_patch(
        FancyArrowPatch(
            (x0 + 0.02, yt + rh / 2),
            (x0 + 0.02, yp + rh / 2 + 0.15),
            connectionstyle="arc3,rad=-0.6",
            arrowstyle="-|>",
            mutation_scale=12,
            color=theme.MUTED,
            lw=1.2,
        )
    )
    xl = x0 - 0.55
    ax.plot(
        [x0, xl, xl],
        [yp + rh / 2 - 0.12, yp + rh / 2 - 0.12, ys + rh / 2],
        color=theme.ACCENT,
        lw=1.4,
    )
    ax.add_patch(
        FancyArrowPatch(
            (xl, ys + rh / 2),
            (x0 - 0.02, ys + rh / 2),
            arrowstyle="-|>",
            mutation_scale=12,
            color=theme.ACCENT,
            lw=1.4,
        )
    )
    ax.text(
        xl - 0.12,
        (yp + ys) / 2 + rh / 2,
        "jump",
        color=theme.ACCENT,
        fontsize=10,
        rotation=90,
        ha="center",
        va="center",
        **mono,
    )

    # --- the skills ---------------------------------------------------------------------------
    sx, sw = 12.2, 6.4
    ax.text(
        sx,
        top - 0.3,
        "TRIGGERED SKILLS   one constant command, one episode",
        color=theme.MUTED,
        fontsize=12,
        weight="bold",
        va="bottom",
        **mono,
    )
    for i, (name, cmd, best, where) in enumerate(skills()):
        y = top + i * 1.18
        base = name == "VelStand"
        ax.add_patch(
            FancyBboxPatch(
                (sx, y),
                sw,
                1.0,
                boxstyle="round,pad=0,rounding_size=0.12",
                fc=theme.PANEL,
                ec=theme.FG if base else theme.MUTED,
                lw=1.6,
            )
        )
        ax.text(
            sx + 0.2,
            y + 0.25,
            name,
            color=theme.FG if base else theme.ACCENT,
            fontsize=14,
            weight="semibold",
            va="center",
        )
        ax.text(sx + 2.2, y + 0.25, cmd, color=theme.FG, fontsize=10.5, va="center")
        ax.text(sx + 0.2, y + 0.55, best, color=theme.MUTED, fontsize=9.5, va="center", **mono)
        ax.text(sx + 0.2, y + 0.82, where, color=theme.ACCENT_2, fontsize=9.5, va="center", **mono)
    ax.text(
        sx,
        top + 5 * 1.18 + 0.1,
        "replay.py triggers each like a Roulade key press (Skills.trigger_behavior):\n"
        "the scheduler swaps the session for one episode, then hands back to VelStand.\n"
        "best checkpoints: results.py's rule per task (data/results.json)",
        color=theme.MUTED,
        fontsize=10.5,
        va="top",
        linespacing=1.5,
    )
    ax.add_patch(
        FancyArrowPatch(
            (x0 + bw + 6.9, ys + rh / 2),
            (sx - 0.1, top + 4 * 1.18 + 0.5),
            connectionstyle="arc3,rad=0.2",
            arrowstyle="-|>",
            mutation_scale=12,
            color=theme.ACCENT,
            lw=1.2,
            ls="--",
        )
    )

    # --- training + caveat --------------------------------------------------------------------
    fy = top + 7 * rh + 0.35
    ax.plot([0.6, W - 0.6], [fy - 0.2, fy - 0.2], color=theme.PANEL, lw=1.5)
    ax.text(
        0.6,
        fy,
        "TRAINED  mjlab (MuJoCo Warp) + rsl_rl PPO, rfs_duck_tasks/, warm-started "
        "from 01's VelStand; 61-D observation, +/-1 deg backlash robot, domain randomisation "
        f"(train_jumps.py).   {st.fn_ref('train_jumps.py', 'export_run')}",
        color=theme.FG,
        fontsize=11,
        va="top",
    )
    ax.text(
        0.6,
        fy + 0.45,
        "SIM ONLY  the real robot's firmware triggers a skill with a constant "
        "command (robotctl), so a per-jump gap width cannot reach the policy: the gap loop "
        "runs in 01's CPU sim only.",
        color=theme.MUTED,
        fontsize=11,
        va="top",
    )
    fig.savefig(path, facecolor=theme.BG, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    draw()
    print("wrote", OUT)
