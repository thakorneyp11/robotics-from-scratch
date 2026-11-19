"""One-page map of the duck's control stack: every arrow, in sim and on the robot.

uv run python stack_map.py   -> media/stack_map.png

Citations are file:line at the SHAs pinned in fetch_vendor.py.
  sim  = Open_Duck_Playground/playground/open_duck_mini_v2/
  real = Open_Duck_Mini_Runtime/ (scripts/v2_rl_walk_mujoco.py = RLWalk, the loop on the Pi)
"""

from dataclasses import dataclass

import common  # noqa: F401
from common import paths, theme

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


@dataclass(frozen=True)
class Stage:
    name: str
    sim: str
    sim_ref: str
    real: str
    real_ref: str
    differs: bool


STACK = [
    Stage("IMU",
          "MuJoCo gyro + accelerometer on site imu, read at the control instant",
          "mujoco_infer_base.py:239 get_gyro / :242 get_accelerometer",
          "BNO055 over I2C (NDOF, axis remap); own thread, latest sample from a queue",
          "raw_imu.py:123 imu_worker / :150 get_data", True),
    Stage("Accel offset",
          "accel x += 1.3   (training: .at[0].set() result discarded -> +0)",
          "mujoco_infer.py:74   (joystick.py:502)",
          "accel x -= x_offset, and x_offset = 0 (tare_x is commented out)",
          "raw_imu.py:139", True),
    Stage("Joints",
          "qpos / qvel of the 14 actuated joints, exact",
          "mujoco_infer.py:76-77",
          "Feetech STS3215 present pos / vel over serial, rounded to 0.001",
          "rustypot_position_hwi.py:146 / :148", True),
    Stage("Foot contacts",
          "any MuJoCo contact between foot body and floor body",
          "mujoco_infer_base.py:259 check_contact",
          "two GPIO switches (D22, D27) with pull-ups",
          "feet_contacts.py:18 get", True),
    Stage("Phase clock",
          "imitation_i += 1, then build obs; 27 steps = 0.54 s per gait cycle",
          "mujoco_infer.py:176",
          "build obs, then imitation_i += 1 + offset (duck_config)",
          "v2_rl_walk_mujoco.py:257", True),
    Stage("Observation",
          "101-D: gyro, accel, cmd, q-q0, qdot, 3 last actions, targets, contacts, phase",
          "mujoco_infer.py:67 get_obs",
          "same 101-D layout and order",
          "v2_rl_walk_mujoco.py:123 get_obs", False),
    Stage("Policy",
          "BEST_WALK_ONNX_2.onnx, onnxruntime CPU: obs[1,101] -> action[1,14]",
          "mujoco_infer.py:203 policy.infer",
          "same ONNX file on the Raspberry Pi",
          "v2_rl_walk_mujoco.py:282 policy.infer", False),
    Stage("Action -> target",
          "target = q0 + 0.25 * action  (q0 = keyframe 'home')",
          "mujoco_infer.py:212",
          "target = init_pos + 0.25 * action  (init_pos == 'home', checked)",
          "v2_rl_walk_mujoco.py:290", False),
    Stage("Clip / filter",
          "clip to +/-5.24 rad/s x 20 ms; low-pass commented out",
          "mujoco_infer.py:217",
          "clip commented out; optional low-pass on targets after 1 s; head += gamepad",
          "v2_rl_walk_mujoco.py:301 / :310", True),
    Stage("Actuate",
          "data.ctrl -> <position> actuator, kp 13.37, |tau| <= 3.23 N m",
          "mujoco_infer.py:231 (xmls/open_duck_mini_v2.xml:49)",
          "set_position_all -> servo's own PD: kp register 30 (head 8), kd 0",
          "rustypot_position_hwi.py:114 (v2_rl_walk_mujoco.py:179)", True),
    Stage("Loop timing",
          "10 x mj_step(2 ms) per control step: exactly 50 Hz in sim time",
          "mujoco_infer_base.py:15-16",
          "sleep(1/50 - took); prints a warning when a step overruns",
          "v2_rl_walk_mujoco.py:325-328", True),
]  # fmt: skip


def draw(path) -> None:
    W, H = 19.2, 12.0
    fig = plt.figure(figsize=(W, H), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_facecolor(theme.BG)

    ax.text(0.6, 0.55, "#RoboticsFromScratch 01", color=theme.ACCENT, fontsize=15,
            family="JetBrains Mono", va="top")  # fmt: skip
    ax.text(0.6, 1.0, "Open Duck Mini v2: from IMU to motor", color=theme.FG,
            fontsize=34, weight="bold", va="top")  # fmt: skip
    ax.text(0.6, 1.85,
            "Every arrow of the walking stack, in simulation (Open_Duck_Playground) and on the "
            "robot (Open_Duck_Mini_Runtime). Orange = the two sides differ.",
            color=theme.MUTED, fontsize=15, va="top")  # fmt: skip

    x_stage, x_sim, x_real = 0.6, 3.55, 11.45
    col_w = 7.6
    top, row_h = 3.05, 0.8
    ax.text(x_sim, top - 0.35, "SIM   playground/open_duck_mini_v2/", color=theme.MUTED,
            fontsize=12, family="JetBrains Mono", weight="bold", va="bottom")  # fmt: skip
    ax.text(x_real, top - 0.35, "REAL   Open_Duck_Mini_Runtime/", color=theme.MUTED,
            fontsize=12, family="JetBrains Mono", weight="bold", va="bottom")  # fmt: skip

    for i, s in enumerate(STACK):
        y = top + i * row_h
        edge = theme.ACCENT if s.differs else theme.MUTED
        box = FancyBboxPatch((x_stage, y + 0.06), 2.55, row_h - 0.2,
                             boxstyle="round,pad=0,rounding_size=0.12",
                             fc=theme.PANEL, ec=edge, lw=2.0)  # fmt: skip
        ax.add_patch(box)
        ax.text(
            x_stage + 1.275,
            y + row_h / 2 - 0.04,
            s.name,
            ha="center",
            va="center",
            color=theme.ACCENT if s.differs else theme.FG,
            fontsize=14,
            weight="semibold",
        )
        if i < len(STACK) - 1:
            ax.add_patch(FancyArrowPatch((x_stage + 1.275, y + row_h - 0.14),
                                         (x_stage + 1.275, y + row_h + 0.06),
                                         arrowstyle="-|>", mutation_scale=12,
                                         color=theme.MUTED, lw=1.2))  # fmt: skip
        for x, text, ref in ((x_sim, s.sim, s.sim_ref), (x_real, s.real, s.real_ref)):
            ax.text(x, y + 0.2, _fit(text, col_w), color=theme.FG, fontsize=12, va="center")
            ax.text(x, y + 0.5, ref, color=theme.ACCENT_2, fontsize=10.5,
                    family="JetBrains Mono", va="center")  # fmt: skip
        ax.plot([x_sim, W - 0.6], [y + row_h - 0.07] * 2, color=theme.PANEL, lw=1)

    foot = top + len(STACK) * row_h + 0.25
    ax.text(0.6, foot,
            "Pinned: Open_Duck_Playground b9be205 · Open_Duck_Mini_Runtime 376de65 · "
            "Open_Duck_Mini b23317a (BEST_WALK_ONNX_2.onnx)",
            color=theme.MUTED, fontsize=11, family="JetBrains Mono", va="top")  # fmt: skip
    fig.savefig(path, facecolor=theme.BG, dpi=100)
    plt.close(fig)


def _fit(text: str, width_in: float, size: float = 12) -> str:
    """Hard cap: about 0.55 em per character at this size."""
    max_chars = int(width_in * 72 / (size * 0.55))
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


if __name__ == "__main__":
    out = paths.media_dir(__file__) / "stack_map.png"
    draw(out)
    print(f"wrote {out}")
