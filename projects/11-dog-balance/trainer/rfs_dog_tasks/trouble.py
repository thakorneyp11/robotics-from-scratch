"""The trouble the dog meets in training: the board it stands on leans and it gets shoved.

The same recipe as the test (experiments/bench/world.py: three slow sines a direction, shoves that
last 0.1 s), written for thousands of worlds at once. It is an mjlab action term with no actions,
because those are the only terms called before every physics step.

Each world has a difficulty from 0 to 1. Surviving an attempt raises it, falling lowers it, so
every world stays near the edge of what the policy can do: about 7 attempts in 10 survive.
"""

from dataclasses import dataclass

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .plant import plant

PEAK_DEG, IMPULSE = 38.0, 2.8  # at difficulty 1 (the test goes to 35 degrees and 1.9 N·s)
BOTH = 0.85  # when a world has both, each is at most this share
SETTLE, SECONDS, SHOVE_S, SHOVES = 0.5, 10.0, 0.1, 4
TILT, SHOVE, TOGETHER = 0, 1, 2
KINDS = (TILT,) * 3 + (SHOVE,) * 3 + (TOGETHER,) * 4  # by world number, so a level means one thing


@dataclass(kw_only=True)
class TroubleCfg(ActionTermCfg):
    entity_name: str = "robot"
    start_level: float = 0.1

    def build(self, env):
        return Trouble(self, env)


class Trouble(ActionTerm):
    def __init__(self, cfg: TroubleCfg, env):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self.board = env.scene["board"]
        self.board_joints = self.board.find_joints(
            ["board_roll", "board_pitch"], preserve_order=True
        )[0]
        self.arm = self._entity.find_joints(list(plant.ARM_JOINTS), preserve_order=True)[0]
        self.arm_pose = torch.tensor(plant.STAND[12:], dtype=torch.float, device=dev).expand(n, -1)
        self.base = self._entity.find_bodies("base")[0]
        self.kind = torch.tensor(KINDS, device=dev)[torch.arange(n, device=dev) % len(KINDS)]
        self.level = torch.full((n,), cfg.start_level, device=dev)
        self.t = torch.zeros(n, device=dev)
        self.waves = torch.zeros(n, 3, 4, device=dev)  # freq, phase, weight x, weight y
        self.shoves = torch.zeros(n, SHOVES, 4, device=dev)  # time, impulse x, y, height
        self.force = torch.zeros(n, 3, device=dev)
        self.grid = torch.arange(0, SECONDS, 0.05, device=dev)
        self._none = torch.zeros(n, 0, device=dev)

    action_dim = 0

    @property
    def raw_action(self):
        return self._none

    def process_actions(self, actions):
        pass

    @property
    def on_board(self):
        return self.kind != SHOVE

    def promote(self, env_ids) -> dict:
        """Move the difficulty of the worlds whose attempt just ended. Called before ``reset``."""
        lasted = self.t[env_ids]
        u = torch.rand_like(lasted)
        survived = self._env.termination_manager.time_outs[env_ids] & (lasted > 0.9 * SECONDS)
        fell = self._env.termination_manager.terminated[env_ids]
        level = self.level[env_ids] + 0.06 * u * survived - 0.15 * u * fell
        # the ones that finish the programme start again somewhere in its upper half
        level = torch.where(level > 1, 0.5 + 0.5 * torch.rand_like(level), level)
        self.level[env_ids] = level.clamp(0, 1)
        mean = [self.level[self.kind == k].mean() for k in (TILT, SHOVE, TOGETHER)]
        return {"tilt_deg": mean[0] * PEAK_DEG, "shove_Ns": mean[1] * IMPULSE, "both": mean[2]}

    def _lean(self, waves, t):
        """Tilt vectors (n, T, 2) at times t (n, T), as bench.world.tilt."""
        angle = 2 * torch.pi * waves[:, None, :, 0] * t[..., None] + waves[:, None, :, 1]
        lean = torch.einsum("ntk,nkc->ntc", torch.sin(angle), waves[..., 2:])
        ramp = ((t - SETTLE) / 1.0).clamp(0, 1)
        return lean * (ramp * ramp * (3 - 2 * ramp))[..., None]

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device)
        ids = ids if env_ids is None else ids[env_ids]
        n, dev = len(ids), self.device
        rand = lambda *s: torch.rand(*s, device=dev)  # noqa: E731
        kind, both = self.kind[ids], torch.where(self.kind[ids] == TOGETHER, BOTH, 1.0)
        # an attempt is drawn at 0.5 to 1 of its world's level, so easy ones are not forgotten
        size = self.level[ids] * both * (0.5 + 0.5 * rand(n))
        waves = torch.cat([0.1 + 0.5 * rand(n, 3, 1), 2 * torch.pi * rand(n, 3, 1),
                           torch.randn(n, 3, 2, device=dev)], -1)  # fmt: skip
        peak = self._lean(waves, self.grid.expand(n, -1)).norm(dim=-1).amax(1)
        want = torch.deg2rad(torch.tensor(PEAK_DEG)) * size * (kind != SHOVE)
        waves[..., 2:] *= (want / peak)[:, None, None]
        self.waves[ids] = waves
        a = 2 * torch.pi * rand(n, SHOVES)
        j = (IMPULSE * size * (kind != TILT))[:, None] * (0.7 + 0.3 * rand(n, SHOVES))
        at = 1.2 + 2.2 * torch.arange(SHOVES, device=dev) + 0.8 * rand(n, SHOVES)
        self.shoves[ids] = torch.stack(
            [at, j * torch.cos(a), j * torch.sin(a), -0.02 + 0.05 * rand(n, SHOVES)], -1
        )
        self.t[ids] = 0.0
        self.force[ids] = 0.0

    def apply_actions(self):
        dt = self._env.physics_dt
        lean = self._lean(self.waves, (self.t + dt)[:, None])[:, 0]
        angles = torch.stack(plant.board_angles(lean[:, 0], lean[:, 1], torch), -1)
        self.board.set_joint_position_target(angles, joint_ids=self.board_joints)
        self._entity.set_joint_position_target(self.arm_pose, joint_ids=self.arm)
        since = self.t[:, None] - self.shoves[..., 0]
        now = ((since >= 0) & (since < SHOVE_S)).float()
        self.force[:, :2] = (now[..., None] * self.shoves[..., 1:3]).sum(1) / SHOVE_S
        at = torch.zeros_like(self.force)
        at[:, 0], at[:, 2] = -0.03, (now * self.shoves[..., 3]).sum(1)
        data = self._entity.data
        arm = rotate(data.root_link_quat_w, at) + data.root_link_pos_w
        arm = arm - data.body_com_pos_w[:, self.base[0]]
        self._entity.write_external_wrench_to_sim(
            self.force[:, None], torch.cross(arm, self.force, dim=-1)[:, None], body_ids=self.base
        )
        self.t += dt


def rotate(quat, v):
    """Rotate vectors by unit quaternions (w, x, y, z)."""
    w, u = quat[..., :1], quat[..., 1:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def unrotate(quat, v):
    return rotate(quat * quat.new_tensor([1.0, -1.0, -1.0, -1.0]), v)
