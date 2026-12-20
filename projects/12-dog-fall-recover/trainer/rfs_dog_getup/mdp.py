"""What the policy sees and what it is paid for."""

import numpy as np
import torch
from mjlab.managers.manager_base import ManagerTermBase
from rfs_dog_tasks.mdp import GYRO_NOISE, JOINT_NOISE, TILT_BIAS, TILT_NOISE
from rfs_dog_tasks.trouble import rotate

from .follow import AHEAD
from .shared import BANK

UPRIGHT = float(np.cos(np.radians(14)))
LOW = 0.085  # m: standing in the stance the trunk is higher than this, lying on its belly lower


def follow(env):
    return env.action_manager.get_term("follow")


def robot(env):
    return env.scene["robot"].data


def joints(env):
    return follow(env).ids


# --- observations


class readings(ManagerTermBase):
    """Gravity's direction, turn rate and all 15 joint angles, as the real dog reports them."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.bias = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.bias[ids] = TILT_BIAS * (2 * torch.rand_like(self.bias[ids]) - 1)

    def __call__(self, env):
        data = robot(env)
        g = data.projected_gravity_b
        lean = torch.zeros_like(g)
        lean[:, :2] = self.bias + TILT_NOISE * torch.randn_like(self.bias)
        g = g + torch.cross(lean, g, dim=-1)
        gyro = data.root_link_ang_vel_b
        q = data.joint_pos_biased[:, joints(env)]
        return torch.cat([
            g / g.norm(dim=-1, keepdim=True),
            gyro + GYRO_NOISE * torch.randn_like(gyro),
            q + JOINT_NOISE * torch.randn_like(q),
        ], -1)  # fmt: skip


def motion(env):
    """The slow motion's next command, the one ``AHEAD`` later, and what it has added so far."""
    f = follow(env)
    f.decide()  # the dog has moved since the last command
    return torch.cat([f.motion(), f.motion(AHEAD), f.extra], -1)


def last_answer(env):
    return env.action_manager.action


def truth(env):
    """For the critic only."""
    data, f = robot(env), follow(env)
    return torch.cat([
        data.projected_gravity_b, data.root_link_ang_vel_b, data.root_link_lin_vel_b,
        10 * height(env)[:, None], data.joint_pos[:, f.ids], 0.1 * data.joint_vel[:, f.ids],
        data.qfrc_actuator[:, f.ids], standing(env)[:, None], f.finished[:, None].float(),
        f.k[:, None] / 400.0, torch.nn.functional.one_hot(f.way, 5).float(),
    ], -1)  # fmt: skip


# --- rewards


def height(env):
    return robot(env).root_link_pos_w[:, 2]


def up(env):
    return -robot(env).projected_gravity_b[:, 2]


def standing(env):
    return ((up(env) > UPRIGHT) & (height(env) > LOW)).float()


def upright(env):
    """0 on its back, 1 upright."""
    return (1 + up(env)) / 2


def stood(env):
    """Standing once the motion is over. What all of this is for."""
    return standing(env) * follow(env).finished


def on_track(env, std: float):
    """The joints do what the slow motion does."""
    f = follow(env)
    off = (robot(env).joint_pos[:, f.ids] - f.motion()).square().mean(-1)
    return torch.exp(-off / std**2)


def correction(env):
    return follow(env).extra.square().sum(-1)


def tumbling(env):
    return robot(env).root_link_ang_vel_b.square().sum(-1)


def joint_speed(env):
    return robot(env).joint_vel[:, joints(env)].square().sum(-1)


def torque(env):
    return robot(env).qfrc_actuator[:, joints(env)].square().sum(-1)


def answer_rate(env):
    m = env.action_manager
    return (m.action - m.prev_action).square().sum(-1)


# --- the start


class lie_down(ManagerTermBase):
    """Put the dog on the floor the way one of the bank's falls ended (motion/bank.py)."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.bank = torch.tensor(np.load(BANK)["states"], device=env.device)

    def __call__(self, env, env_ids):
        pick = self.bank[torch.randint(len(self.bank), (len(env_ids),), device=env.device)]
        dog, f = env.scene["robot"], follow(env)
        state = torch.zeros(len(env_ids), 13, device=env.device)
        state[:, :7] = pick[:, :7]
        a = torch.pi * torch.rand(len(env_ids), device=env.device)  # any heading
        turn = torch.zeros(len(env_ids), 4, device=env.device)
        turn[:, 0], turn[:, 3] = torch.cos(a), torch.sin(a)
        state[:, 3:7] = product(turn, pick[:, 3:7])
        state[:, :3] = rotate(turn, pick[:, :3]) + env.scene.env_origins[env_ids]
        state[:, 2] += 0.002
        dog.write_root_state_to_sim(state, env_ids=env_ids)
        q = pick[:, 7:]
        dog.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=f.ids, env_ids=env_ids)
        f.begin(env_ids, q)


def product(a, b):
    """Of two unit quaternions (w, x, y, z)."""
    w = a[:, :1] * b[:, :1] - (a[:, 1:] * b[:, 1:]).sum(-1, keepdim=True)
    v = a[:, :1] * b[:, 1:] + b[:, :1] * a[:, 1:] + torch.cross(a[:, 1:], b[:, 1:], dim=-1)
    return torch.cat([w, v], -1)
