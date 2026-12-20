"""What the policy sees, what it is paid for, and when an attempt is over."""

import mujoco
import numpy as np
import torch
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .plant import plant
from .trouble import rotate, unrotate

GYRO_NOISE, TILT_NOISE, JOINT_NOISE = 0.03, np.radians(0.3), np.radians(0.3)
TILT_BIAS = np.radians(1.5)
LOST_TILT = float(np.cos(np.radians(60)))
WHEEL_R = 0.022


def trouble(env):
    return env.action_manager.get_term("trouble")


def legs(env):
    if not hasattr(env, "_rfs_legs"):
        robot = env.scene["robot"]
        env._rfs_legs = robot.find_joints(list(plant.LEG_JOINTS), preserve_order=True)[0]
    return env._rfs_legs


def in_board(env, points_w):
    """World points (n, k, 3) in the board's frame, z above its surface."""
    plate = env.scene["board"].data
    pos, quat = plate.body_link_pos_w[:, -1], plate.body_link_quat_w[:, -1]
    p = unrotate(quat[:, None].expand(-1, points_w.shape[1], -1), points_w - pos[:, None])
    return p - p.new_tensor([0, 0, plant.BOARD_PIVOT])


# --- observations


class readings(ManagerTermBase):
    """Gravity's direction, turn rate and leg angles: 18 numbers, as the real dog reports them
    (noisy, and tilt and joint zeros a little off). The delay is mjlab's, the same for all 18."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.bias = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.bias[ids] = TILT_BIAS * (2 * torch.rand_like(self.bias[ids]) - 1)

    def __call__(self, env):
        data = env.scene["robot"].data
        g = data.projected_gravity_b
        lean = torch.zeros_like(g)
        lean[:, :2] = self.bias + TILT_NOISE * torch.randn_like(self.bias)
        g = g + torch.cross(lean, g, dim=-1)
        gyro = data.root_link_ang_vel_b
        q = data.joint_pos_biased[:, legs(env)]
        return torch.cat([
            g / g.norm(dim=-1, keepdim=True),
            gyro + GYRO_NOISE * torch.randn_like(gyro),
            q + JOINT_NOISE * torch.randn_like(q),
        ], -1)  # fmt: skip


def last_action(env):
    return env.action_manager.action


def truth(env):
    """For the critic only: what the dog cannot feel."""
    robot, term = env.scene["robot"].data, trouble(env)
    plate = env.scene["board"].data
    base = in_board(env, robot.root_link_pos_w[:, None])[:, 0]
    up = torch.zeros_like(base)
    up[:, 2] = 1.0
    wheels = robot.geom_pos_w[:, wheel_ids(env)]
    return torch.cat([
        robot.projected_gravity_b, robot.root_link_ang_vel_b, robot.root_link_lin_vel_b,
        robot.joint_pos[:, legs(env)], 0.1 * robot.joint_vel[:, legs(env)],
        10 * base, plate.joint_pos, plate.joint_vel,
        unrotate(robot.root_link_quat_w, rotate(plate.body_link_quat_w[:, -1], up)),
        10 * (in_board(env, wheels)[..., 2] - WHEEL_R),
        0.1 * term.force, term.level[:, None], term.on_board[:, None].float(),
        (term.t / 10.0)[:, None],
    ], -1)  # fmt: skip


# --- rewards


def level(env, std: float):
    return torch.exp(-env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(-1) / std**2)


def home(env, std: float):
    """Near the middle of the board, the only place where every lean is survivable."""
    p = in_board(env, env.scene["robot"].data.root_link_pos_w[:, None])[:, 0, :2]
    return torch.exp(-p.square().sum(-1) / std**2)


def turning(env):
    return env.scene["robot"].data.root_link_ang_vel_b.square().sum(-1)


def posture(env):
    robot = env.scene["robot"].data
    return (robot.joint_pos - robot.default_joint_pos)[:, legs(env)].square().sum(-1)


def joint_speed(env):
    return env.scene["robot"].data.joint_vel[:, legs(env)].square().sum(-1)


def torque(env):
    return env.scene["robot"].data.qfrc_actuator[:, legs(env)].square().sum(-1)


def action_rate(env):
    m = env.action_manager
    return (m.action - m.prev_action).square().sum(-1)


def feet_in_air(env):
    """Wheels more than 4 mm off the board: stepping is allowed, but not for free."""
    z = in_board(env, env.scene["robot"].data.geom_pos_w[:, wheel_ids(env)])[..., 2] - WHEEL_R
    return (z > 0.004).float().sum(-1)


def low_knees(env, margin: float):
    """0 to 1 as the lowest part that is not a wheel comes closer to the board than ``margin``.
    Standing, that part (a calf) has only 11 mm to spare."""
    return (1 - env._rfs_lowest / margin).clamp(0, 1)


# --- the end


def wheel_ids(env):
    if not hasattr(env, "_rfs_wheels"):
        env._rfs_wheels = env.scene["robot"].find_geoms(list(plant.WHEELS), preserve_order=True)[0]
    return env._rfs_wheels


def tipped(env):
    return env.scene["robot"].data.projected_gravity_b[:, 2] > -LOST_TILT


def left_board(env):
    """A wheel past the edge the test's board has (the training board is larger, as a floor)."""
    p = in_board(env, env.scene["robot"].data.geom_pos_w[:, wheel_ids(env)])[..., :2].abs()
    off = p.amax((1, 2))
    return torch.where(trouble(env).on_board, off > plant.BOARD_HALF - 0.005, off > 1.2)


class body_touched(ManagerTermBase):
    """Any part but a wheel at the surface. The GPU scene only simulates wheel contacts (the other
    parts are meshes, slow to collide), so this checks the outermost points of each mesh."""

    def __init__(self, cfg, env):
        super().__init__(env)
        bodies, points = outline()
        robot = env.scene["robot"]
        ids = {b: robot.find_bodies(b)[0][0] for b in set(bodies)}
        self.bodies = torch.tensor([ids[b] for b in bodies], device=env.device)
        self.points = torch.tensor(points, dtype=torch.float, device=env.device)

    def __call__(self, env):
        data = env.scene["robot"].data
        pos, quat = data.body_link_pos_w[:, self.bodies], data.body_link_quat_w[:, self.bodies]
        p = pos + rotate(quat, self.points.expand(env.num_envs, -1, -1))
        env._rfs_lowest = in_board(env, p)[..., 2].amin(1)
        return env._rfs_lowest < 0.0


def outline():
    """Outermost points of the trunk's and legs' collision meshes: (body of each, positions)."""
    m = plant.dog_spec().compile()
    way = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3), -1).reshape(-1, 3)
    way = way[np.abs(way).sum(1) > 0]
    bodies, points = [], []
    for g in range(m.ngeom):
        name = m.geom(g).name
        if not (m.geom_contype[g] and name.startswith(("base", *plant.LEGS))):
            continue
        if name in plant.WHEELS:
            continue
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[g])
        v = v @ rot.reshape(3, 3).T + m.geom_pos[g]
        far = v[np.unique((v @ way.T).argmax(0))]
        bodies += [m.body(m.geom_bodyid[g]).name] * len(far)
        points.append(far)
    return bodies, np.concatenate(points)


# --- what differs from dog to dog


@requires_model_fields(
    "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "jnt_actfrcrange"
)
def servos(env, env_ids, stiffness: tuple, torque: tuple, each: float):
    """How strong this dog's leg servos are. All twelve share one draw (a whole dog can be weak),
    with a little of its own for each: mjlab's pd_gains draws every servo alone, so a dog with
    twelve weak ones would almost never come up."""
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.long()
    own = torch.tensor(robot.find_actuators(list(plant.LEG_JOINTS), preserve_order=True)[0])
    ctrl = robot.indexing.ctrl_ids[own.to(env.device)].long()
    joint = robot.indexing.joint_ids[torch.tensor(legs(env), device=env.device)].long()

    def draw(low, high):
        u = low + (high - low) * torch.rand(len(ids), 1, device=env.device)
        return u * (1 + each * (2 * torch.rand(len(ids), 12, device=env.device) - 1))

    model, default, at = env.sim.model, env.sim.get_default_field, ids[:, None]
    k, t = draw(*stiffness), draw(*torque)
    model.actuator_gainprm[at, ctrl, 0] = default("actuator_gainprm")[ctrl, 0] * k
    model.actuator_biasprm[at, ctrl, 1] = default("actuator_biasprm")[ctrl, 1] * k
    for side in (0, 1):
        model.actuator_forcerange[at, ctrl, side] = default("actuator_forcerange")[ctrl, side] * t
        model.jnt_actfrcrange[at, joint, side] = default("jnt_actfrcrange")[joint, side] * t


@requires_model_fields("geom_solref", "geom_solimp")
def ground(env, env_ids, soft_share: float, asset_cfg: SceneEntityCfg):
    """Some worlds have soft ground, anywhere between firm and the test's foam."""
    robot = env.scene["robot"]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    geoms = robot.indexing.geom_ids[torch.tensor(wheel_ids(env), device=env.device)]
    u = torch.rand(len(ids), 1, 1, device=env.device)
    u = u * (torch.rand_like(u) < soft_share)
    for name, firm, soft in zip(
        ("geom_solref", "geom_solimp"), plant.FIRM, plant.SOFT, strict=True
    ):
        field = getattr(env.sim.model, name)
        a, b = (torch.tensor(x, dtype=torch.float, device=env.device) for x in (firm, soft))
        field[ids[:, None].long(), geoms[None].long()] = a + u * (b - a)
