"""The action: the slow motion, plus what the network adds to it.

Each world plays what the hand-written get-up would play (fold, feel how it lies, the plan for it).
The network's 15 answers move the servo targets away from it, by at most ``REACH``. What it adds
goes a share ``GENTLE`` of the way to what it asks for with each command, at most ``SLEW``, so it
can correct the motion but not make it flicker (the first run had only ``SLEW``, and did).
experiments/control/policy.py does the same on the CPU.
"""

from dataclasses import dataclass

import numpy as np
import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .shared import STANCE, ease, plan, plant

REACH = 0.4  # rad
GENTLE = 0.08  # a quarter of a second to follow
SLEW = 0.015  # rad per 20 ms command; the slow motion itself moves at most 0.07
AHEAD = 15  # commands: how far ahead the network sees the motion
SETTLED = round(plan.SETTLED_S / plan.STEP)


@dataclass(kw_only=True)
class FollowCfg(ActionTermCfg):
    entity_name: str = "robot"

    def build(self, env):
        return Follow(self, env)


class Follow(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        put = lambda x: torch.tensor(np.asarray(x), dtype=torch.float, device=dev)  # noqa: E731
        self.ids = self._entity.find_joints(list(plant.JOINTS), preserve_order=True)[0]
        ways = plan.plans(STANCE)
        self.ends = torch.tensor([len(w) for w in ways], device=dev)
        longest = int(self.ends.max())
        self.plans = put([np.r_[w, np.tile(w[-1], (longest - len(w), 1))] for w in ways])
        self.fold = put(plan.FOLD)
        spec = plant.dog_spec().compile()
        ranges = np.array([spec.actuator_ctrlrange[spec.actuator(j).id] for j in plant.JOINTS])
        self.low, self.high = put(ranges[:, 0]), put(ranges[:, 1])
        self.start = torch.zeros(n, 15, device=dev)
        self.folding = torch.ones(n, dtype=torch.long, device=dev)  # commands until folded
        self.seconds = torch.full((n, 1), plan.FOLD_S, device=dev)
        self.k = torch.zeros(n, dtype=torch.long, device=dev)
        self.way = torch.zeros(n, dtype=torch.long, device=dev)
        self.extra = torch.zeros(n, 15, device=dev)
        self.answer = torch.zeros(n, 15, device=dev)
        self.target = torch.zeros(n, 15, device=dev)

    action_dim = 15

    @property
    def raw_action(self):
        return self.answer

    def decide(self):
        """Worlds that have just finished folding: which way does the dog lie?"""
        now = self.k == self.folding + SETTLED
        if now.any():
            up = -self._entity.data.projected_gravity_b
            belly, back = up[:, 2] > 0.8, up[:, 2] < -0.7
            flipped = (up[:, 1] > 0).long()
            way = torch.where(belly, 4, torch.where(back, 2 + flipped, flipped))
            self.way = torch.where(now, way, self.way)

    def motion(self, ahead: int = 0):
        """The slow motion's command ``ahead`` commands after the next one. Until the dog has
        folded, what comes after folding is not known, so it stays at that."""
        k = self.k + ahead
        u = ((k[:, None] + 1) * plan.STEP / self.seconds).clamp(0, 1)
        folding = self.start + (0.5 - 0.5 * torch.cos(torch.pi * u)) * (self.fold - self.start)
        j = (k - self.folding - SETTLED).clamp(min=0)
        rising = self.plans[self.way, torch.minimum(j, self.ends[self.way] - 1)]
        return torch.where(self.rising[:, None], rising, folding)

    @property
    def rising(self):
        return self.k >= self.folding + SETTLED

    @property
    def finished(self):
        """The plan has reached the stance."""
        rest = round(plan.CHECK_S / plan.STEP)
        return self.k >= self.folding + SETTLED + self.ends[self.way] - rest

    def process_actions(self, actions):
        self.answer[:] = actions
        want = REACH * actions.clamp(-1, 1)
        self.extra += (GENTLE * (want - self.extra)).clamp(-SLEW, SLEW)
        self.target = (self.motion() + self.extra).clamp(self.low, self.high)
        self.k += 1

    def apply_actions(self):
        bias = self._entity.data.encoder_bias[:, self.ids]
        self._entity.set_joint_position_target(self.target - bias, joint_ids=self.ids)

    def begin(self, ids, joints):
        """These worlds start now, with their servos at ``joints``."""
        self.start[ids] = joints
        far = (self.fold - joints).abs().amax(-1, keepdim=True)
        self.seconds[ids] = (np.pi / 2 * far / ease.FASTEST).clamp(min=plan.FOLD_S)
        self.folding[ids] = torch.ceil(self.seconds[ids, 0] / plan.STEP - 1e-4).long()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for x in (self.k, self.way, self.extra, self.answer):
            x[ids] = 0
