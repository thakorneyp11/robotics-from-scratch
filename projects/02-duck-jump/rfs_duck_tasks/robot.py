"""Microduck robot cfgs whose BAM servos obey the real firmware's 1.0 A current limit.

mjlab training in microduck_rl runs BAM's XL330 model at its class default, `max_current=1.75`
(`bam/dynamixel/actuator.py`), but the real robot's firmware limits each servo to 1.0 A
(`microduck/duck-control/src/model.rs`). `BamActuatorCfg` has no `max_current` field, so the
limit is set on the underlying BAM actuator right after it is built. BAM reads it on every
call of `VoltageControlledActuator.compute_control`: the PWM duty is clamped so that
|(duty * vin - kt * dq) / R| <= max_current, then to +/-max_pwm.

This touches a private BAM attribute (`BamActuator._bam_model.actuator.max_current`), so
`tests/test_built_env.py` reads the limit back out of the actuators of a built env.

The cfgs below are the vendor's, with only the actuator swapped, so everything else
(model, HOME frame, collisions, soft limits, kp_fw, voltage DR, delays) stays in sync with
microduck_rl.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from mjlab.entity import EntityCfg
from mjlab_microduck.actuator.friction_dr_bam import (
    BacklashEncoderBamActuator,
    BacklashEncoderBamActuatorCfg,
    FrictionDRBamActuator,
    FrictionDRBamActuatorCfg,
)
from mjlab_microduck.robot import microduck_constants as mc

MAX_CURRENT_A = 1.0  # A per servo, the real Microduck firmware limit


class _CurrentLimit:
    """Mixin: after the BAM model is loaded, set its firmware current limit."""

    def __init__(self, cfg, entity, target_ids, target_names) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        act = self._bam_model.actuator
        if not hasattr(act, "max_current"):
            raise AttributeError(
                f"{type(act).__name__} has no max_current: BAM internals changed, "
                "the current limit cannot be applied"
            )
        act.max_current = float(cfg.max_current)

    @property
    def max_current(self) -> float:
        return self._bam_model.actuator.max_current


class CurrentLimitedBamActuator(_CurrentLimit, FrictionDRBamActuator):
    """FrictionDRBamActuator at `cfg.max_current` A."""


class CurrentLimitedBacklashBamActuator(_CurrentLimit, BacklashEncoderBamActuator):
    """BacklashEncoderBamActuator (PD reads the encoder through the backlash) at
    `cfg.max_current` A."""


@dataclass(kw_only=True)
class CurrentLimitedBamActuatorCfg(FrictionDRBamActuatorCfg):
    max_current: float = MAX_CURRENT_A

    def build(self, entity, target_ids, target_names) -> CurrentLimitedBamActuator:
        return CurrentLimitedBamActuator(self, entity, target_ids, target_names)


@dataclass(kw_only=True)
class CurrentLimitedBacklashBamActuatorCfg(BacklashEncoderBamActuatorCfg):
    max_current: float = MAX_CURRENT_A

    def build(self, entity, target_ids, target_names) -> CurrentLimitedBacklashBamActuator:
        return CurrentLimitedBacklashBamActuator(self, entity, target_ids, target_names)


def with_actuator(robot: EntityCfg, actuator_cfg) -> EntityCfg:
    """A copy of `robot` whose only actuator group is `actuator_cfg`."""
    art = dataclasses.replace(robot.articulation, actuators=(actuator_cfg,))
    return dataclasses.replace(robot, articulation=art)


BAM_DEFAULT_CURRENT_A = 1.75  # BAM XL330 class default = what microduck_rl trains with


def backlash_robot_cfg(max_current: float = MAX_CURRENT_A) -> EntityCfg:
    """groundcontact + backlash model (the vendor's Roulade/StandUp robot with backlash), its
    BAM servos limited to `max_current` A (set explicitly, also at the BAM default, so a test
    can read the value back)."""
    return with_actuator(
        mc.MICRODUCK_BACKLASH_ROBOT_CFG,
        CurrentLimitedBacklashBamActuatorCfg(**mc._BAM_ACTUATOR_KWARGS, max_current=max_current),
    )


# groundcontact model (the vendor's StandUp/Roulade robot), plain and with backlash
STANDUP_1A_ROBOT_CFG = with_actuator(
    mc.MICRODUCK_STANDUP_ROBOT_CFG, CurrentLimitedBamActuatorCfg(**mc._BAM_ACTUATOR_KWARGS)
)
BACKLASH_1A_ROBOT_CFG = backlash_robot_cfg(MAX_CURRENT_A)
BACKLASH_1A75_ROBOT_CFG = backlash_robot_cfg(BAM_DEFAULT_CURRENT_A)
