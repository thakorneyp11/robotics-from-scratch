"""Back-compat shim: the Open Duck port moved to ducks/open_duck.py."""

from ducks.open_duck import *  # noqa: F403
from ducks.open_duck import (  # noqa: F401
    ACTION_SCALE,
    BASE_HZ,
    DOF_VEL_SCALE,
    DUCK,
    JOINTS,
    MAX_MOTOR_VELOCITY,
    OBS_DIM,
    OBS_SLICES,
    SIM_DT,
    STAGES,
    Command,
    Config,
    DuckSim,
    _nb_steps_in_period,
    cols,
    const_command,
    load_model,
    obs_slices,
    to_frame,
)
