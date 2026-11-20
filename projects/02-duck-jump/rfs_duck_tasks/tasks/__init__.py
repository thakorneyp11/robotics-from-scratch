"""mjlab task registrations of rfs_duck_tasks (entry point group `mjlab.tasks`).

microduck_rl's tasks import first: its module applies the mdp.py patches (NaN-safe rewards,
passive-joint export filter, MICRODUCK_WARM_START) and the `--init-checkpoint` hook, which our
tasks rely on exactly as the vendor's do.
"""

import mjlab_microduck.tasks  # noqa: F401  (patches + MicroduckOnPolicyRunner, see above)
from mjlab.tasks.registry import register_mjlab_task
from mjlab_microduck.tasks import MicroduckOnPolicyRunner

from rfs_duck_tasks.tasks.jump_high_env_cfg import TASK_ID as JUMP_HIGH
from rfs_duck_tasks.tasks.jump_high_env_cfg import JumpHighRlCfg, make_jump_high_env_cfg

register_mjlab_task(
    task_id=JUMP_HIGH,
    env_cfg=make_jump_high_env_cfg(),
    play_env_cfg=make_jump_high_env_cfg(play=True),
    rl_cfg=JumpHighRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
