"""mjlab task registrations of rfs_duck_tasks (entry point group `mjlab.tasks`).

microduck_rl's tasks import first: its module applies the mdp.py patches (NaN-safe rewards,
passive-joint export filter, MICRODUCK_WARM_START) and the `--init-checkpoint` hook, which our
tasks rely on exactly as the vendor's do.
"""

import mjlab_microduck.tasks  # noqa: F401  (patches + MicroduckOnPolicyRunner, see above)
from mjlab.tasks.registry import register_mjlab_task
from mjlab_microduck.tasks import MicroduckOnPolicyRunner

from rfs_duck_tasks.robot import BAM_DEFAULT_CURRENT_A, MAX_CURRENT_A
from rfs_duck_tasks.tasks.jump_high_env_cfg import TASK_ID as JUMP_HIGH
from rfs_duck_tasks.tasks.jump_high_env_cfg import TASK_ID_1A75 as JUMP_HIGH_1A75
from rfs_duck_tasks.tasks.jump_high_env_cfg import JumpHighRlCfg, make_jump_high_env_cfg

for _task, _amps in ((JUMP_HIGH, MAX_CURRENT_A), (JUMP_HIGH_1A75, BAM_DEFAULT_CURRENT_A)):
    register_mjlab_task(
        task_id=_task,
        env_cfg=make_jump_high_env_cfg(max_current=_amps),
        play_env_cfg=make_jump_high_env_cfg(play=True, max_current=_amps),
        rl_cfg=JumpHighRlCfg,
        runner_cls=MicroduckOnPolicyRunner,
    )
