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

# phase 2b: one foot (stage A stand, stage B jump + one-foot landing), both current limits
from rfs_duck_tasks.tasks import onefoot_env_cfg as _of  # noqa: E402

for _task, _amps, _make, _rl in (
    (_of.STAND_TASK_ID, MAX_CURRENT_A, _of.make_onefoot_stand_env_cfg, _of.OneFootStandRlCfg),
    (_of.STAND_TASK_ID_1A75, BAM_DEFAULT_CURRENT_A, _of.make_onefoot_stand_env_cfg,
     _of.OneFootStandRlCfg),
    (_of.JUMP_TASK_ID, MAX_CURRENT_A, _of.make_jump_onefoot_env_cfg, _of.JumpOneFootRlCfg),
    (_of.JUMP_TASK_ID_1A75, BAM_DEFAULT_CURRENT_A, _of.make_jump_onefoot_env_cfg,
     _of.JumpOneFootRlCfg),
):  # fmt: skip
    register_mjlab_task(
        task_id=_task,
        env_cfg=_make(max_current=_amps),
        play_env_cfg=_make(play=True, max_current=_amps),
        rl_cfg=_rl,
        runner_cls=MicroduckOnPolicyRunner,
    )

# phase 2c: gap jump, both current limits
from rfs_duck_tasks.tasks import jump_gap_env_cfg as _gap  # noqa: E402

for _task, _amps in ((_gap.TASK_ID, MAX_CURRENT_A), (_gap.TASK_ID_1A75, BAM_DEFAULT_CURRENT_A)):
    register_mjlab_task(
        task_id=_task,
        env_cfg=_gap.make_jump_gap_env_cfg(max_current=_amps),
        play_env_cfg=_gap.make_jump_gap_env_cfg(play=True, max_current=_amps),
        rl_cfg=_gap.JumpGapRlCfg,
        runner_cls=MicroduckOnPolicyRunner,
    )
