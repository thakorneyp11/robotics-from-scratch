"""mjlab task registrations of rfs_sprint_tasks (entry point group `mjlab.tasks`).

microduck_rl's tasks import first (its mdp patches, MICRODUCK_WARM_START and --init-checkpoint),
then 02's rfs_duck_tasks (the 1.0 A robot and JumpHigh's cfg this package builds on).
"""

import mjlab_microduck.tasks  # noqa: F401  (patches + MicroduckOnPolicyRunner)
import rfs_duck_tasks.tasks  # noqa: F401
from mjlab.tasks.registry import register_mjlab_task
from mjlab_microduck.tasks import MicroduckOnPolicyRunner

from rfs_sprint_tasks.tasks import landroll_env_cfg as _r
from rfs_sprint_tasks.tasks import leap_env_cfg as _l
from rfs_sprint_tasks.tasks import sprint_env_cfg as _s
from rfs_sprint_tasks.tasks.warmup import CriticWarmupRunner

for _task, (_amps, _upright) in _s.TASKS.items():
    register_mjlab_task(
        task_id=_task,
        env_cfg=_s.make_sprint_env_cfg(max_current=_amps, upright=_upright),
        play_env_cfg=_s.make_sprint_env_cfg(play=True, max_current=_amps, upright=_upright),
        rl_cfg=_s.RL_CFGS[_task],
        runner_cls=MicroduckOnPolicyRunner,
    )

for _task, (_amps, _bank) in _l.TASKS.items():
    register_mjlab_task(
        task_id=_task,
        env_cfg=_l.make_leap_env_cfg(max_current=_amps, bank=_bank),
        play_env_cfg=_l.make_leap_env_cfg(play=True, max_current=_amps, bank=_bank),
        rl_cfg=_l.RL_CFGS[_task],
        runner_cls=MicroduckOnPolicyRunner,
    )

for _task, (_amps, _bank) in _l.JUMP_TASKS.items():  # reward v3: the real jump
    register_mjlab_task(
        task_id=_task,
        env_cfg=_l.make_leap_env_cfg(max_current=_amps, bank=_bank, reward="jump"),
        play_env_cfg=_l.make_leap_env_cfg(play=True, max_current=_amps, bank=_bank, reward="jump"),
        rl_cfg=_l.RL_CFGS[_task],
        runner_cls=MicroduckOnPolicyRunner,
    )

for _task, (_amps, _bank) in _l.SPOT_TASKS.items():  # E1: v3 + the take-off spot
    register_mjlab_task(
        task_id=_task,
        env_cfg=_l.make_leap_env_cfg(max_current=_amps, bank=_bank, reward="spot"),
        play_env_cfg=_l.make_leap_env_cfg(play=True, max_current=_amps, bank=_bank, reward="spot"),
        rl_cfg=_l.RL_CFGS[_task],
        runner_cls=CriticWarmupRunner,  # = MicroduckOnPolicyRunner unless RFS_CRITIC_WARMUP > 0
    )

for _task, (_amps, _bank) in {
    **_l.SPOT2_TASKS,
    **_l.SPOT2_DEMO_TASKS,
}.items():  # + DEMO 2.5 A  # E3: leapspot v2 (20-30 cm, W_SPOT2)
    _kw = dict(max_current=_amps, bank=_bank, reward="spot", w_spot=_l.W_SPOT2,
               width_range=_l.SPOT2_WIDTHS)  # fmt: skip
    register_mjlab_task(
        task_id=_task,
        env_cfg=_l.make_leap_env_cfg(**_kw),
        play_env_cfg=_l.make_leap_env_cfg(play=True, **_kw),
        rl_cfg=_l.RL_CFGS[_task],
        runner_cls=CriticWarmupRunner,  # = MicroduckOnPolicyRunner unless RFS_CRITIC_WARMUP > 0
    )

for _task, (_amps, _bank) in _r.LANDROLL_TASKS.items():  # Part 4 step 1b: roll from CPU landings
    register_mjlab_task(
        task_id=_task,
        env_cfg=_r.make_landroll_env_cfg(max_current=_amps, bank=_bank),
        play_env_cfg=_r.make_landroll_env_cfg(play=True, max_current=_amps, bank=_bank),
        rl_cfg=_r.RL_CFGS[_task],
        runner_cls=CriticWarmupRunner,  # = MicroduckOnPolicyRunner unless RFS_CRITIC_WARMUP > 0
    )

for _task, (_amps, _bank) in {
    **_r.LANDROLL2_TASKS,
    **_r.LANDROLL2_DEMO_TASKS,
}.items():  # 1b pilot 2: + the outcome term; + 1b-D: DEMO ONLY 2.5 A (sim only), the E4 bank
    _kw = dict(max_current=_amps, bank=_bank, outcome=True)
    register_mjlab_task(
        task_id=_task,
        env_cfg=_r.make_landroll_env_cfg(**_kw),
        play_env_cfg=_r.make_landroll_env_cfg(play=True, **_kw),
        rl_cfg=_r.RL_CFGS[_task],
        runner_cls=CriticWarmupRunner,  # = MicroduckOnPolicyRunner unless RFS_CRITIC_WARMUP > 0
    )

for _task, (_amps, _bank) in _r.LANDROLL3_TASKS.items():  # 1b-R: + the crawl, 6 s, 20 / 22.5 cm
    register_mjlab_task(
        task_id=_task,
        env_cfg=_r.make_landroll3_env_cfg(max_current=_amps, bank=_bank),
        play_env_cfg=_r.make_landroll3_env_cfg(play=True, max_current=_amps, bank=_bank),
        rl_cfg=_r.RL_CFGS[_task],
        runner_cls=CriticWarmupRunner,  # = MicroduckOnPolicyRunner unless RFS_CRITIC_WARMUP > 0
    )

for _task, (_amps, _bank) in _l.SQUARE_TASKS.items():  # Part 4 step 1a: E3 + land square
    _kw = dict(max_current=_amps, bank=_bank, reward="spot", w_spot=_l.W_SPOT2,
               width_range=_l.SPOT2_WIDTHS, square=True)  # fmt: skip
    register_mjlab_task(
        task_id=_task,
        env_cfg=_l.make_leap_env_cfg(**_kw),
        play_env_cfg=_l.make_leap_env_cfg(play=True, **_kw),
        rl_cfg=_l.RL_CFGS[_task],
        runner_cls=CriticWarmupRunner,  # = MicroduckOnPolicyRunner unless RFS_CRITIC_WARMUP > 0
    )
