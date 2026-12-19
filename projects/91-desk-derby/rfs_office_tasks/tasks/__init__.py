"""mjlab task registrations of rfs_office_tasks (entry point group `mjlab.tasks`): one race
task per racer, Rfs-Race-<Racer> (race_env_cfg.TASKS)."""

from mjlab.tasks.registry import register_mjlab_task

from rfs_office_tasks.tasks import race_env_cfg as _r

for _task, _name in _r.TASKS.items():
    register_mjlab_task(
        task_id=_task,
        env_cfg=_r.make_race_env_cfg(_name),
        play_env_cfg=_r.make_race_env_cfg(_name, play=True),
        rl_cfg=_r.make_rl_cfg(_name),
    )
