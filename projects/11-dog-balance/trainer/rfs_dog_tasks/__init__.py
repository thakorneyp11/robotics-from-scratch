"""Registers 11's training task with mjlab (found through the ``mjlab.tasks`` entry point)."""

from mjlab.tasks.registry import register_mjlab_task

from .balance import ppo_cfg, scene_cfg

register_mjlab_task(
    task_id="Rfs-Balance-Mini2SW",
    env_cfg=scene_cfg(),
    play_env_cfg=scene_cfg(num_envs=64),
    rl_cfg=ppo_cfg(),
)
