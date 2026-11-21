"""rfs_duck_tasks: our mjlab tasks for Pollen Robotics' Microduck (project 02 · duck-jump).

Lives in microduck_rl's venv only (it imports mjlab, torch and mjlab_microduck), installed there
editable with --no-deps; the rfs workspace never imports it.

`import mjlab` comes first: it runs mjlab's entry-point loader, which imports
mjlab_microduck.tasks before anything here touches mjlab_microduck.robot (importing that module
first is a circular import inside microduck_rl).
"""

import mjlab  # noqa: F401
