"""rfs_sprint_tasks tests run in microduck_rl's venv only (like 02's rfs_duck_tasks tests):

  cd projects/01-duck-brain/vendor/microduck_rl
  .venv/bin/python -m pytest ../../../03-duck-sprint-jump/rfs_sprint_tasks/tests -q

They sit outside the workspace's `testpaths`, and skip cleanly where mjlab is not installed.
"""

import pytest

pytest.importorskip("mjlab")
pytest.importorskip("mjlab_microduck")
