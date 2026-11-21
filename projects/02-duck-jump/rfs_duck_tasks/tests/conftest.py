"""rfs_duck_tasks tests run in microduck_rl's venv only:

  cd projects/01-duck-brain/vendor/microduck_rl
  uv run --no-sync --with pytest python -m pytest ../../../02-duck-jump/rfs_duck_tasks/tests -q

They sit outside the workspace's `testpaths`, and skip cleanly where mjlab is not installed.
"""

import pytest

pytest.importorskip("mjlab")
pytest.importorskip("mjlab_microduck")
