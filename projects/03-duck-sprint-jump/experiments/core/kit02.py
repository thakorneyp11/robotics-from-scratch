"""02's film kit (the installed rfs-02-duck-jump modules `media`, `story`, `skills`), imported
from inside 03's folder.

03's own `media/` output folder would otherwise win the import: Python's path finder returns a
plain directory on sys.path as a namespace package before the editable install's finder (which
sits after it on sys.meta_path) is asked. So 02's `media` is imported with this folder taken off
sys.path for that one import; `story` and `skills` then find it in sys.modules.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _here(p: str) -> bool:
    try:
        return Path(p or ".").resolve() == HERE
    except OSError:
        return False


_saved = [p for p in sys.path if _here(p)]
for _p in _saved:
    sys.path.remove(_p)
_shadow = sys.modules.get("media")
if _shadow is not None and getattr(_shadow, "__file__", None) is None:
    del sys.modules["media"]  # 03's media/ folder, imported as a namespace package
try:
    import media  # noqa: E402
finally:
    sys.path[:0] = _saved

import skills  # noqa: E402
import story  # noqa: E402

assert Path(media.__file__).parent.name == "02-duck-jump", media.__file__
__all__ = ["media", "skills", "story"]
