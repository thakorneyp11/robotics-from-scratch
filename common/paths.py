"""Where project outputs go.

Every project's demo.py writes into ``projects/NN-name/media/``:
``hero.gif`` (6-15 s loop), ``long.mp4`` (30-60 s cut) and ``chart.png``.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECTS_DIR = REPO_ROOT / "projects"

REQUIRED_MEDIA = ("hero.gif", "long.mp4", "chart.png")


def project_dir(file: str | Path) -> Path:
    """The project folder containing ``file`` (pass ``__file__`` from demo.py)."""
    p = Path(file).resolve()
    for parent in [p, *p.parents]:
        if parent.parent == PROJECTS_DIR:
            return parent
    raise ValueError(f"{file} is not inside {PROJECTS_DIR}")


def project_number(file: str | Path) -> str:
    """'NN' from a folder named 'NN-slug'."""
    return project_dir(file).name.split("-", 1)[0]


def media_dir(file: str | Path) -> Path:
    """``projects/NN-name/media/``, created if missing."""
    d = project_dir(file) / "media"
    d.mkdir(parents=True, exist_ok=True)
    return d
