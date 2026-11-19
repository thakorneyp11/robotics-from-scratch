"""Scaffold projects/NN-slug from projects/_template.

uv run python scripts/new_project.py 03-bike-countersteer   (or: make new P=...)
"""

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "projects" / "_template"
FILES = ("pyproject.toml", "demo.py", "README.md")


def main(name: str) -> None:
    m = re.fullmatch(r"(\d{2})-([a-z0-9]+(?:-[a-z0-9]+)*)", name)
    if not m:
        sys.exit(f"name must look like NN-some-slug (e.g. 03-bike-countersteer), got {name!r}")
    nn, slug = m.groups()
    dest = ROOT / "projects" / name
    if dest.exists():
        sys.exit(f"{dest.relative_to(ROOT)} already exists")
    shutil.copytree(TEMPLATE, dest)
    for f in FILES:
        p = dest / f
        p.write_text(p.read_text().replace("__NN__", nn).replace("__SLUG__", slug))
    print(f"created {dest.relative_to(ROOT)}/  ->  next: edit demo.py, then `make demo P={name}`")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
