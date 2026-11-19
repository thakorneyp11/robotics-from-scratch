"""Clone the three Open Duck repos into vendor/ at pinned commits (idempotent).

uv run python fetch_vendor.py

vendor/ is gitignored. Every number in this project was measured against these SHAs.
"""

import subprocess
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor"

# name: (url, sha). Branches at the time of pinning: Playground main, the others v2.
REPOS = {
    "Open_Duck_Playground": (
        "https://github.com/apirrone/Open_Duck_Playground",
        "b9be205ac64488c23504ca42e5ec790337adeec3",
    ),
    "Open_Duck_Mini_Runtime": (
        "https://github.com/apirrone/Open_Duck_Mini_Runtime",
        "376de65435c93486347cd601a31aa96951799896",
    ),
    "Open_Duck_Mini": (
        "https://github.com/apirrone/Open_Duck_Mini",
        "b23317a485b3cec7d8417f352478778b3475173c",
    ),
}

PLAYGROUND = VENDOR / "Open_Duck_Playground"
RUNTIME = VENDOR / "Open_Duck_Mini_Runtime"
DUCK_V2 = PLAYGROUND / "playground" / "open_duck_mini_v2"
SCENE_XML = DUCK_V2 / "xmls" / "scene_flat_terrain.xml"
POLY_PKL = DUCK_V2 / "data" / "polynomial_coefficients.pkl"
ONNX = VENDOR / "Open_Duck_Mini" / "BEST_WALK_ONNX_2.onnx"


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def head(name: str) -> str:
    return _git("rev-parse", "HEAD", cwd=VENDOR / name)


def fetch(verbose: bool = True) -> None:
    VENDOR.mkdir(exist_ok=True)
    for name, (url, sha) in REPOS.items():
        dest = VENDOR / name
        if dest.exists() and head(name) == sha:
            continue
        if not dest.exists():
            if verbose:
                print(f"cloning {name} @ {sha[:7]} ...", flush=True)
            dest.mkdir()
            _git("init", "-q", cwd=dest)
            _git("remote", "add", "origin", url, cwd=dest)
        _git("fetch", "-q", "--depth", "1", "origin", sha, cwd=dest)
        _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)
    missing = [p for p in (SCENE_XML, POLY_PKL, ONNX) if not p.exists()]
    if missing:
        sys.exit(f"vendor fetch incomplete, missing: {missing}")


if __name__ == "__main__":
    fetch()
    for name in REPOS:
        print(f"{name:24s} {head(name)}")
