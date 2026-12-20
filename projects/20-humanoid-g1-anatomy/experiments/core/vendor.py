"""Fetch the outside sources this project uses into vendor/, pinned to a commit (stdlib only).

    uv run --no-sync python -m experiments.core.vendor                    list them
    uv run --no-sync python -m experiments.core.vendor unitree_sdk2       fetch some
    uv run --no-sync python -m experiments.core.vendor --all              fetch everything

The demo needs only mujoco_menagerie (the robot model) and fetches it by itself. The others are
to read, at the versions the README and the notes cite.
"""

import argparse
import subprocess
from dataclasses import dataclass

from .paths import VENDOR


@dataclass(frozen=True)
class Repo:
    owner: str
    sha: str
    folders: tuple[str, ...]  # folders to check out; () = the whole repo
    licence: str


UNITREE = "unitreerobotics"
SOURCES = {
    "mujoco_menagerie": Repo(
        "google-deepmind",
        "c78175e250ba36b0c131b8886bdce64eb77bb22a",
        ("unitree_g1",),
        "BSD-3-Clause",  # the G1's folder; the repo has one licence per robot
    ),
    "unitree_ros": Repo(
        UNITREE,
        "37e8cf528f1e2bded0cd615b63b7b66b6881b3cc",
        ("robots/g1_description",),
        "BSD-3-Clause",
    ),
    "unitree_mujoco": Repo(
        UNITREE,
        "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d",
        ("unitree_robots/g1", "simulate", "simulate_python"),
        "BSD-3-Clause",
    ),
    "unitree_sdk2": Repo(
        UNITREE,
        "b7fec6020eb93d4c059a6edf19905e12a75a8d3d",
        ("example/g1", "include"),
        "BSD-3-Clause",
    ),
    "unitree_sdk2_python": Repo(
        UNITREE, "814556d15970dd2ecf1c9984e845ca02ab07e206", (), "BSD-3-Clause"
    ),
    "unitree_rl_lab": Repo(UNITREE, "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3", (), "Apache-2.0"),
    "unitree_rl_gym": Repo(
        UNITREE,
        "276801e46c5d433564f24658bac64f254b7d2d4b",
        ("deploy", "legged_gym/envs/g1"),
        "BSD-3-Clause",
    ),
    "mjlab": Repo("mujocolab", "447b0edb93844cc6ea25ff1a0aab8dd8ee173730", ("src",), "Apache-2.0"),
}


def _git(*args: str, cwd=None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def present(name: str) -> bool:
    """Is this source in vendor/ at its pinned commit?"""
    if not (VENDOR / name / ".git").exists():
        return False
    try:
        return _git("rev-parse", "HEAD", cwd=VENDOR / name) == SOURCES[name].sha
    except subprocess.CalledProcessError:
        return False  # an interrupted first fetch: no HEAD yet


def fetch(*names: str) -> None:
    for name in names:
        if present(name):
            continue
        print(f"fetching {name} ...", flush=True)
        repo, dest = SOURCES[name], VENDOR / name
        if not (dest / ".git").exists():
            dest.mkdir(parents=True, exist_ok=True)
            _git("init", "-q", cwd=dest)
            url = f"https://github.com/{repo.owner}/{name}.git"
            _git("remote", "add", "origin", url, cwd=dest)
        if repo.folders:
            _git("sparse-checkout", "set", "--cone", *repo.folders, cwd=dest)
        _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", repo.sha, cwd=dest)
        _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", help="what to fetch (nothing: only list)")
    p.add_argument("--all", action="store_true", help="everything")
    args = p.parse_args()
    if unknown := set(args.names) - set(SOURCES):
        p.error(f"unknown: {', '.join(sorted(unknown))}. One of: {', '.join(SOURCES)}")
    fetch(*(SOURCES if args.all else args.names))
    for name, repo in SOURCES.items():
        have = "fetched" if present(name) else "-"
        print(f"{name:20s} {have:8s} {repo.licence:13s} {repo.owner}@{repo.sha[:7]}")
