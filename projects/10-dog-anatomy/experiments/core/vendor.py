"""Fetch Luwu's sources into vendor/ at pinned commits (idempotent, stdlib only).

    uv run --no-sync python -m experiments.core.vendor          the robot model (the sim needs it)
    uv run --no-sync python -m experiments.core.vendor --all    + firmware, CM5 software, RL tasks

Only the first is ever loaded by our code; the others are there to read, at the commits this
project's notes cite. vendor/ is gitignored and nothing from it is committed:
luwu_description has no licence file (the other three are Apache-2.0).
"""

import argparse
import subprocess

from .paths import VENDOR

ORG = "https://github.com/LuwuDynamics"
# repo: (commit, folders to check out; () = the whole repo)
MODEL = {
    "luwu_description": ("dd5a12de1b551464c763c84fc306d6113a1af6c8", ("mini2sw_description",)),
}
SOURCES = {
    "xgodog_firmware": ("546eae5b721ff25ff6bfe4f68d6c02ad1b3c6d81", ()),
    "luwu_os": ("dc8f7850624f9f181179b6593c8f563598d25129", ("apps", "launcher", "libs")),
    "luwu_mjlab": ("a4f2c08f6de2dbe3d750b2f78ebcde5c90215372", ("src",)),
}
MJCF = VENDOR / "luwu_description" / "mini2sw_description" / "mjcf" / "mini2sw.xml"


def _git(*args: str, cwd=None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def fetch(repos: dict = MODEL, verbose: bool = True) -> None:
    for name, (sha, folders) in repos.items():
        dest = VENDOR / name
        if (dest / ".git").exists():
            try:
                if _git("rev-parse", "HEAD", cwd=dest) == sha:
                    continue
            except subprocess.CalledProcessError:
                pass  # an interrupted first fetch: no HEAD yet, so carry on below
        else:
            dest.mkdir(parents=True, exist_ok=True)
            _git("init", "-q", cwd=dest)
            _git("remote", "add", "origin", f"{ORG}/{name}.git", cwd=dest)
        if verbose:
            print(f"fetching {name} @ {sha[:7]} ...", flush=True)
        if folders:
            _git("sparse-checkout", "set", *folders, cwd=dest)
        _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", sha, cwd=dest)
        _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--all", action="store_true", help="also the sources we only read")
    repos = {**MODEL, **SOURCES} if p.parse_args().all else MODEL
    fetch(repos)
    for name, (sha, _) in repos.items():
        print(f"{name:18s} {sha}")
