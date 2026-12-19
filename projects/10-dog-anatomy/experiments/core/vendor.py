"""Fetch the outside sources this project cites into vendor/, pinned (idempotent, stdlib only).

    uv run --no-sync python -m experiments.core.vendor                 list them
    uv run --no-sync python -m experiments.core.vendor luwu_os cad     fetch some
    uv run --no-sync python -m experiments.core.vendor --all           fetch everything

Nothing here is needed to run our code: the robot model is committed in assets/xgo_mini2sw/.
These are to read, at the versions REFERENCES.md and the notes cite. vendor/ is gitignored,
because several of them carry no licence. A repo is checked out at a commit, a file is kept only
if its sha256 matches.
"""

import argparse
import hashlib
import subprocess
import urllib.request
from dataclasses import dataclass

from .paths import VENDOR


@dataclass(frozen=True)
class Repo:
    owner: str
    sha: str
    folders: tuple[str, ...]  # folders to check out; () = the whole repo
    licence: str

    def url(self, name: str) -> str:
        return f"https://github.com/{self.owner}/{name}"


@dataclass(frozen=True)
class Files:
    base: str
    sha256: dict[str, str]  # path under base -> checksum
    licence: str

    def url(self, name: str) -> str:
        return self.base.split("/resolve/")[0]


LUWU = "LuwuDynamics"
SOURCES: dict[str, Repo | Files] = {
    "xgodog_firmware": Repo(LUWU, "546eae5b721ff25ff6bfe4f68d6c02ad1b3c6d81", (), "Apache-2.0"),
    "luwu_mjlab": Repo(
        LUWU,
        "a4f2c08f6de2dbe3d750b2f78ebcde5c90215372",
        ("doc", "scripts", "src/tasks", "src/assets/robots/mini2sw/xmls"),
        "Apache-2.0",
    ),
    "luwu_os": Repo(
        LUWU,
        "dc8f7850624f9f181179b6593c8f563598d25129",
        ("apps", "launcher", "libs"),
        "Apache-2.0",
    ),
    "luwu_description": Repo(  # also has the mini2S, lite3 and Luwu's other robots
        LUWU, "dd5a12de1b551464c763c84fc306d6113a1af6c8", ("mini2sw_description",), "none"
    ),
    "xgo_doglib": Repo(LUWU, "cf72514273dc703284d3c47e46c67ce238caae11", ("xgolib",), "none"),
    "luwu-ros": Repo(LUWU, "7b8ffd022d66cc0e1f2d96b0b48ce9d526dd471b", (), "MIT"),
    "xgobd_rl": Repo(LUWU, "433e39f12a900783e6466e80f65ee3b385a03d17", (), "Apache-2.0"),
    "luwu_xgo_rl": Repo("lidongyao95", "875e2c684b412f2ff544e04c0b84aa517dc156d5", (), "none"),
    "luwu_xgo_nav": Repo(
        "lidongyao95", "ab10e954fda10f659dcdb8697aece035de615436", ("docs/reports", "src"), "none"
    ),
    "policies": Files(
        "https://huggingface.co/robomotic/XGO/resolve/1646bc65ed37feff3698a43524a65cb3cd5b6981",
        {
            "README.md": "02c04a987942d3500974a29a3d4b520b393b6d9f918026368547cd18981accca",
            "mini2sw_walk/policy.onnx": (
                "3a56a3254e991854794ff837edc7ae933804e97a437ee1db44bf1d1d138397f5"
            ),
            "mini2sw_walk/params/env.yaml": (
                "343c99872a732ebe018f64ac3caff60ad742e49b285924037d53b7fa3d6ce3ec"
            ),
            "mini2sw_walk/params/agent.yaml": (
                "d70df3e50e1bfb898fc408e106937593c41f84e81833f9a5446f651c3f658a50"
            ),
            "mini2sw_turn/policy.onnx": (
                "1e3e190473d8be83fb21ca58f16c6be445627d9969759c3d597b7338cfb6b917"
            ),
            "mini2sw_turn/params/env.yaml": (
                "62be7273f8201934d3a3220683a72326475de70ad89fa86a29a6edf7ae8a838e"
            ),
            "mini2sw_turn/params/agent.yaml": (
                "1eadc37f3c613743630746fe2c843d439c03c17c5c1c0bb59e7013878a74bc2e"
            ),
        },
        "Apache-2.0",
    ),
    "schematic": Files(
        "https://downloads.xgorobot.com/hardware/xgo-mini2s",
        {
            "XGO-mini2S_DriverBoard_Schematic_v2026.09.18.pdf": (
                "02e9040b8434ac0b66ea865fcf277f61a8281372e7eb321a7e4d294696dcead7"
            )
        },
        "none",
    ),
    "cad": Files(  # 173 MB
        "https://downloads.xgorobot.com/cad/xgo-mini2sw",
        {
            "XGO-mini2SW_Assembly_v2026.09.18.step": (
                "8e41a9541a3f8e93d70aa66001880c6ee05e003e1def3907e2369b5c2cfc3619"
            )
        },
        "none",
    ),
}


def _git(*args: str, cwd=None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _fetch_repo(name: str, repo: Repo) -> None:
    dest = VENDOR / name
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        _git("init", "-q", cwd=dest)
        _git("remote", "add", "origin", f"{repo.url(name)}.git", cwd=dest)
    if repo.folders:
        _git("config", "core.sparseCheckoutCone", "true", cwd=dest)  # also keeps the root files
        _git("sparse-checkout", "set", *repo.folders, cwd=dest)
    _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", repo.sha, cwd=dest)
    _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)


def _sha256(path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _fetch_files(name: str, files: Files) -> None:
    for rel, want in files.sha256.items():
        path = VENDOR / name / rel
        if path.exists() and _sha256(path) == want:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        request = urllib.request.Request(
            f"{files.base}/{rel}", headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as src, part.open("wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        if (got := _sha256(part)) != want:
            part.unlink()
            raise RuntimeError(f"{files.base}/{rel} has changed: sha256 {got}, expected {want}")
        part.replace(path)


def present(name: str) -> bool:
    """Is this source in vendor/ at its pinned version?"""
    source, dest = SOURCES[name], VENDOR / name
    if isinstance(source, Files):
        return all(
            (dest / rel).exists() and _sha256(dest / rel) == want
            for rel, want in source.sha256.items()
        )
    if not (dest / ".git").exists():
        return False
    try:
        return _git("rev-parse", "HEAD", cwd=dest) == source.sha
    except subprocess.CalledProcessError:
        return False  # an interrupted first fetch: no HEAD yet


def fetch(*names: str) -> None:
    for name in names:
        if present(name):
            continue
        print(f"fetching {name} ...", flush=True)
        source = SOURCES[name]
        (_fetch_repo if isinstance(source, Repo) else _fetch_files)(name, source)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("names", nargs="*", help="what to fetch (nothing: only list)")
    p.add_argument("--all", action="store_true", help="everything, about 173 MB of it the CAD file")
    args = p.parse_args()
    if unknown := set(args.names) - set(SOURCES):
        p.error(f"unknown: {', '.join(sorted(unknown))}. One of: {', '.join(SOURCES)}")
    fetch(*(SOURCES if args.all else args.names))
    for name, source in SOURCES.items():
        have = "fetched" if present(name) else "-"
        print(f"{name:17s} {have:8s} licence: {source.licence:11s} {source.url(name)}")
