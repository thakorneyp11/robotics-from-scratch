"""Clone each duck's vendor repos into vendor/ at pinned commits (idempotent).

uv run python fetch_vendor.py                 Open Duck: the three Open Duck repos
uv run python fetch_vendor.py --duck micro    Microduck: two Pollen repos + the policy files
uv run python fetch_vendor.py --duck all

vendor/ is gitignored. Every number in this project was measured against these SHAs.
Stdlib only: train_progress.py imports it from the vendor venv.
"""

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor"

# --- Open Duck Mini v2 (--duck open) -----------------------------------------------------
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

# --- Pollen Robotics Microduck (--duck micro) ----------------------------------------------
MICRO_REPOS = {
    "microduck_rl": (
        "https://github.com/pollen-robotics/microduck_rl",
        "0daab160d3fb1c2cbaba16a4a19052f36709dd9e",
    ),
    "microduck": (
        "https://github.com/pollen-robotics/microduck",
        "56424efe58b7de40efcf3b2d3a5cd169ee83a182",
    ),
}
MICRO_RL = VENDOR / "microduck_rl"
MICRO_HW = VENDOR / "microduck"

# Published policies (Hugging Face model repo, not git-cloned: files fetched one by one).
# The revision is the full commit SHA of 236d183. manifest.json gives velstand.onnx the
# "walk" slot (trained from microduck_rl 53fb7d1, not the 0daab16 pinned above);
# alpha_walking.onnx is the earlier walking policy. alpha_sitstand.onnx (posture flag) and
# alpha_ground_pick.onnx (phase-encoded) are the two scripted skills check_parity.py replays.
MICRO_HF_REPO = "pollen-robotics/microduck-policies"
MICRO_HF_REV = "236d1835b03ac7b45d962efbf2fe3a6940206112"
MICRO_HF_FILES = (
    "manifest.json",
    "velstand.onnx",
    "alpha_walking.onnx",
    "alpha_sitstand.onnx",
    "alpha_ground_pick.onnx",
)
MICRO_POLICIES = VENDOR / "microduck-policies"
MICRO_WALK_ONNX = MICRO_POLICIES / "velstand.onnx"


def hf_url(file: str, repo: str = MICRO_HF_REPO, rev: str = MICRO_HF_REV) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{file}"


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def head(name: str) -> str:
    return _git("rev-parse", "HEAD", cwd=VENDOR / name)


def _clone(repos: dict[str, tuple[str, str]], verbose: bool) -> None:
    for name, (url, sha) in repos.items():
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


def _download_hf(verbose: bool) -> None:
    MICRO_POLICIES.mkdir(exist_ok=True)
    (MICRO_POLICIES / "REVISION").write_text(f"{MICRO_HF_REPO}@{MICRO_HF_REV}\n")
    for file in MICRO_HF_FILES:
        dest = MICRO_POLICIES / file
        if dest.exists():
            continue
        if verbose:
            print(f"downloading {MICRO_HF_REPO}/{file} @ {MICRO_HF_REV[:7]} ...", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(hf_url(file), tmp)
        tmp.rename(dest)


def fetch(duck: str = "open", verbose: bool = True) -> None:
    """Fetch one duck's pinned sources ("open", "micro" or "all"). Default: Open Duck only."""
    if duck not in ("open", "micro", "all"):
        raise ValueError(f"unknown duck {duck!r}")
    VENDOR.mkdir(exist_ok=True)
    required: list[Path] = []
    if duck in ("open", "all"):
        _clone(REPOS, verbose)
        required += [SCENE_XML, POLY_PKL, ONNX]
    if duck in ("micro", "all"):
        _clone(MICRO_REPOS, verbose)
        _download_hf(verbose)
        required += [MICRO_RL, MICRO_HW, *(MICRO_POLICIES / f for f in MICRO_HF_FILES)]
    missing = [p for p in required if not p.exists()]
    if missing:
        sys.exit(f"vendor fetch incomplete, missing: {missing}")


def repos(duck: str) -> dict[str, tuple[str, str]]:
    return {"open": REPOS, "micro": MICRO_REPOS, "all": {**REPOS, **MICRO_REPOS}}[duck]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--duck", choices=("open", "micro", "all"), default="open")
    args = p.parse_args()
    fetch(args.duck)
    for name in repos(args.duck):
        print(f"{name:24s} {head(name)}")
    if args.duck in ("micro", "all"):
        print(f"{MICRO_HF_REPO:24s} {MICRO_HF_REV}  ({', '.join(MICRO_HF_FILES)})")
