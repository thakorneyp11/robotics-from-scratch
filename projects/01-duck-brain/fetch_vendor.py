"""Clone each duck's vendor repos into vendor/ at pinned commits (idempotent).

uv run python fetch_vendor.py                 Open Duck: the three Open Duck repos
uv run python fetch_vendor.py --duck micro    Microduck: two Pollen repos + the policy files
uv run python fetch_vendor.py --duck all

vendor/ is gitignored. Every number in this project was measured against these SHAs.
Stdlib only: train_progress.py imports it from the vendor venv.
"""

import argparse
import hashlib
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
# The rest is the skill set skills.py shows: alpha_stand (the earlier standing network),
# the one-shots (kicks, roulade) and the roller pair (roller = its "walk", roller_crouch).
# sha256 of every file at that revision; a download that doesn't match is refused.
MICRO_HF_REPO = "pollen-robotics/microduck-policies"
MICRO_HF_REV = "236d1835b03ac7b45d962efbf2fe3a6940206112"
MICRO_HF_SHA256 = {
    "manifest.json": "5c6a73f95f388f131aaef570f6113f0d36b84a72d5755662cd57e67adf7fd24c",
    "velstand.onnx": "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a",
    "alpha_walking.onnx": "e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c",
    "alpha_sitstand.onnx": "a6f102d9fd655782ba85bfffe18175c34621da719cffcdd673be7982a06fc254",
    "alpha_ground_pick.onnx": "ffbf5109982ff999b0ba53afe86b9ae731bbec679d67fb7f8ab4c52152c88872",
    "alpha_stand.onnx": "1569268713e40deea795dd2922dba50d3621e15a872855408b6b1b125b1c094b",
    "ball_kick_left.onnx": "d6928284dccd3dd61e08bf2f760effa74309fbefd97b2b31afb2a60f526d196a",
    "ball_kick_right.onnx": "147a32c388c6b19111b3ac3b550a9a6dc8b8bf267118af4d8c3712522eedb5af",
    "roulade.onnx": "3d60da08fc13f29c1b57f41977aa898132c0d60042100149d8e775affcbca32b",
    "roller.onnx": "7b581097a9bc4782a695fd7654edb0c565649ad593ae439563ddf4b2b2e8a8c7",
    "roller_crouch.onnx": "a1a084be240469c76ac9d3fa44d4792f16d4b1da60398b3ecd3cfc5e2244d990",
}
MICRO_HF_FILES = tuple(MICRO_HF_SHA256)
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
        digest = sha256(tmp)
        if digest != MICRO_HF_SHA256[file]:
            tmp.unlink()
            sys.exit(f"{file}: sha256 {digest} != pinned {MICRO_HF_SHA256[file]}")
        tmp.rename(dest)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        print(f"{MICRO_HF_REPO:24s} {MICRO_HF_REV}")
        for f, want in MICRO_HF_SHA256.items():
            got = sha256(MICRO_POLICIES / f)
            print(f"  {f:24s} sha256 {got[:16]}  {'ok' if got == want else 'MISMATCH'}")
