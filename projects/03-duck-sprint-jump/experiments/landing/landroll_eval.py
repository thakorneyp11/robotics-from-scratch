"""Part 4 step 1b: a roll policy (deterministic actor mean) for one episode in a GPU env, scored by
the env's own state at the episode's end.

Runs in microduck_rl's venv:

  cd projects/03-duck-sprint-jump; P=../01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P -m experiments.landing.landroll_eval baseline [--ckpt PT] [--name roulade]
  $P -m experiments.landing.landroll_eval parity   [--ckpt PT]

baseline  Rfs-LandRoll-1A75-MicroDuck as it trains (play=False: its DR, obs noise and delays, its
          spawn mix: 85 % bank, half of those at the hand-off offset, 15 % Pollen's spawns past
          the edge). --ckpt: any runner checkpoint (actor_state_dict); default the step 0
          roulade actor (= roulade.onnx, the warm start: the iteration-0 baseline).
parity    the standing roll from Pollen's standing spawn (standing_prob 1, his z / tilt / yaw /
          joint noise) in three places: LandRoll (the 1.75 A backlash robot, encoder obs, on the
          landing platform 0.35-0.70 m past the edge), and Pollen's own Mjlab-Roulade-Flat-
          MicroDuck (no backlash, plain joint obs, a plane), each with play=False and play=True.
matched   the same states on both sims: LandRoll on 25 cm tiles, every env spawned (o = 0) from
          one of the CPU trials of data/landroll/step1b/scripts/matched_cpu.py (E3 + roulade at
          touch on bank seeds 0-19, matched/matched_cpu.json), round robin; --only play0 | play1.

Per env, the FIRST episode only (read in the env's own reset path, before the reset events):
  pit / terminated   the episode ended on a termination (LandRoll: fell_in_pit or NaN)
  roll270            the roulade accumulator's frontier (env._roulade_max: support-gated,
                     flatness-weighted own-frame omega_y, what the reward pays) >= 270 deg
  latch              Pollen's head latch (env._roulade_head_latch)
  upright_end        at the episode's end: trunk tilt < 20 deg and trunk z above the env origin
                     >= 0.9 x STAND_Z (0.1157 m), the gate's thresholds (no 1-s hold, no walk-on)
  rec_env            roll270 & latch & upright_end & not terminated: the env-side proxy of the
                     gate's "recovered" (NOT the gate: that is landing_bank.py gate, CPU chain)
LandRoll's own logging term (mdp_landroll.landroll_stats) is evaluated on the same envs at the
same moment and reported next to it. -> data/landroll/step1b/eval_<mode>_<name>.json

--demo-2a5 (step 1b-D, DEMO ONLY, sim only: the real XL330 may not take 2.5 A): baseline and
parity's LandRoll runs in Rfs-LandRoll2-2A5-Demo (2.5 A servos, the E4 bank, the outcome term)
-> data/landroll/step1b_2a5/eval_<mode>_<name>_<run>.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ..core.paths import HERE

STEP1B = HERE / "data/landroll/step1b"
STEP1B_2A5 = HERE / "data/landroll/step1b_2a5"
DEMO_2A5 = dict(max_current=2.5, bank="landing_e4", outcome=True)  # Rfs-LandRoll2-2A5-Demo
ROULADE_SD = HERE / "data/landroll/step0/roulade_actor_state_dict.pt"
ROULADE_ONNX = HERE.parent / "01-duck-brain/vendor/microduck-policies/roulade.onnx"
VENDOR_TASK = "Mjlab-Roulade-Flat-MicroDuck"
VENDOR_EPISODE_S = 5.0  # the vendor's training episode (= LandRoll's)
TILT_MAX, Z_FRAC = 20.0, 0.9  # the gate's upright thresholds (STATE.md Part 4)


class Actor(torch.nn.Module):
    """rsl_rl's actor at inference: EmpiricalNormalization (eps 1e-2) then the ELU MLP, mean."""

    def __init__(self, sd: dict):
        super().__init__()
        self.mean = sd["obs_normalizer._mean"]
        self.std = sd["obs_normalizer._std"]
        layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.")})
        mods = []
        for i, j in enumerate(layers):
            w, b = sd[f"mlp.{j}.weight"], sd[f"mlp.{j}.bias"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(b)
            mods.append(lin)
            if i < len(layers) - 1:
                mods.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*mods)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp((obs - self.mean) / (self.std + 1e-2))


def load_actor(ckpt: Path | None, device: str) -> tuple[Actor, str]:
    path = ckpt or ROULADE_SD
    sd = torch.load(path, map_location=device, weights_only=False)["actor_state_dict"]
    return Actor(sd).to(device), str(path)


def onnx_check(actor: Actor, device: str, n: int = 64) -> float:
    """max |actor - roulade.onnx| on n random obs (the ONNX is batch-1)."""
    import onnxruntime as ort

    s = ort.InferenceSession(str(ROULADE_ONNX))
    x = torch.randn(n, 61) * 0.5
    ref = np.stack([s.run(None, {"obs": x[i : i + 1].numpy()})[0][0] for i in range(n)])
    ours = actor(x.to(device)).cpu().numpy()
    return float(np.abs(ours - ref).max())


def _quat_tilt_deg(q: torch.Tensor) -> torch.Tensor:
    x, y = q[:, 1], q[:, 2]
    return torch.rad2deg(torch.acos((1 - 2 * (x * x + y * y)).clamp(-1, 1)))


def episode(env, actor: Actor, landroll: bool) -> list[dict]:
    """Every env's first episode under the deterministic actor; one row per env."""
    import rfs_sprint_tasks.tasks.landroll_env_cfg as R
    from mjlab_microduck.tasks import mdp as microduck_mdp
    from rfs_sprint_tasks.tasks import mdp_landroll as M

    n, dev = env.num_envs, env.device
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    rows: list[dict | None] = [None] * n
    clock = {"t": 0, "on": False}
    orig = env._reset_idx

    def record(env_ids=None):
        # inside env.step, after the terminations and rewards, before the reset events: the
        # finished episode's state (the env's own reset path, so no extra obs-history push)
        if clock["on"] and env_ids is not None and len(env_ids):
            ids = env_ids[~done[env_ids]]
            if len(ids):
                q = env.sim.data.qpos[ids]
                org = env.scene.env_origins[ids]
                z = q[:, 2] - org[:, 2]
                tilt = _quat_tilt_deg(q[:, 3:7])
                _, mx, _ = microduck_mdp._roulade_state(env)
                latch = env._roulade_head_latch[ids]
                upright = (tilt < TILT_MAX) & (z >= Z_FRAC * R.STAND_Z)
                rolled = mx[ids] >= math.radians(270.0)
                fell = env.termination_manager.terminated[ids]
                if landroll:
                    st = M.landroll_state(env)
                    bk = st["bank_idx"][ids].tolist()
                    x_end = (q[:, 0] - st["x_far"][ids]).tolist()
                    bank = env._landroll_bank
                else:
                    bk, x_end = [-2] * len(ids), [None] * len(ids)
                y_end = (q[:, 1] - org[:, 1]).tolist()
                for j, i in enumerate(ids.tolist()):
                    r = dict(
                        env=i, kind="vendor" if bk[j] == -2 else "bank" if bk[j] >= 0 else "pollen",
                        steps=clock["t"], terminated=bool(fell[j]),
                        roll270=bool(rolled[j]), latch=bool(latch[j]),
                        rot_max_deg=math.degrees(float(mx[i])), upright_end=bool(upright[j]),
                        tilt_end=float(tilt[j]), z_end=float(z[j]), x_end=x_end[j], y_end=y_end[j],
                        rec_env=bool(rolled[j] and latch[j] and upright[j] and not fell[j]),
                    )  # fmt: skip
                    if bk[j] >= 0:
                        b = bk[j]
                        r.update(key=bank["keys"][b], width=round(float(bank["width"][b]), 3),
                                 offset=int(bank["offset"][b]),
                                 cls="abcdefghij"[int(bank["cls"][b])],
                                 y_start=float(bank["qpos"][b, 1]))  # fmt: skip
                    rows[i] = r
                done[ids] = True
        return orig(env_ids)

    env._reset_idx = record
    obs, _ = env.reset()
    clock["on"] = True
    steps = int(env.max_episode_length) + 2
    for t in range(steps):
        clock["t"] = t + 1
        obs, *_ = env.step(actor(obs["actor"]))
        if done.all():
            break
    env._reset_idx = orig
    if not done.all():
        raise RuntimeError(f"{int((~done).sum())} envs never ended in {steps} steps")
    return rows


FLAGS = ("terminated", "roll270", "latch", "upright_end", "rec_env")
SIDE_Y = 0.55  # m: |y| past this at the end = off the side (the tile is 1.2 m wide: +/- 0.6)


def _block(rr: list[dict]) -> dict:
    n = len(rr)
    if not n:
        return dict(n=0)
    term = [r for r in rr if r["terminated"]]
    out = dict(n=n, **{k: sum(r[k] for r in rr) for k in FLAGS},
               share={k: round(sum(r[k] for r in rr) / n, 4) for k in FLAGS},
               rot_max_deg_med=round(float(np.median([r["rot_max_deg"] for r in rr])), 1),
               steps_med=float(np.median([r["steps"] for r in rr])),
               term_side=sum(abs(r["y_end"]) > SIDE_Y for r in term))  # fmt: skip
    if rr[0]["x_end"] is not None:
        out["term_gap"] = sum(r["x_end"] < 0.0 and abs(r["y_end"]) <= SIDE_Y for r in term)
    return out


def summarise(rows: list[dict]) -> dict:
    out = {kind: _block([r for r in rows if r["kind"] == kind])
           for kind in sorted({r["kind"] for r in rows})}  # fmt: skip
    bank = [r for r in rows if r["kind"] == "bank"]
    if bank:
        # the gate's condition: 25 cm, the hand-off offset 0, the CPU trial stayed (class j)
        out["slice_25cm_o0_j"] = _block([r for r in bank if r["width"] == 0.25
                                         and r["offset"] == 0 and r["cls"] == "j"])  # fmt: skip
        out["slice_o0"] = _block([r for r in bank if r["offset"] == 0])
        out["per_width_o0"] = {str(w): _block([r for r in bank if r["width"] == w
                                               and r["offset"] == 0])
                               for w in sorted({r["width"] for r in bank})}  # fmt: skip
        out["bank_y_clipped"] = sum(abs(r["y_start"]) > 0.40 for r in bank)
    # LandRoll's own logging term's definitions (mdp_landroll.landroll_stats), over the rows
    pol = [r for r in rows if r["kind"] == "pollen"]
    if bank or pol:
        nb, npol = max(len(bank), 1), max(len(pol), 1)
        out["landroll_stats"] = dict(
            bank_share=round(len(bank) / len(rows), 4),
            bank_pit=round(sum(r["terminated"] for r in bank) / nb, 4),
            bank_roll270=round(sum(r["roll270"] for r in bank) / nb, 4),
            bank_latch=round(sum(r["latch"] for r in bank) / nb, 4),
            bank_roll270_latch_nopit=round(sum(r["roll270"] and r["latch"] and not r["terminated"]
                                               for r in bank) / nb, 4),
            pollen_roll270=round(sum(r["roll270"] for r in pol) / npol, 4),
            pollen_pit=round(sum(r["terminated"] for r in pol) / npol, 4),
        )  # fmt: skip
    return out


def _landroll_env(play: bool, n: int, device: str, standing_only: bool, handoff_only=False, *,
                  task_kw: dict | None = None):  # fmt: skip
    """task_kw (step 1b-D, keyword-only): make_landroll_env_cfg's task arguments (DEMO_2A5)."""
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from rfs_sprint_tasks.tasks.landroll_env_cfg import make_landroll_env_cfg

    kw = dict(bank_prob=1.0, handoff_share=1.0) if handoff_only else {}
    if standing_only:
        kw = dict(bank_prob=0.0)
    cfg = make_landroll_env_cfg(play=play, **kw, **(task_kw or {}))
    if standing_only:
        p = cfg.events["reset_landroll"].params["pollen"]
        p.update(standing_prob=1.0, midroll_prob=0.0)
    cfg.scene.num_envs = n
    return ManagerBasedRlEnv(cfg=cfg, device=device)


def _vendor_env(play: bool, n: int, device: str):
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(VENDOR_TASK, play=play)
    cfg.events["set_roulade_state"].params.update(standing_prob=1.0, midroll_prob=0.0)
    cfg.curriculum.pop("roulade_spawn_mix", None)  # it would re-mix the spawn
    cfg.episode_length_s = VENDOR_EPISODE_S  # play may stretch it (and fell_over is gone)
    cfg.scene.num_envs = n
    return ManagerBasedRlEnv(cfg=cfg, device=device)


MATCHED = STEP1B / "matched/matched_cpu.json"


def _matched_env(play: bool, n: int, device: str):
    """LandRoll on 25 cm tiles only, every env spawned from the o = 0 bank row of one of the
    CPU matched trials (data/landroll/step1b/scripts/matched_cpu.py: E3 + roulade at touch on
    bank seeds 0-19), round robin."""
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from rfs_sprint_tasks.tasks import mdp_landroll as M
    from rfs_sprint_tasks.tasks.landroll_env_cfg import BANK_DIR, make_landroll_env_cfg

    ids = json.loads(MATCHED.read_text())["ids"]
    keys = torch.load(BANK_DIR / "landing_e3.pt", weights_only=False)["keys"]
    row = {k: i for i, k in enumerate(keys)}
    pick = [row[f"{t}|0"] for t in ids]
    cfg = make_landroll_env_cfg(play=play, fixed_widths=(0.25,), bank_prob=1.0, handoff_share=1.0)
    cfg.scene.num_envs = n

    def pinned(bank, width, probs):
        return torch.tensor([pick[i % len(pick)] for i in range(len(width))], device=width.device)

    M.sample_bank = pinned  # this process only
    return ManagerBasedRlEnv(cfg=cfg, device=device), ids


def _matched_table(rows: list[dict], ids: list[str]) -> dict:
    per = {}
    for r in rows:
        t = r["key"].rsplit("|", 1)[0]
        p = per.setdefault(t, dict(n=0, pit=0, roll270=0, rec_env=0))
        p["n"] += 1
        p["pit"] += r["terminated"]
        p["roll270"] += r["roll270"]
        p["rec_env"] += r["rec_env"]
    return dict(
        trials=len(per), envs=len(rows),
        pit_share_mean=round(float(np.mean([p["pit"] / p["n"] for p in per.values()])), 4),
        trials_pit_majority=sum(p["pit"] * 2 > p["n"] for p in per.values()),
        trials_any_rec_env=sum(p["rec_env"] > 0 for p in per.values()),
        trials_rec_env_majority=sum(p["rec_env"] * 2 > p["n"] for p in per.values()),
        per_trial=per, cpu_ids=len(ids),
    )  # fmt: skip


def _dump_rows(rows: list[dict], tag: str, *, out: Path = STEP1B) -> None:
    with (out / f"eval_rows_{tag}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=("baseline", "parity", "matched"))
    ap.add_argument("--ckpt", type=Path, help="a runner checkpoint; default the roulade actor")
    ap.add_argument("--name", default="roulade")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", required=True,
                    help="the run key (an env's GPU memory is not freed on close: one env per "
                    "process): baseline train_mix | handoff_o0; parity landroll_play0 | "
                    "vendor_play0 | landroll_play1 | vendor_play1")  # fmt: skip
    ap.add_argument(
        "--demo-2a5",
        action="store_true",
        help="step 1b-D (DEMO ONLY): LandRoll runs in the 2.5 A demo task",
    )
    a = ap.parse_args()
    task_kw, odir = (DEMO_2A5, STEP1B_2A5) if a.demo_2a5 else (None, STEP1B)
    if a.demo_2a5 and (a.mode == "matched" or a.only.startswith("vendor")):
        raise SystemExit("--demo-2a5: baseline and parity's landroll runs only")
    torch.manual_seed(a.seed)
    actor, src = load_actor(a.ckpt, a.device)
    res = dict(mode=a.mode, actor=src, envs=a.envs, seed=a.seed, run=a.only)
    if a.ckpt is None:
        res["actor_vs_roulade_onnx_max_abs"] = onnx_check(actor, a.device)
    if a.mode == "baseline":
        if a.only not in ("train_mix", "handoff_o0"):
            raise SystemExit(f"baseline: no run {a.only}")
        env = _landroll_env(False, a.envs, a.device, standing_only=False,
                            handoff_only=a.only == "handoff_o0", task_kw=task_kw)  # fmt: skip
        rows = episode(env, actor, landroll=True)
    elif a.mode == "matched":
        env, ids = _matched_env(a.only == "play1", a.envs, a.device)
        rows = episode(env, actor, landroll=True)
        res["matched"] = _matched_table(rows, ids)
    else:
        where, play = a.only.rsplit("_play", 1)
        play = bool(int(play))
        env = (_landroll_env(play, a.envs, a.device, standing_only=True, task_kw=task_kw)
               if where == "landroll" else _vendor_env(play, a.envs, a.device))  # fmt: skip
        rows = episode(env, actor, landroll=where == "landroll")
    env.close()
    res["runs"] = {a.only: summarise(rows)}
    if a.demo_2a5:
        res["task_kw"] = DEMO_2A5
    _dump_rows(rows, f"{a.mode}_{a.name}_{a.only}", out=odir)
    out = odir / f"eval_{a.mode}_{a.name}_{a.only}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
