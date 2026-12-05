"""Part 4 step 1b: the landing bank for Rfs-LandRoll-1A75-MicroDuck, from the CPU chain's
landings (landing_bank.py record -> data/landroll/step1b/bank_cpu.jsonl), and its transplant
check into the mjlab robot.

Runs in microduck_rl's venv (GPU, mjlab), like record_bank.py:

  P=projects/01-duck-brain/vendor/microduck_rl/.venv/bin/python
  $P projects/03-duck-sprint-jump/landroll_bank.py build    # -> data/bank/landing_e3.pt + manifest
  $P projects/03-duck-sprint-jump/landroll_bank.py check    # needs landing_bank.py fk first

build: every state of every trial that jumped, mapped joint by joint BY NAME from the CPU model
(01's MicroduckSim on 03's gap scene: CPU_JOINTS, the order landing_bank.py recorded) into the
mjlab robot's qpos / qvel layout (read from the env's model at check time; the two orders are
asserted equal there). Root x is stored past the far edge (qpos x - far_x), y off the platform's
centre line (the CPU scene's y = 0), z above the platform top (both tops at z = 0). Plus the last
and previous action (the actuator order is the same 14 names), width, offset, com_x past the
far edge, and the CPU gate's accounting (acc, acc_max, latch) for the roulade accumulator.

check: writes FK_N of those states (fk_cpu.npz's, keyed trial id | offset) into a LandRoll play
env at its own tile's far edge (no spawn noise), runs forward kinematics (mjwarp forward), and
compares every robot body's link position past the far edge, quaternion and link-origin
velocity (world, [linear, angular]) with the CPU's (mj_forward on the trial's own scene); also
the actor observation the GPU env builds there against the CPU obs of that step, per block.
Writes data/landroll/step1b/transplant_check.json.

--demo-2a5 (step 1b-D, DEMO ONLY, sim only: the real XL330 may not take 2.5 A): the same from
data/landroll/step1b_2a5 (landing_bank.py record --demo-2a5: E4 at 2.5 A) into
data/bank/landing_e4.pt, checked in a LandRoll play env at 2.5 A on that bank.

  $P projects/03-duck-sprint-jump/landroll_bank.py build --demo-2a5
  $P projects/03-duck-sprint-jump/landroll_bank.py check --demo-2a5
"""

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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02-duck-jump"))
STEP1B = HERE / "data/landroll/step1b"
BANK = HERE / "data/bank/landing_e3.pt"
E3 = "data/training/leapspot2_1a75/iter_1500.onnx"
# step 1b-D (DEMO ONLY, sim only): landing_bank.DEMO_2A5's jump and current, its cache folder
DEMO_2A5 = dict(src=HERE / "data/landroll/step1b_2a5", bank_name="landing_e4",
                leap="data/training/leapspot2_2a5_demo/iter_0700.onnx", amps=2.5)  # fmt: skip
# step 1b-R (STATE.md, fixed): E3's CPU landings at 20 cm (data/landroll/step1b_R, recorded for
# 1b-R) and 22.5 cm (step 1b's rows), feet / leg first only (the first far-touch body; the bank
# records ankle_left, ankle_right, hip_l, jaw_soft, leg, trunk_base: "foot" never occurs) ->
# data/bank/landing_e3r.pt. landing_bank.R_SOURCES / R_FIRST hold the same (the CPU side's fk).
STEP1B_R = HERE / "data/landroll/step1b_R"
R_SOURCES = ((STEP1B_R, 0.2), (STEP1B, 0.225))
R_FIRST = ("ankle_left", "ankle_right", "leg", "foot")
R_WIDTHS = (0.20, 0.225)
TASK = "Rfs-LandRoll-1A75-MicroDuck"
JUMPED = "hij"
CLS_CODE = {c: i for i, c in enumerate("abcdefghij")}
# the CPU model's joints in qpos order after the free joint (landing_bank.py's recording;
# data/landroll/step1b/scripts/cpu_joints.py printed them): every servo, each followed by its
# passive backlash hinge
SERVOS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll", "right_hip_yaw", "right_hip_roll",
          "right_hip_pitch", "right_knee", "right_ankle")  # fmt: skip
CPU_JOINTS = tuple(j for s in SERVOS for j in (s, f"passive_{s}_backlash"))
OBS_BLOCKS = {"gyro": slice(0, 3), "gravity": slice(3, 6), "joint_pos": slice(6, 20),
              "joint_vel": slice(20, 34), "last_action": slice(34, 48),
              "command": slice(48, 61)}  # fmt: skip


def _rows(src: Path = STEP1B, leap: str = E3, amps: float = 1.75):
    """The jumped trials of src's bank_cpu.jsonl; every row must be leap's at amps (step 1b's rows
    carry neither key: E3 at 1.75 A)."""
    path = src / "bank_cpu.jsonl"
    with path.open() as f:
        for ln in f:
            r = json.loads(ln)
            if (r.get("leap", E3), r.get("amps", 1.75)) != (leap, amps):
                raise ValueError(f"{r['id']}: {r.get('leap', E3)} at {r.get('amps', 1.75)} A, "
                                 f"not {leap} at {amps} A")  # fmt: skip
            if r["cls"] in JUMPED:
                yield r


def rows_r():
    """Step 1b-R's bank rows: every R_SOURCES file's jumped E3 rows at its width whose first far
    touch is R_FIRST's (feet / leg first)."""
    for src, w in R_SOURCES:
        for r in _rows(src):
            if abs(r["width"] - w) < 1e-9 and r["first_body"] in R_FIRST:
                yield r


def counts_r() -> dict:
    """Per width: jumped trials, stayed (class j), and how many of each pass the filter."""
    out = {}
    for src, w in R_SOURCES:
        rr = [r for r in _rows(src) if abs(r["width"] - w) < 1e-9]
        keep = [r for r in rr if r["first_body"] in R_FIRST]
        out[f"{w:.3f}"] = dict(
            jumped=len(rr), stayed=sum(r["cls"] == "j" for r in rr),
            first_body={b: sum(r["first_body"] == b for r in rr)
                        for b in sorted({r["first_body"] for r in rr})},
            kept_jumped=len(keep), kept_stayed=sum(r["cls"] == "j" for r in keep),
            kept_states=sum(len(r["states"]) for r in keep))  # fmt: skip
    return out


def joint_map(gpu_joint_names) -> list[int]:
    """CPU joint index (0..27) for each mjlab robot joint, by name."""
    gpu = [n.split("/")[-1] for n in gpu_joint_names]
    if sorted(gpu) != sorted(CPU_JOINTS):
        raise ValueError(f"joint sets differ: {set(gpu) ^ set(CPU_JOINTS)}")
    return [CPU_JOINTS.index(n) for n in gpu]


def transplant(qpos: np.ndarray, qvel: np.ndarray, far_x: float, jmap: list[int]):
    """One CPU state -> the bank's layout: root (x past the far edge, y, z, quat), root velocity
    (world linear, body angular: MuJoCo's free joint in both), then the joints in mjlab order."""
    q, v = np.asarray(qpos, float), np.asarray(qvel, float)
    out_q = np.concatenate([q[:7], q[7:][jmap]])
    out_q[0] -= far_x
    out_v = np.concatenate([v[:6], v[6:][jmap]])
    return out_q, out_v


def build(jmap: list[int] | None = None, *, src: Path = STEP1B, leap: str = E3,
          amps: float = 1.75, rows=None) -> dict:  # fmt: skip
    """src / leap / amps (step 1b-D, keyword-only): the CPU bank's folder, jump and current.
    rows (step 1b-R, keyword-only): the CPU rows themselves (rows_r()), in place of src's."""
    jmap = jmap if jmap is not None else list(range(len(CPU_JOINTS)))
    cols = {k: [] for k in ("qpos", "qvel", "last_action", "prev_action", "obs", "width", "offset",
                            "com_x", "acc", "acc_max", "latch", "seed", "runup", "cls",
                            "td_yaw", "td_roll_h", "first_x", "fell_in_pit")}  # fmt: skip
    keys = []
    for r in _rows(src, leap, amps) if rows is None else rows:
        for s in r["states"]:
            q, v = transplant(s["qpos"], s["qvel"], r["far_x"], jmap)
            cols["qpos"].append(q)
            cols["qvel"].append(v)
            for k in ("last_action", "prev_action", "obs"):
                cols[k].append(s[k])
            cols["width"].append(r["width"])
            cols["offset"].append(s["o"])
            cols["com_x"].append(s["com"][0] - r["far_x"])
            for k in ("acc", "acc_max", "latch"):
                cols[k].append(s[k])
            for k in ("seed", "runup", "td_yaw", "td_roll_h", "first_x", "fell_in_pit"):
                cols[k].append(r[k])
            cols["cls"].append(CLS_CODE[r["cls"]])
            keys.append(f"{r['id']}|{s['o']}")
    f32 = ("qpos", "qvel", "last_action", "prev_action", "obs", "width", "com_x", "acc",
           "acc_max", "runup", "td_yaw", "td_roll_h", "first_x")  # fmt: skip
    bank = {}
    for k, v in cols.items():
        a = np.asarray(v)
        if k in f32:
            bank[k] = torch.tensor(a, dtype=torch.float32)
        elif k in ("latch", "fell_in_pit"):
            bank[k] = torch.tensor(a, dtype=torch.bool)
        else:
            bank[k] = torch.tensor(a, dtype=torch.long)
    bank["keys"] = keys
    source = (str(src / "bank_cpu.jsonl") if rows is None
              else [f"{s_ / 'bank_cpu.jsonl'} @ {w}" for s_, w in R_SOURCES])  # fmt: skip
    bank["meta"] = dict(source=source, cpu_joints=CPU_JOINTS,
                        jmap=list(jmap), leap=leap,
                        max_current=amps, chain="landing_gate1a.trial (stand start, as trained)",
                        frame="x past the far edge, y off the centre, z above top")  # fmt: skip
    return bank


def manifest(bank: dict) -> dict:
    out = dict(states=len(bank["keys"]), trials=len({k.rsplit("|", 1)[0] for k in bank["keys"]}),
               per_width={})  # fmt: skip
    for w in sorted(set(bank["width"].tolist())):
        m = (bank["width"] - w).abs() < 1e-6
        tr = {k.rsplit("|", 1)[0] for k, mm in zip(bank["keys"], m.tolist(), strict=True) if mm}
        out["per_width"][f"{w:.3f}"] = dict(
            states=int(m.sum()), trials=len(tr),
            per_offset={str(o): int((m & (bank["offset"] == o)).sum())
                        for o in sorted(set(bank["offset"].tolist()))},
            per_class={c: int((m & (bank["cls"] == CLS_CODE[c])).sum()) for c in JUMPED},
            then_pit_under_leap=int((m & bank["fell_in_pit"]).sum()),
            latched=int((m & bank["latch"]).sum()),
            com_x_med=float(bank["com_x"][m].median()),
            acc_max_deg_med=math.degrees(float(bank["acc_max"][m].median())),
        )  # fmt: skip
    return out


def build_mode(*, src: Path = STEP1B, bank_name: str = "landing_e3", leap: str = E3,
               amps: float = 1.75, landroll_r: bool = False) -> None:  # fmt: skip
    """Keyword-only (step 1b-D): the CPU bank's folder, the GPU bank's name, its jump, current.
    landroll_r (step 1b-R): rows_r() -> landing_e3r (+ the filter counts in its manifest)."""
    bank = build(src=src, leap=leap, amps=amps, rows=rows_r() if landroll_r else None)
    if landroll_r:
        bank["meta"].update(first_bodies=R_FIRST, widths=R_WIDTHS)
    path = BANK.parent / f"{bank_name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, path)
    man = manifest(bank)
    man["file"] = str(path.relative_to(HERE))
    if amps != 1.75:
        man.update(leap=leap, max_current=amps)
    if landroll_r:
        man.update(first_bodies=list(R_FIRST), filter_counts=counts_r())
    (BANK.parent / f"{bank_name}_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


def check_mode(device: str, per_width: int = 400, *, src: Path = STEP1B,
               bank_name: str = "landing_e3", amps: float = 1.75,
               fixed_widths: tuple[float, ...] | None = None) -> None:  # fmt: skip
    """The env's OWN reset path does the transplant: a LandRoll play env (bank_prob 1, the spawn
    noise zero) whose sampler is pinned to the fk_cpu.npz rows (each env gets a row of its own
    tile's width), then env.reset(): reset_landroll_state writes the state, the hand-off command
    restores the last actions and the delay buffers. Compared with the CPU: every body's FK, and
    the actor obs the env returns from that reset against the CPU chain's obs at that step (per
    block). Then one env.step with the action the CPU leap took at that step (the same trial's
    o + 1 row's last action, where the bank has it) against the CPU's o + 1 state (root and
    joints): the lip / x_far and the first control step's dynamics. src / bank_name / amps (step
    1b-D, keyword-only): fk_cpu.npz's folder (the output goes there too), the bank, the env's
    servo current. fixed_widths (step 1b-R, keyword-only): the env's terrain rows (None: the
    task default, 22.5 / 25 / 27.5 cm)."""
    import rfs_sprint_tasks.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from rfs_sprint_tasks.tasks import mdp_landroll
    from rfs_sprint_tasks.tasks.landroll_env_cfg import make_landroll_env_cfg

    fk = np.load(src / "fk_cpu.npz")
    keys = list(fk["keys"])
    bank = torch.load(BANK.parent / f"{bank_name}.pt", weights_only=False)
    row = {k: i for i, k in enumerate(bank["keys"])}
    fk_rows = torch.tensor([row[k] for k in keys])
    widths = torch.unique(bank["width"])
    fk_wi = torch.argmin((bank["width"][fk_rows][:, None] - widths[None, :]).abs(), dim=1)
    need = int(torch.bincount(fk_wi, minlength=len(widths)).max())
    n = len(widths) * max(per_width, need + 64)

    kw = {} if fixed_widths is None else dict(fixed_widths=fixed_widths)
    cfg = make_landroll_env_cfg(play=True, max_current=amps, bank=bank_name, bank_prob=1.0,
                                handoff_share=1.0, **kw)  # fmt: skip
    cfg.events["reset_landroll"].params.update(yaw_noise=0.0, x_noise=0.0, y_noise=0.0)
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    robot = env.scene["robot"]
    jmap = joint_map(robot.joint_names)
    assert jmap == list(range(len(CPU_JOINTS))), f"mjlab joint order differs: {jmap}"

    # pin the sampler: each env, a fk row of its tile's width (round robin over that width's)
    queues = {i: fk_rows[fk_wi == i].tolist() for i in range(len(widths))}
    orig = mdp_landroll.sample_bank

    def pinned(b, width, probs):
        wi = torch.argmin((width[:, None] - b["widths"][None, :]).abs(), dim=1).tolist()
        cnt = dict.fromkeys(queues, 0)
        out = []
        for i in wi:
            out.append(queues[i][cnt[i] % len(queues[i])])
            cnt[i] += 1
        return torch.tensor(out, device=width.device)

    mdp_landroll.sample_bank = pinned
    try:
        obs, _ = env.reset()
    finally:
        mdp_landroll.sample_bank = orig
    s = mdp_landroll.landroll_state(env)
    k = s["bank_idx"].cpu()
    assert (k >= 0).all()
    covered = len(set(k.tolist()) & set(fk_rows.tolist()))
    origins = env.scene.env_origins
    x_far = s["x_far"].clone()
    # reset_landroll_state clips y to +/- y_clip (the bank's y reaches -0.68 m): a pure y shift
    y_clip = cfg.events["reset_landroll"].params.get("y_clip", 0.40)
    inside = (bank["qpos"][k, 1].abs() <= y_clip).to(env.device)
    # the fk row of each env (fk arrays are in fk_rows order)
    fk_pos = {int(r): i for i, r in enumerate(fk_rows.tolist())}
    fi = torch.tensor([fk_pos[int(r)] for r in k.tolist()])

    names = [b.split("/")[-1] for b in robot.body_names]
    cpu_names = list(fk["names"])
    order = [cpu_names.index(b) for b in names]
    pos = robot.data.body_link_pos_w.clone()
    pos[:, :, 0] -= x_far[:, None]
    pos[:, :, 1] -= origins[:, None, 1]
    pos[:, :, 2] -= origins[:, None, 2]
    quat = robot.data.body_link_quat_w
    vel = robot.data.body_link_vel_w  # [linear, angular], world
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=env.device)  # noqa: E731
    cpu_pos = t(fk["xpos"][fi][:, order])
    cpu_quat = t(fk["xquat"][fi][:, order])
    cv = t(fk["vel"][fi][:, order])  # [ang, lin]
    dpos = (pos - cpu_pos).norm(dim=-1)
    dq = torch.minimum((quat - cpu_quat).norm(dim=-1), (quat + cpu_quat).norm(dim=-1))
    dlin = (vel[..., :3] - cv[..., 3:]).norm(dim=-1)
    dang = (vel[..., 3:] - cv[..., :3]).norm(dim=-1)
    # the actor obs env.reset() returned (the play cfg's obs terms) vs the CPU chain's
    act = obs["actor"]
    cpu_obs = bank["obs"][k].to(env.device)
    od = {b: float((act[:, sl] - cpu_obs[:, sl]).abs().max()) for b, sl in OBS_BLOCKS.items()}
    odm = {b: float((act[:, sl] - cpu_obs[:, sl]).abs().median()) for b, sl in OBS_BLOCKS.items()}
    am = env.action_manager
    restore = float((am.action - bank["last_action"][k].to(env.device)).abs().max())

    # one control step with the CPU's own action, vs the CPU's next state (same trial, o + 1)
    nxt = [row.get(f"{bank['keys'][int(r)].rsplit('|', 1)[0]}|{int(bank['offset'][r]) + 1}")
           for r in k.tolist()]  # fmt: skip
    has = torch.tensor([x is not None for x in nxt], device=env.device)
    nk = torch.tensor([x if x is not None else 0 for x in nxt])
    a1 = bank["last_action"][nk].to(env.device)
    a1[~has] = am.action[~has]
    env.step(a1)
    q1 = env.sim.data.qpos.clone()
    c1 = bank["qpos"][nk].to(env.device).clone()
    c1[:, 0] += x_far
    c1[:, 1] += origins[:, 1]
    c1[:, 2] += origins[:, 2]
    h = has & inside & (env.episode_length_buf == 1)  # unclipped, not reset by that step
    root_err = (q1[h, :3] - c1[h, :3]).norm(dim=-1)
    joint_err = (q1[h, 7:] - c1[h, 7:]).abs().max(dim=-1).values
    env_err = dpos.max(dim=1).values.cpu()
    bad = (env_err > 0.01).nonzero().flatten().tolist()
    outliers = [dict(key=bank["keys"][int(k[i])], err_m=float(env_err[i]),
                     body=names[int(dpos[i].argmax())],
                     dvec=[round(float(x), 4) for x in
                           (pos[i] - cpu_pos[i])[int(dpos[i].argmax())]],
                     n_bodies_off=int((dpos[i] > 0.01).sum()),
                     dx_root=float(pos[i, 0, 0] - cpu_pos[i, 0, 0]),
                     dz_root=float(pos[i, 0, 2] - cpu_pos[i, 0, 2]),
                     x_far=float(x_far[i]), origin_x=float(origins[i, 0]))
                for i in bad[:12]]  # fmt: skip
    res = dict(
        states=n, fk_rows=len(keys), fk_rows_covered=covered, bodies=len(names),
        envs_pos_err_gt_1cm=len(bad), envs_y_clipped=int((~inside).sum()),
        pos_max_err_m_unclipped=float(dpos[inside].max()), pos_outliers=outliers,
        pos_max_err_m=float(dpos.max()), pos_median_err_m=float(dpos.median()),
        quat_max_err=float(dq.max()), lin_vel_max_err=float(dlin.max()),
        ang_vel_max_err=float(dang.max()), worst_body=names[int(dpos.max(dim=0).values.argmax())],
        handoff_action_restore_max_abs=restore,
        obs_max_abs_diff=od, obs_median_abs_diff=odm,
        step1=dict(n=int(h.sum()), root_pos_err_m_median=float(root_err.median()),
                   root_pos_err_m_p90=float(root_err.quantile(0.9)),
                   root_pos_err_m_max=float(root_err.max()),
                   joint_err_rad_median=float(joint_err.median()),
                   joint_err_rad_max=float(joint_err.max())),
        obs_note="GPU obs = what env.reset() returned at the bank state (play cfg obs terms); CPU "
        "obs = the chain's at that control step",
        step1_note="GPU env.step with the CPU leap's action at that step vs the CPU's state one "
        "control step later (same trial, o + 1); one step of two different simulators",
    )  # fmt: skip
    if amps != 1.75:
        res.update(bank=bank_name, max_current=amps)
    if fixed_widths is not None:
        tiles = (x_far - origins[:, 0] - 0.5).cpu()  # geometry.ORIGIN_BACK: the near edge
        res.update(
            bank=bank_name,
            fixed_widths=list(fixed_widths),
            bank_widths=sorted(round(float(x), 4) for x in widths.tolist()),
            env_tile_widths=sorted({round(float(x), 3) for x in tiles.tolist()}),
            spawn_width_err_max=float((bank["width"][k] - tiles).abs().max()),
        )
    (src / "transplant_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=("build", "check"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--demo-2a5",
        action="store_true",
        help="step 1b-D (DEMO ONLY, sim only): E4 at 2.5 A -> landing_e4",
    )
    ap.add_argument("--landroll-r", action="store_true",
                    help="step 1b-R: 20 + 22.5 cm, feet / leg first -> landing_e3r")  # fmt: skip
    a = ap.parse_args()
    d = DEMO_2A5 if a.demo_2a5 else {}
    if a.landroll_r and a.mode == "build":
        build_mode(bank_name="landing_e3r", landroll_r=True)
    elif a.landroll_r:
        check_mode(a.device, src=STEP1B_R, bank_name="landing_e3r", fixed_widths=R_WIDTHS)
    elif a.mode == "build":
        build_mode(**d)
    else:
        check_mode(a.device, **{k: v for k, v in d.items() if k != "leap"})


if __name__ == "__main__":
    main()
