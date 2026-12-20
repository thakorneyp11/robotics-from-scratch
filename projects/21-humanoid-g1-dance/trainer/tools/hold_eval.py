"""The hold drill's pass check on CPU MuJoCo (the kit's engine): the share of one-leg stands from tick 215 that reach
tick 430 without the raised foot carrying over 5 N and without a fall. The averaged actor, no exploration noise, one
episode per world, pushes and sensor noise off. Two start sets: the guide's exact pose, and the same pose with small
joint (+-0.05 rad) and speed (+-0.1) offsets. For the stands that fail it also says which way the body had tipped: the
centre of mass at the end, from its place over the standing foot in the guide, in that foot's heading. "Balanced for" is the time until that
distance first passes 10 cm: well outside the foot, so later ticks are a topple with the raised foot pulled away. usage: python -m tools.hold_eval checkpoint.pt... [--worlds 256]"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from g1dance.env import HOLD_END, DanceEnv, EnvConfig
from g1dance.model import feet_place, support_offset
from g1dance.policy import Actor
from g1dance.reference import build_motion

parser = argparse.ArgumentParser()
parser.add_argument("checkpoints", nargs="+")
parser.add_argument("--worlds", type=int, default=256)
parser.add_argument(
    "--start",
    type=int,
    nargs="+",
    default=[215],
    help="start ticks; before 215 the raised foot may touch until then",
)
parser.add_argument("--short", action="store_true", help="one line per test")
parser.add_argument(
    "--ahead",
    type=float,
    help="the guide's centre of mass ahead of the ankle, m (default: what the first checkpoint's run used)",
)
parser.add_argument(
    "--first-path",
    action="store_true",
    help="the dance's path as it was before its heading was corrected: what the saved drills trained on",
)
parser.add_argument(
    "--json",
    type=Path,
    help="also add the shares to this file, keyed by run, checkpoint and start tick",
)
args = parser.parse_args()
shares = {}
config = Path(args.checkpoints[0]).parent / "config.json"
ran = json.loads(config.read_text())["env"] if config.exists() else {}
ahead = ran.get("lean_ahead", 0.0) if args.ahead is None else args.ahead
print(
    f"guide: {f'centre of mass {ahead * 100:.1f} cm ahead of the ankle' if ahead > 0 else 'lean-entry 40 as it is'}"
)
env = DanceEnv(
    EnvConfig(
        envs=args.worlds,
        pool=64,
        threads=8,
        seed=7,
        lean=True,
        lean_entry=40,
        balance_bonus=1.0,
        place_bonus=1.0,
        hold_drill=True,
        drill_start=min(args.start),
        lean_ahead=ahead,
        lean_left=ran.get("lean_left", 0.0075),
        flat_until=ran.get("flat_until", 0),
        land=tuple(ran.get("land", ())),
        touch_end=ran.get("touch_end", 430),
    ),
    build_motion(first_path=args.first_path),
)
every = torch.arange(args.worlds)
for path in args.checkpoints:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    actor = Actor(env.table, env.scale)
    own = actor.state_dict()
    if not torch.allclose(saved["average"]["table"], own["table"], atol=1e-4):
        raise SystemExit(
            f"{path} was trained on another pose table: try with or without --first-path"
        )
    actor.load_state_dict(
        {**saved["average"], **{k: own[k] for k in ("table", "scale", "sin", "cos")}}
    )
    actor.eval()
    print(f"{path}  std {saved['net']['log_std'].clamp(-3.5, 0).exp().mean():.4f}")
    for start, name, size in (
        (t, *k)
        for t in args.start
        for k in (("exact pose", 0.0), ("jittered", 1.0), ("jittered x2", 2.0))
    ):
        env.drill_from, env.drill_zero = (
            (start, start),
            float(start == 0),
        )  # tick 0: the kit's own standing start
        torch.manual_seed(7)
        env.reset(every)
        q, v = env.sim.qpos.clone(), env.sim.qvel.clone()
        q[:, 7:] += (torch.rand(args.worlds, 23) - 0.5) * 0.1 * size
        v += (torch.rand(args.worlds, 29) - 0.5) * 0.2 * size
        env.sim.set_state(every, q, v)
        end, how, tip = torch.zeros(args.worlds), [""] * args.worlds, np.zeros((args.worlds, 2))
        lost, shift, place = torch.full((args.worlds,), HOLD_END), {}, {}
        with torch.no_grad():
            for _ in range(HOLD_END - start):
                tick, pose = env.tick.clone(), env.sim.qpos.float().clone()
                _, done, terms = env.step(actor.act(env.observe()[0], env.table[tick]))
                sensors = (
                    env.sim.sensors.float()
                )  # still the ended step's: a reset does not touch them
                off = (
                    support_offset(sensors[:, env.com], sensors[:, env.sole], env.forward)[:, 0]
                    - env.ref_support[tick][:, 0]
                )
                live = torch.tensor([not h for h in how])
                now = int(tick[live][0]) if live.any() else -1
                if now in (
                    190,
                    201,
                    202,
                    215,
                ):  # the weight shift: every world still in its first episode is at this tick
                    side = (
                        support_offset(sensors[:, env.com], sensors[:, env.sole], env.forward)[
                            :, 0, 1
                        ]
                        * 100
                    )
                    force = sensors[:, env.touch].reshape(args.worlds, 2, -1).sum(-1)
                    shift[now] = (
                        side[live].median().item(),
                        env.ref_support[now, 0, 1].item() * 100,
                        (force[live, 1] / force[live].sum(-1).clamp(min=1)).median().item() * 100,
                        int(live.sum()),
                    )
                if now in (
                    300,
                    400,
                    429,
                ):  # the cross: the raised foot beside the standing one, against the guide
                    miss = (
                        feet_place(pose[:, 3:7], sensors[:, env.sole]) - env.ref_place[now]
                    ) * 100
                    place[now] = miss[live].median(0).values.tolist()
                lost = torch.where(
                    live & (off.norm(dim=-1) > 0.10) & (lost == HOLD_END), tick + 1, lost
                )
                for i in done.nonzero().flatten().tolist():
                    if not how[i]:
                        end[i], tip[i] = tick[i] + 1, off[i].numpy() * 100
                        how[i] = next(n for n in ("held", "touched", "fell") if terms[n][i] > 0)
        share = {n: sum(h == n for h in how) / args.worlds for n in ("held", "touched", "fell")}
        run = Path(path)
        shares.setdefault(f"{run.parent.name}/{run.stem.split('-')[-1]}", {}).setdefault(
            str(start), {}
        )[name] = [sum(h == "held" for h in how), args.worlds]
        print(
            f"  from tick {start}, {name}: HELD {share['held']:.1%}, raised foot touched {share['touched']:.1%}, fell {share['fell']:.1%}; median end tick {int(np.median(end))}",
            flush=True,
        )
        if start < 190 and shift:
            print(
                "    centre of mass left of the standing foot, cm (guide): "
                + ", ".join(
                    f"tick {t} {shift[t][0]:+.1f} ({shift[t][1]:+.1f})"
                    for t in (190, 202, 215)
                    if t in shift
                )
                + (
                    f"; right foot carries {shift[201][2]:.0f}% of the floor force at tick 201"
                    if 201 in shift
                    else ""
                )
                + f"; {min(v[3] for v in shift.values())} still up"
            )
        if place:
            print(
                "    raised foot from its place in the guide, cm (ahead, left): "
                + ", ".join(f"tick {t} {a:+.0f}, {b:+.0f}" for t, (a, b) in place.items())
            )
        if args.short:
            continue
        kept = np.minimum(lost.numpy(), end.numpy()) - start
        print(
            f"    survived {np.percentile(end.numpy() - start, (25, 50, 75)).astype(int)} ticks (quartiles); balanced for {np.percentile(kept, (25, 50, 75)).astype(int)}; within 10 cm to the end {np.mean(lost.numpy() >= HOLD_END) * 100:.1f}% of starts"
        )
        for n in ("touched", "fell"):
            t = tip[[h == n for h in how]]
            if len(t):
                side = np.where(
                    np.abs(t[:, 1]) >= np.abs(t[:, 0]),
                    np.where(t[:, 1] > 0, "left", "right"),
                    np.where(t[:, 0] > 0, "forward", "back"),
                )
                ways = ", ".join(
                    f"{w} {np.mean(side == w):.0%}" for w in ("right", "left", "forward", "back")
                )
                print(
                    f"    {n} ({len(t)}), body tipped: {ways}; median {np.median(t[:, 1]):+.1f} cm left, {np.median(t[:, 0]):+.1f} cm forward"
                )
env.sim.close()
if args.json:
    old = json.loads(args.json.read_text()) if args.json.exists() else {}
    for run, starts in shares.items():
        old.setdefault(run, {}).update(starts)
    args.json.write_text(json.dumps(old, indent=1) + "\n")
