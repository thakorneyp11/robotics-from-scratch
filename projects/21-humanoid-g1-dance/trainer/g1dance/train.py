"""PPO for the 80-input dance policy. Same command on this Mac (--device cpu) or a GPU (--device cuda:0)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from . import kit
from .env import ORACLE_SIZE, DanceEnv, EnvConfig
from .evaluate import held_out_suite, score, summary
from .export import export_onnx
from .model import AXES, DomainRanges
from .policy import Actor, ActorCritic
from .reference import build_motion

WALK_EVERY = 20  # --drill-walk: rounds between checks of the earliest start tick
RAMP_LR, RAMP_ROUNDS = (
    (1e-5, 1e-4),
    30,
)  # --gentle-init: the actor's learning-rate ceiling after the critic-only rounds


@dataclass(frozen=True)
class PPOConfig:
    horizon: int = 24
    epochs: int = 4
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.0005
    lr: float = 5e-4
    target_kl: float = 0.012
    warmup: float = 0.25  # share of training over which pushes and noise ramp up
    lr_max: float = 1e-3
    average: float = (
        0.98  # exported policy is a running average of the actor over about 50 iterations
    )


def collect(
    env: DanceEnv, net: ActorCritic, cfg: PPOConfig
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    oracle = bool(net.actor.oracle)
    names = ("obs", "truth", "tick", "action", "logp", "value", "reward", "done") + (
        ("extra",) if oracle else ()
    )
    keep: dict[str, list[torch.Tensor]] = {k: [] for k in names}
    stats: dict[str, float] = {}
    carried: list[torch.Tensor] = []
    with torch.no_grad():
        for _ in range(cfg.horizon):
            env.apply_pushes()
            obs, truth = env.observe()
            extra = env.oracle_obs() if oracle else None
            tick = env.tick.clone()
            row = env.table[tick]
            dist = net.distribution(obs, row, extra)
            action = dist.sample()
            value = net.value(truth, row)
            reward, done, terms = env.step(action, dist.mean)
            carry = torch.zeros_like(reward)
            if (
                env.cut_truth is not None
            ):  # a drill cut short: the critic's value stands in for the rest
                carry = cfg.gamma * net.value(env.cut_truth, env.table[env.cut_tick]) * env.cut
            carried.append(carry)
            for k, v in zip(
                keep,
                (
                    obs,
                    truth,
                    tick,
                    action,
                    dist.log_prob(action).sum(-1),
                    value,
                    reward,
                    done.float(),
                    extra,
                ),
            ):
                keep[k].append(v)
            for k, v in terms.items():
                stats[k] = stats.get(k, 0.0) + float(v.mean()) / cfg.horizon
        _, truth = env.observe()
        last = net.value(truth, env.table[env.tick])
    data = {k: torch.stack(v) for k, v in keep.items()}
    advantage, running = torch.zeros_like(data["reward"]), torch.zeros_like(last)
    for t in reversed(range(cfg.horizon)):
        alive = 1.0 - data["done"][t]
        following = last if t == cfg.horizon - 1 else data["value"][t + 1]
        delta = data["reward"][t] + carried[t] + cfg.gamma * following * alive - data["value"][t]
        running = delta + cfg.gamma * cfg.lam * alive * running
        advantage[t] = running
    data["ret"], data["adv"] = (
        advantage + data["value"],
        (advantage - advantage.mean()) / (advantage.std() + 1e-8),
    )
    stats["reward"] = float(data["reward"].mean())
    return {k: v.flatten(0, 1) for k, v in data.items()}, stats


def nudge_mask(stance: torch.Tensor, both_rolls: bool = False) -> torch.Tensor:
    """[ticks, 23]: 1 on the raised leg's hip roll and yaw (joints 1, 2 or 7, 8) on one-foot ticks, else 0. both_rolls:
    the standing leg's hip roll as well (joints 1 and 7 both, and the raised leg's yaw)."""
    mask = torch.zeros(len(stance), 23, device=stance.device)
    one = stance.sum(-1) == 1
    mask[:, [1, 2]] = (one & (stance[:, 0] == 0)).float()[:, None]
    mask[:, [7, 8]] = (one & (stance[:, 1] == 0)).float()[:, None]
    if both_rolls:
        mask[:, [1, 7]] = one.float()[:, None]
    return mask


def update(
    net: ActorCritic,
    optimizer: torch.optim.Optimizer,
    data: dict[str, torch.Tensor],
    table: torch.Tensor,
    cfg: PPOConfig,
    nudge: torch.Tensor | None = None,
    nudge_weight: float = 0.0,
    rollback: bool = False,
) -> dict[str, float]:
    """PPO epochs. The KL guard reads a minibatch's KL after the steps before it and steps once more before returning;
    with rollback it then puts back the weights from before this update (learning rate halved). Adam's moments are kept:
    they hold the gradient sizes just seen, and restoring them too repeats the same oversized step every round (e4c-h1).
    A parameter group may carry its own learning-rate ceiling and floor, "cap" and "floor" (gentle_optimizer)."""
    size, kls, losses = len(data["obs"]), [], []
    before = copy.deepcopy(net.state_dict()) if rollback else None
    for _ in range(cfg.epochs):
        for ids in torch.randperm(size, device=table.device).chunk(cfg.minibatches):
            row = table[data["tick"][ids]]
            dist = net.distribution(
                data["obs"][ids], row, data["extra"][ids] if "extra" in data else None
            )
            ratio_log = dist.log_prob(data["action"][ids]).sum(-1) - data["logp"][ids]
            ratio, adv = ratio_log.exp(), data["adv"][ids]
            policy_loss = -torch.min(
                ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv
            ).mean()
            value_loss = (net.value(data["truth"][ids], row) - data["ret"][ids]).square().mean()
            loss = policy_loss + value_loss - cfg.entropy * dist.entropy().sum(-1).mean()
            if (
                nudge_weight > 0
            ):  # supervised: the raised hip's mean output toward the guide's, on one-foot ticks
                m = nudge[data["tick"][ids]]
                gap = (dist.mean - row[:, :23] / net.actor.scale) * m
                loss = loss + nudge_weight * gap.square().sum(-1).sum() / m.sum().clamp(min=1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            kls.append(float((ratio.detach() - 1 - ratio_log.detach()).mean()))
            losses.append(float(value_loss.detach()))
            if kls[-1] > 6 * cfg.target_kl:  # stop a runaway update before it wrecks the policy
                if before:
                    net.load_state_dict(before)
                for group in optimizer.param_groups:
                    group["lr"] = max(group.get("floor", 5e-5), group["lr"] / 2)
                return {
                    "kl": kls[-1],
                    "value_loss": sum(losses) / len(losses),
                    "lr": optimizer.param_groups[0]["lr"],
                    "guard": 1,
                }
        kl = sum(kls[-cfg.minibatches :]) / cfg.minibatches
        for group in optimizer.param_groups:
            factor = 1 / 1.5 if kl > 2 * cfg.target_kl else 1.5 if kl < cfg.target_kl / 2 else 1.0
            group["lr"] = min(
                group.get("cap", cfg.lr_max), max(group.get("floor", 5e-5), group["lr"] * factor)
            )
        if kl > 4 * cfg.target_kl:
            break
    return {
        "kl": kls[-1],
        "value_loss": sum(losses) / len(losses),
        "lr": optimizer.param_groups[0]["lr"],
        "guard": 0,
    }


def update_critic(
    net: ActorCritic,
    optimizer: torch.optim.Optimizer,
    data: dict[str, torch.Tensor],
    table: torch.Tensor,
    cfg: PPOConfig,
) -> dict[str, float]:
    """The value loss alone, at the optimizer's learning rate: the actor and log_std get no gradient, so Adam skips them."""
    losses = []
    for _ in range(cfg.epochs):
        for ids in torch.randperm(len(data["obs"]), device=table.device).chunk(cfg.minibatches):
            loss = (
                (net.value(data["truth"][ids], table[data["tick"][ids]]) - data["ret"][ids])
                .square()
                .mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
    return {
        "kl": 0.0,
        "value_loss": sum(losses) / len(losses),
        "lr": optimizer.param_groups[0]["lr"],
        "guard": 0,
    }


def gentle_optimizer(net: ActorCritic, cfg: PPOConfig) -> torch.optim.Adam:
    """A fresh Adam with the actor (and log_std) in its own group, so its learning rate can be ramped. A checkpoint's own
    Adam state did not work: temple-lagb's second moments for the actor are so small that every first step overshot."""
    critic = {id(p) for p in net.critic.parameters()}
    return torch.optim.Adam(
        [
            {
                "params": [p for p in net.parameters() if id(p) not in critic],
                "lr": RAMP_LR[0],
                "cap": RAMP_LR[0],
                "floor": RAMP_LR[0] / 10,
            },
            {"params": list(net.critic.parameters()), "lr": cfg.lr, "cap": cfg.lr_max},
        ]
    )


def actor_cap(rounds: int, cfg: PPOConfig) -> float:
    """The actor's learning-rate ceiling this many rounds after the critic-only start: 1e-5 to 1e-4 over 30, then lr_max."""
    low, high = RAMP_LR
    return (
        low * (high / low) ** (max(0, rounds - 1) / RAMP_ROUNDS)
        if rounds <= RAMP_ROUNDS
        else cfg.lr_max
    )


@torch.no_grad()
def held_from(env: DanceEnv, actor: Actor, start: int) -> float:
    """Share of one-leg stands held to the drill's end from the guide's exact pose at tick `start`, without exploration
    noise, on the training simulator. Every world restarts afterwards."""
    kept = env.drill_from, env.drill_jitter, env.drill_zero, env.drill_walk
    env.drill_from, env.drill_jitter, env.drill_zero, env.drill_walk = (start, start), 0.0, 0.0, 0
    everyone = torch.arange(env.cfg.envs, device=env.device)
    env.reset(everyone)
    over, held = torch.zeros(env.cfg.envs, dtype=torch.bool, device=env.device), 0.0
    for _ in range(env.cfg.drill_end - start):
        _, done, terms = env.step(actor.act(env.observe()[0], env.table[env.tick]))
        held += float((terms["held"] * ~over).sum())
        over |= done
    env.drill_from, env.drill_jitter, env.drill_zero, env.drill_walk = kept
    env.reset(everyone)
    return held / env.cfg.envs


def widen(saved: dict[str, torch.Tensor], net: ActorCritic) -> dict[str, torch.Tensor]:
    """Fit an older checkpoint to a network with extra inputs. New inputs start with zero weight, so nothing changes."""
    state = net.state_dict()
    for name in ("actor.table", "actor.scale", "actor.sin", "actor.cos"):
        saved[name] = state[name]
    for name in state:
        if name.startswith(
            "actor.onorm."
        ):  # an oracle run started from a plain checkpoint: fresh oracle statistics
            saved[name] = state[name]
    for norm in ("actor.norm", "critic_norm"):
        for key, fill in (("mean", 0.0), ("var", 1.0)):
            old, new = saved[f"{norm}.{key}"], state[f"{norm}.{key}"]
            saved[f"{norm}.{key}"] = torch.cat([old, new.new_full((len(new) - len(old),), fill)])
    blocks = {
        "actor.net.0.weight": (80, 80),
        "critic.0.weight": (saved["_critic"], len(state["critic_norm.mean"])),
    }
    for name, (old_size, new_size) in blocks.items():
        old, new = saved[name], torch.zeros_like(state[name])
        new[:, :old_size] = old[:, :old_size]
        rest = old.shape[1] - old_size
        new[:, new_size : new_size + rest] = old[:, old_size:]
        saved[name] = new
    saved.pop("_critic")
    return saved


def check(actor: Actor, env: DanceEnv, out: Path, tag: str) -> dict:
    """Export this checkpoint and score it exactly as the organizers would."""
    frozen = Actor(env.table.cpu(), env.scale.cpu(), oracle=actor.oracle, lead=env.lead)
    frozen.load_state_dict({k: v.detach().cpu().clone() for k, v in actor.state_dict().items()})
    public = kit.runner().read(kit.kit_dir() / "practice.json")["scenarios"]
    if actor.oracle:
        # An oracle cannot be exported to the 80-input ONNX: it is scored through the band wrapper on the same suites.
        from .band import oracle_score

        frozen.eval()
        return {
            "onnx": None,
            "public": summary(oracle_score(frozen, public)),
            "held_out": summary(oracle_score(frozen, held_out_suite(2))),
        }
    path = out / f"policy-{tag}.onnx"
    export_onnx(frozen, path)
    return {
        "onnx": path.name,
        "public": summary(score(path, public)),
        "held_out": summary(score(path, held_out_suite(2))),
    }


def train(args: argparse.Namespace) -> None:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    started_from = (
        args.init
    )  # a resumed fine-tune keeps full difficulty and its recorded starting weights
    if args.resume and not args.init and (out / "config.json").exists():
        prior = json.loads((out / "config.json").read_text()).get("init")
        started_from = None if prior in (None, "None") else prior
    cfg = PPOConfig(lr=args.lr, lr_max=max(args.lr, args.lr_max))
    env = DanceEnv(
        EnvConfig(
            envs=args.envs,
            device=args.device,
            threads=args.threads,
            pool=args.pool,
            seed=args.seed,
            turn=args.turn,
            official_start_fraction=args.official_fraction,
            start_zero=args.start_zero,
            start_only=args.start_only,
            start_late=args.start_late,
            cut_at=args.cut_at,
            bias_fraction=args.bias_fraction,
            bias_top=args.bias_top,
            delay_fraction=args.delay_fraction,
            delay_max=args.delay_max,
            delay_fresh=args.delay_fresh,
            start_jitter_fraction=args.start_jitter_fraction,
            lag_fraction=args.lag_fraction,
            ramp_all=args.ramp_all,
            push_scale=args.push_scale,
            noise_level=args.noise_level,
            noise_share=args.noise_share,
            push_level=args.push_level,
            push_share=args.push_share,
            touch_ticks=args.touch_ticks,
            upright_bonus=args.upright_bonus,
            upright_window=tuple(args.upright_window),
            bank=str(args.bank or ""),
            bank_starts=args.bank_starts,
            bank_cut=args.bank_cut,
            soft_bonus=args.soft_bonus,
            soft_window=tuple(args.soft_window),
            ease_bonus=args.ease_bonus,
            turn_bonus=args.turn_bonus,
            turn_window=tuple(args.turn_window),
            turn_weights=tuple(args.turn_weights),
            turn_joints=args.turn_joints,
            lead=str(args.lead or ""),
            entry_fraction=args.entry_fraction,
            entry_top=args.entry_top,
            kick_fraction=args.kick_fraction,
            kick_top=args.kick_top,
            support_fraction=args.support_fraction,
            support_top=args.support_top,
            lift_weight=args.lift_weight,
            plant_cost=args.plant_cost,
            plant_height=args.plant_height,
            plant_quiet=args.plant_quiet,
            smooth=args.smooth,
            smooth_max=args.smooth_max,
            plant_band=args.plant_band,
            down_cost=args.down_cost,
            label_cost=args.label_cost,
            label_low=args.label_low,
            pose_cost=args.pose_cost,
            cross_cost=args.cross_cost,
            cross_bonus=args.cross_bonus,
            balance_bonus=args.balance_bonus,
            hold_drill=args.hold_drill,
            drill_start=args.drill_start,
            drill_last=args.drill_last,
            drill_end=args.drill_end,
            touch_end=args.touch_end,
            drill_stand_share=args.drill_stand_share,
            drill_zero_share=args.drill_zero_share,
            balance_from=args.balance_from,
            lean_ahead=args.lean_ahead,
            lean_left=args.lean_left,
            flat_until=args.flat_until,
            land=tuple(args.land),
            place_bonus=args.place_bonus,
            place_width=args.place_width,
            place_height=args.place_height,
            place_from=(args.place_window or (215, 0))[0],
            place_end=args.place_window[1] if args.place_window else args.place_end,
            window_starts=args.window_starts,
            land_starts=args.land_starts,
            calm_starts=args.calm_starts,
            leave_end=args.leave_end,
            stand_cost=args.stand_cost,
            tip_quiet=args.tip_quiet,
            ladder_fraction=args.ladder_fraction,
            ladder_pool=args.pool,
            ladder_zero=args.ladder_zero,
            ladder_band=tuple(args.ladder_band or (0.0, 3.0)),
            ladder_short=args.ladder_short,
            calm_plain=args.calm_plain,
            foot_bonus=args.foot_bonus,
            foot_width=args.foot_width,
            foot_end=args.foot_end,
            pump_cost=args.pump_cost,
            lean=args.lean,
            lean_entry=args.lean_entry,
            assist=args.assist,
            domain=DomainRanges(
                hard=(args.hard[0], args.hard[1]),
                hard_fraction=args.hard_fraction,
                clip_top=args.clip_top,
            ),
        ),
        build_motion(),
    )
    if args.plant_cost > 0 and args.lift_weight <= 0:
        raise SystemExit(
            "--plant-cost needs --lift-weight (the reference sole heights are built with it)"
        )
    if args.gentle_init > 0 and not (args.init or args.resume):
        raise SystemExit("--gentle-init needs --init (or --resume of a run that used it)")
    if args.drill_walk and (
        not args.hold_drill or args.drill_stand_share > 0 or args.drill_zero_share > 0
    ):
        raise SystemExit(
            "--drill-walk needs --hold-drill, and places all the starts itself (no --drill-stand-share or --drill-zero-share)"
        )
    if args.oracle and not env.extra:
        raise SystemExit(
            "--oracle needs the bias or delay settings on, so the env tracks the outputs it hands the oracle"
        )
    net = ActorCritic(
        env.table,
        env.scale,
        env.observe()[1].shape[1],
        oracle=ORACLE_SIZE if args.oracle else 0,
        lead=env.lead,
    ).to(env.device)
    optimizer = (
        gentle_optimizer(net, cfg)
        if args.gentle_init > 0
        else torch.optim.Adam(net.parameters(), lr=cfg.lr)
    )
    start, best = 0, -1.0
    if args.resume:
        saved = torch.load(args.resume, map_location=env.device, weights_only=True)
        net.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best = saved["iteration"], saved["best"]
    if args.init:
        whole = torch.load(args.init, map_location=env.device, weights_only=True)
        saved = whole["net"]
        if args.gentle_init > 0:  # the exported (averaged) actor
            saved = {**saved, **{f"actor.{k}": v for k, v in whole["average"].items()}}
        net.load_state_dict(widen({**saved, "_critic": len(saved["critic_norm.mean"])}, net))
    if args.std_start > 0 and not args.resume:
        net.log_std.data.fill_(math.log(args.std_start))
    average = copy.deepcopy(net.actor)
    if args.resume and "average" in saved:
        average.load_state_dict(saved["average"])
    (out / "config.json").write_text(
        json.dumps(
            {
                "ppo": asdict(cfg),
                "env": asdict(env.cfg),
                "round": kit.round_id(),
                "iterations": args.iterations,
                "init": str(started_from),
                "axes": AXES,
                "oracle": ORACLE_SIZE if args.oracle else 0,
                "ramp": [args.ramp_from, args.ramp_rounds],
                "ladder_rounds": args.ladder_rounds,
                "assist_rounds": args.assist_rounds,
                "drill_jitter": args.drill_jitter,
            },
            indent=1,
        )
    )
    log, began = (out / "log.jsonl").open("a"), time.time()
    if start == 0:
        # Round 0: the starting weights, exported and scored before the first update, so every run has a baseline.
        evaluation = check(average, env, out, "00000")
        torch.save(
            {
                "net": net.state_dict(),
                "average": average.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iteration": 0,
                "best": best,
                "score": evaluation["held_out"]["technical"],
            },
            out / "checkpoint-00000.pt",
        )
        line = {
            "it": 0,
            "minutes": round((time.time() - began) / 60, 4),
            "steps_m": 0.0,
            "eval": evaluation,
        }
        log.write(json.dumps(line) + "\n")
        log.flush()
        print(json.dumps(line), flush=True)
    first = [p.detach().clone() for p in net.actor.net.parameters()]
    for it in range(start + 1, args.iterations + 1):
        env.difficulty = (
            1.0 if started_from else min(1.0, it / max(1.0, cfg.warmup * args.iterations))
        )
        env.assist_scale = max(0.0, 1 - (it - 1) / max(1, args.assist_rounds))
        if (
            args.ramp_rounds > 0
        ):  # an --init run eased in: pushes and noise from ramp_from to full over ramp_rounds
            env.difficulty = min(1.0, args.ramp_from + (1 - args.ramp_from) * it / args.ramp_rounds)
        if (
            args.ladder_fraction > 0 and not args.ladder_band
        ):  # the ladder's top: from Hard (1) to Extreme (3)
            env.ladder_top = 1 + 2 * min(1.0, it / max(1, args.ladder_rounds))
        env.drill_jitter = (
            args.drill_jitter[0]
            + (args.drill_jitter[1] - args.drill_jitter[0]) * it / args.iterations
        )
        if args.drill_walk and env.drill_walk == 0:
            env.drill_walk = args.drill_walk[0]
            env.reset(torch.arange(args.envs, device=env.device))
        data, stats = collect(env, net, cfg)
        hold = (
            it <= args.gentle_init
        )  # --gentle-init: the actor (its input statistics too) waits for the critic
        if not hold:
            net.actor.norm.update(data["obs"])
            if "extra" in data:
                net.actor.onorm.update(data["extra"])
        net.critic_norm.update(data["truth"])
        if hold:
            stats |= update_critic(net, optimizer, data, env.table, cfg)
        else:
            if args.gentle_init > 0:
                cap = actor_cap(it - args.gentle_init, cfg)
                optimizer.param_groups[0].update(cap=cap, floor=min(1e-5, cap / 10))
            stats |= update(
                net,
                optimizer,
                data,
                env.table,
                cfg,
                nudge_mask(env.stance, args.nudge_rolls),
                args.guide_nudge,
                rollback=args.gentle_init > 0,
            )
        with torch.no_grad():
            for mean, new in zip(average.state_dict().values(), net.actor.state_dict().values()):
                mean.lerp_(new, 1 - cfg.average)
        if (
            args.gentle_init > 0
        ):  # how far the actor's weights are from this process's start, as a share of their size
            stats["moved"] = float(
                (
                    sum((p - q).square().sum() for p, q in zip(net.actor.net.parameters(), first))
                    / sum(q.square().sum() for q in first)
                ).sqrt()
            )
        if args.drill_walk:
            if it % WALK_EVERY == 0:
                stats["walk_held"] = held_from(env, average, env.drill_walk)
                if stats["walk_held"] >= 0.5 and env.drill_walk > args.drill_walk[1]:
                    env.drill_walk = max(args.drill_walk[1], env.drill_walk - 10)
                    env.reset(torch.arange(args.envs, device=env.device))
            stats["walk"] = env.drill_walk
        stats |= {
            "it": it,
            "minutes": (time.time() - began) / 60,
            "std": float(net.log_std.exp().mean()),
            "steps_m": it * args.envs * cfg.horizon / 1e6,
        }
        if it % args.eval_every == 0 or it == args.iterations:
            stats["eval"] = check(average, env, out, f"{it:05d}")
            value = stats["eval"]["held_out"]["technical"]
            best = max(best, value)
            torch.save(
                {
                    "net": net.state_dict(),
                    "average": average.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "iteration": it,
                    "best": best,
                    "score": value,
                },
                out / f"checkpoint-{it:05d}.pt",
            )
        line = {
            k: round(v, 7 if k in ("lr", "moved") else 4) if isinstance(v, float) else v
            for k, v in stats.items()
        }
        log.write(json.dumps(line) + "\n")
        log.flush()
        if it % 10 == 0 or "eval" in stats:
            print(json.dumps(line), flush=True)
    env.sim.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--pool", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=4000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", type=Path, help="continue the same run")
    parser.add_argument(
        "--gentle-init",
        type=int,
        default=0,
        metavar="ROUNDS",
        help="with --init: start from the checkpoint's averaged actor with a fresh optimizer, train only the critic for this many rounds, ramp the actor's learning rate from 1e-5 to 1e-4 over the next 30, and undo an update whose KL guard fires",
    )
    parser.add_argument(
        "--init", type=Path, help="start a new run from another run's weights, at full difficulty"
    )
    parser.add_argument(
        "--official-fraction",
        type=float,
        default=0.35,
        help="share of resets that use an official start",
    )
    parser.add_argument(
        "--start-only",
        type=int,
        default=-1,
        help="every official start is the one at this tick (0 or a pose start's); -1 keeps the shares",
    )
    parser.add_argument(
        "--start-late",
        action="store_true",
        help="official starts are those at ticks 680 and 1028, half each",
    )
    parser.add_argument(
        "--cut-at",
        type=int,
        default=0,
        help="every episode stops at this tick, bootstrapped; 0 = play to the end",
    )
    parser.add_argument(
        "--start-zero",
        type=float,
        default=0.0,
        help="share of official starts at tick 0; 0 keeps the default",
    )
    parser.add_argument(
        "--turn", action="store_true", help="turn to the dance heading during the opening stand"
    )
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lr-max", type=float, default=1e-3)
    parser.add_argument(
        "--bias-fraction",
        type=float,
        default=0.0,
        help="share of episodes with a constant sensor bias",
    )
    parser.add_argument("--bias-top", type=float, default=0.03)
    parser.add_argument(
        "--delay-fraction",
        type=float,
        default=0.0,
        help="share of episodes with a 1 to --delay-max tick delay",
    )
    parser.add_argument("--delay-max", type=int, default=2)
    parser.add_argument("--delay-fresh", type=float, default=0.5)
    parser.add_argument(
        "--start-jitter-fraction",
        type=float,
        default=0.0,
        help="share of mid-dance starts that are disturbed",
    )
    parser.add_argument(
        "--lag-fraction",
        type=float,
        default=0.0,
        help="Temple: share of episodes with one-tick sensor lag",
    )
    parser.add_argument(
        "--entry-fraction",
        type=float,
        default=0.0,
        help="Temple: share of official starts in the entry stance",
    )
    parser.add_argument("--entry-top", type=float, default=1.3)
    parser.add_argument(
        "--kick-fraction",
        type=float,
        default=0.0,
        help="Temple: share of official starts with the transition kick",
    )
    parser.add_argument("--kick-top", type=float, default=0.08)
    parser.add_argument(
        "--support-fraction",
        type=float,
        default=0.0,
        help="Temple: share of official starts with fading support",
    )
    parser.add_argument("--support-top", type=float, default=0.08)
    parser.add_argument(
        "--hard",
        type=float,
        nargs=2,
        default=[0.80, 1.40],
        help="difficulty range of hard worlds (1 = Practice B)",
    )
    parser.add_argument(
        "--hard-fraction",
        type=float,
        default=0.65,
        help="share of the plain worlds in the --hard range; the rest are calm to mild",
    )
    parser.add_argument(
        "--clip-top",
        type=float,
        default=0.0,
        help="widen each setting's limit to its value at this difficulty; 0 is off",
    )
    parser.add_argument(
        "--plant-cost",
        type=float,
        default=0.0,
        help="cost per tick for a foot down where the reference has it up; needs --lift-weight",
    )
    parser.add_argument(
        "--smooth-max",
        type=float,
        default=0.0,
        help="extra cost on the largest single-joint output change per tick (squared)",
    )
    parser.add_argument(
        "--label-cost",
        type=float,
        default=0.0,
        help="with --plant-cost: cost for a foot in contact the reference labels off while its sole is low and the other foot is labelled down",
    )
    parser.add_argument(
        "--label-low",
        action="store_true",
        help="with --label-cost: only where the reference sole is under 3 cm",
    )
    parser.add_argument(
        "--tip-quiet",
        type=float,
        default=0.0,
        help="with --plant-cost: waive the plant cost while |projected gravity y - guide's| exceeds this",
    )
    parser.add_argument(
        "--stand-cost",
        type=float,
        default=0.0,
        help="one-foot ticks: cost on the standing ankle's pitch and roll distance from the guide beyond 3 deg (this much at 9.5 deg)",
    )
    parser.add_argument(
        "--pose-cost",
        type=float,
        default=0.0,
        help="one-foot ticks: cost on the 12 leg joints' mean distance from the guide beyond 5 deg (this much at 9.5 deg)",
    )
    parser.add_argument(
        "--nudge-rolls",
        action="store_true",
        help="with --guide-nudge: both hip rolls (and the raised leg's hip yaw) on one-foot ticks",
    )
    parser.add_argument(
        "--guide-nudge",
        type=float,
        default=0.0,
        help="supervised loss weight: the raised hip's roll and yaw mean output toward the guide on one-foot ticks (0 off)",
    )
    parser.add_argument(
        "--cross-bonus",
        type=float,
        default=0.0,
        help="one-foot ticks: bonus W * (1.0 near(raised hip yaw) + 0.4 near(raised hip roll)) against the guide, 30 deg wide",
    )
    parser.add_argument(
        "--balance-bonus",
        type=float,
        default=0.0,
        help="one-foot ticks: bonus W * (0.5 clamp(1 - d/0.25 m) + 0.5 exp(-(d/0.04 m)^2)), d = the centre of mass's horizontal distance from its place over the standing foot in the guide",
    )
    parser.add_argument(
        "--hold-drill",
        action="store_true",
        help="practise only the first one-leg stand: guide pose at ticks 215-400, to tick 430, a fall, or 5 N on the raised foot",
    )
    parser.add_argument(
        "--foot-bonus",
        type=float,
        default=0.0,
        help="ticks 202-523: bonus W * clamp(1 - |feet gap - guide feet gap| / 0.30 m, 0, 1), sideways in the pelvis frame (needs --lift-weight)",
    )
    parser.add_argument(
        "--place-bonus",
        type=float,
        default=0.0,
        help="ticks 215-434: pay up to this much for the raised foot being at its place beside the standing one in the guide, forward and sideways",
    )
    parser.add_argument(
        "--place-window",
        type=int,
        nargs=2,
        help="with --place-bonus: first and last tick it pays, instead of 215 and --place-end (450 1207: the heel-to-toe stance)",
    )
    parser.add_argument(
        "--window-starts",
        type=float,
        default=0.0,
        help="with --place-bonus: share of episodes starting in the guide's pose at a tick of --place-window",
    )
    parser.add_argument(
        "--calm-starts",
        type=float,
        default=0.0,
        help="with --window-starts: share of those episodes with no disturbance at all",
    )
    parser.add_argument(
        "--leave-end",
        type=float,
        default=0.0,
        metavar="M",
        help="with --calm-starts: those episodes end once the right sole is this far from its place beside the left one",
    )
    parser.add_argument(
        "--land-starts",
        type=float,
        default=0.0,
        help="part of --window-starts: share of episodes starting in the crossed landing guide, ticks 440 to 524",
    )
    parser.add_argument(
        "--place-width",
        type=float,
        default=0.50,
        help="with --place-bonus: the distance (m) where it reaches 0",
    )
    parser.add_argument(
        "--place-height",
        action="store_true",
        help="with --place-bonus: the foot's height counts too",
    )
    parser.add_argument(
        "--place-end", type=int, default=434, help="with --place-bonus: the last tick it pays on"
    )
    parser.add_argument(
        "--foot-width",
        type=float,
        default=0.30,
        help="with --foot-bonus: gap error (m) where the bonus reaches 0",
    )
    parser.add_argument(
        "--foot-end",
        type=int,
        default=523,
        help="with --foot-bonus: last tick of the window, from 202",
    )
    parser.add_argument(
        "--cross-cost",
        type=float,
        default=0.0,
        help="one-foot ticks: cost on the raised leg's hip yaw and roll mean distance from the guide beyond 5 deg (this much at 9.5 deg)",
    )
    parser.add_argument(
        "--pump-cost",
        type=float,
        default=0.0,
        help="one-foot ticks: cost per rad/s of the standing leg's mean joint speed beyond the guide's",
    )
    parser.add_argument(
        "--down-cost",
        type=float,
        default=0.0,
        help="with --plant-cost: cost for a foot up where the reference has it down",
    )
    parser.add_argument(
        "--plant-band",
        action="store_true",
        help="with --plant-height: also charge height above the reference",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.0,
        help="extra cost on output change per tick, outside the cost clamp; 0 is off",
    )
    parser.add_argument(
        "--plant-quiet",
        action="store_true",
        help="--plant-cost waived for 40 ticks after a push or an episode start",
    )
    parser.add_argument(
        "--plant-height",
        action="store_true",
        help="--plant-cost charges the share of the reference sole height not reached",
    )
    parser.add_argument(
        "--lift-weight", type=float, default=0.0, help="Temple foot-lift reward weight; 0 is off"
    )
    parser.add_argument(
        "--assist",
        type=float,
        default=0.0,
        help="upward pelvis force on one-foot ticks, share of weight",
    )
    parser.add_argument(
        "--assist-rounds", type=int, default=1000, help="rounds over which --assist fades to zero"
    )
    parser.add_argument(
        "--lean",
        action="store_true",
        help="guide motion with a one-leg stance the ankle can hold (lean.py)",
    )
    parser.add_argument(
        "--drill-start",
        type=int,
        default=215,
        help="with --hold-drill: first start tick (before 215 both feet may be down)",
    )
    parser.add_argument(
        "--drill-last", type=int, default=400, help="with --hold-drill: last start tick"
    )
    parser.add_argument(
        "--touch-end",
        type=int,
        default=430,
        help="with --hold-drill: from this tick on the raised foot may touch down",
    )
    parser.add_argument(
        "--drill-end",
        type=int,
        default=430,
        help="with --hold-drill: the tick an episode ends at (past 430 the raised foot may land)",
    )
    parser.add_argument(
        "--drill-stand-share",
        type=float,
        default=0.0,
        help="with --hold-drill: share of starts placed exactly at tick 215",
    )
    parser.add_argument(
        "--drill-zero-share",
        type=float,
        default=0.0,
        help="with --hold-drill: share of starts that are the kit's standing start at tick 0",
    )
    parser.add_argument(
        "--drill-walk",
        type=int,
        nargs=2,
        metavar=("FROM", "TO"),
        help="with --hold-drill: 70%% of starts in a 10-tick range beginning at FROM, which moves 10 ticks earlier each time its first tick holds at least half of exact starts, down to TO; the rest over ticks 190-215",
    )
    parser.add_argument(
        "--drill-jitter",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("FIRST", "LAST"),
        help="with --hold-drill: size of the random start offsets, growing linearly over the run; 1 is +-0.05 rad a joint and +-0.1 in speed, as tools/hold_eval.py tests",
    )
    parser.add_argument(
        "--balance-from",
        type=int,
        default=0,
        help="with --balance-bonus: also pay it over the left foot from this tick until the first stand",
    )
    parser.add_argument(
        "--lean-ahead",
        type=float,
        default=0.0,
        help="with --lean: the first stand's centre of mass this far ahead of the standing ankle, m (0 = leave the guide)",
    )
    parser.add_argument(
        "--lean-left",
        type=float,
        default=0.0075,
        help="with --lean-ahead: and this far to its left, m",
    )
    parser.add_argument(
        "--flat-until",
        type=int,
        default=0,
        help="with --lean-ahead: keep the guide's right sole on the floor up to this tick",
    )
    parser.add_argument(
        "--land",
        type=int,
        nargs=2,
        default=(),
        metavar=("DOWN", "HOLD"),
        help="with --lean-ahead: the guide's right foot is down from tick DOWN and its left foot stays down until tick HOLD after the first stand",
    )
    parser.add_argument(
        "--lean-entry",
        type=int,
        default=0,
        help="with --lean: ticks before lift-off over which the weight moves onto the stance foot (0 = first version)",
    )
    parser.add_argument(
        "--ramp-from",
        type=float,
        default=0.3,
        help="with --ramp-rounds: starting share of pushes and noise",
    )
    parser.add_argument(
        "--bank", type=Path, help="npz of states another policy's kit runs ended in (bank.py)"
    )
    parser.add_argument(
        "--bank-cut",
        type=int,
        default=0,
        help="with --bank-starts: those episodes stop at this tick (bootstrapped); not with --ladder-short",
    )
    parser.add_argument(
        "--bank-starts",
        type=float,
        default=0.0,
        help="with --bank: share of episodes starting in one of them",
    )
    parser.add_argument(
        "--soft-bonus",
        type=float,
        default=0.0,
        help="pay up to this much per tick of --soft-window for small command changes and joint speeds (the mean output, not the sampled one)",
    )
    parser.add_argument(
        "--ease-bonus",
        type=float,
        default=0.0,
        help="pay up to this much per tick of --soft-window for lowering the right foot at under 0.3 m/s",
    )
    parser.add_argument(
        "--soft-window", type=int, nargs=2, default=(440, 520), metavar=("FIRST", "LAST")
    )
    parser.add_argument(
        "--turn-bonus",
        type=float,
        default=0.0,
        help="with --place-bonus: pay up to this much per tick of --turn-window for the left foot and the pelvis turning only as the dance does, from the episode's start",
    )
    parser.add_argument(
        "--turn-window", type=int, nargs=2, default=(430, 1207), metavar=("FIRST", "LAST")
    )
    parser.add_argument(
        "--turn-weights",
        type=float,
        nargs="+",
        default=(0.7, 0.3, 0.0),
        help="foot, pelvis, torso; with --turn-joints also the raised right hip pitch and knee",
    )
    parser.add_argument(
        "--lead",
        type=Path,
        help="npz of per-tick joint command offsets added to the policy's output, and exported with it",
    )
    parser.add_argument(
        "--turn-joints",
        action="store_true",
        help="read pelvis and torso as the left hip yaw and waist yaw joint errors",
    )
    parser.add_argument("--push-scale", type=float, default=1.0, help="every push times this")
    parser.add_argument(
        "--noise-level",
        type=float,
        default=0.0,
        help="sensor noise (rad) of --noise-share of the episodes, the rest even from 0 to half of it (Practice A is 0.012); 0 keeps each world's own",
    )
    parser.add_argument("--noise-share", type=float, default=0.7)
    parser.add_argument(
        "--push-level",
        type=float,
        default=0.0,
        help="push speed (m/s) of --push-share of the episodes, the rest even from 0 to it (Practice A is 0.13); 0 keeps each world's own",
    )
    parser.add_argument("--push-share", type=float, default=0.5)
    parser.add_argument(
        "--upright-bonus",
        type=float,
        default=0.0,
        help="at most this per tick for a body lean (fore-aft, sideways) like the guide's, inside --upright-window",
    )
    parser.add_argument("--upright-window", type=int, nargs=2, default=(260, 430))
    parser.add_argument(
        "--touch-ticks",
        type=int,
        default=0,
        help="with --hold-drill: the raised foot may come down for this many ticks in a row without ending the episode; place, soft and turn bonuses pay only while it is up",
    )
    parser.add_argument(
        "--ramp-all",
        action="store_true",
        help="with --ramp-rounds: the bias, delay and lag shares ramp too",
    )
    parser.add_argument(
        "--ramp-rounds",
        type=int,
        default=0,
        help="ramp pushes and noise to full over this many rounds; 0 is off",
    )
    parser.add_argument(
        "--ladder-fraction",
        type=float,
        default=0.0,
        help="share of episodes on the official-style ladder, one level for every setting from Baseline to Extreme (model.LADDER)",
    )
    parser.add_argument(
        "--ladder-zero",
        type=float,
        default=0.0,
        help="with --ladder-fraction: share of ladder episodes from the standing start; 0 keeps the default",
    )
    parser.add_argument(
        "--ladder-band",
        type=float,
        nargs=2,
        help="with --ladder-fraction: levels drawn evenly from this band from round 1, no ramp (1 2 is Hard to Severe)",
    )
    parser.add_argument(
        "--calm-plain",
        action="store_true",
        help="with --ladder-fraction: the episodes off the ladder are calm (no pushes, kick, noise, bias, delay or lag)",
    )
    parser.add_argument(
        "--ladder-short",
        type=float,
        default=0.0,
        help="with --ladder-fraction: share of its standing starts that play only ticks 0 to 200",
    )
    parser.add_argument(
        "--std-start",
        type=float,
        default=0.0,
        help="with --init: exploration reset to this at round 0; 0 keeps the loaded one",
    )
    parser.add_argument(
        "--ladder-rounds",
        type=int,
        default=600,
        help="with --ladder-fraction: rounds over which its top goes from Hard to Extreme",
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="hand the actor the 114 hidden values (a diagnostic, never exported)",
    )
    train(parser.parse_args())


if __name__ == "__main__":
    main()
