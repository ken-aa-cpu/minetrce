"""Online Closed-Loop Emergent PPO using Player-Journey Knowledge Curriculum & Intrinsic Curiosity."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

from mc_ai.env.eval_novice import load_policy
from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.spec.knowledge_curriculum import IntrinsicCuriosityRewarder, get_knowledge_era
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    GoalPacket,
    GoalType,
    SkillExpert,
    decode_action,
    observation_to_tensors,
)

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"
DEFAULT_CKPT = MC_AI_ROOT / "checkpoints" / "minetrce-foundation-v1.pt"
DEFAULT_OUT = MC_AI_ROOT / "checkpoints" / "minetrce-foundation-v1-rl1.pt"
DEFAULT_METRICS = MC_AI_ROOT / "checkpoints" / "emergent_ppo_era1_metrics.json"


def _prep_seq_batch(seq_list: List[Dict[str, np.ndarray]], device: torch.device) -> Dict[str, torch.Tensor]:
    batch = {
        k: torch.from_numpy(np.stack([item[k] for item in seq_list], axis=0)).unsqueeze(0).to(device)
        for k in seq_list[0]
    }
    for int_key in (
        "voxels", "entity_types", "hotbar_items", "inv_summary_ids",
        "goal_type", "goal_target_item", "goal_target_block", "goal_target_entity",
        "mc_version_id", "preferred_expert",
    ):
        batch[int_key] = batch[int_key].long()
    return batch


def _eval_action_dist(
    out: Dict[str, torch.Tensor],
    actions: Dict[str, torch.Tensor] | None = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = -1 if out["movement_logits"].ndim == 3 else slice(None)
    m_logits = out["movement_logits"][:, idx] if out["movement_logits"].ndim == 3 else out["movement_logits"]
    y_logits = out["dyaw_logits"][:, idx] if out["dyaw_logits"].ndim == 3 else out["dyaw_logits"]
    p_logits = out["dpitch_logits"][:, idx] if out["dpitch_logits"].ndim == 3 else out["dpitch_logits"]
    a_logits = out["attack_logits"][:, idx] if out["attack_logits"].ndim == 3 else out["attack_logits"]
    u_logits = out["use_logits"][:, idx] if out["use_logits"].ndim == 3 else out["use_logits"]
    h_logits = out["hotbar_logits"][:, idx] if out["hotbar_logits"].ndim == 3 else out["hotbar_logits"]
    v_raw = out["value"]
    if v_raw.ndim == 3:
        vals = v_raw[:, -1, 0]
    elif v_raw.ndim == 2:
        vals = v_raw[:, -1]
    else:
        vals = v_raw.reshape(-1)

    d_move = Bernoulli(logits=m_logits.float())
    d_yaw = Categorical(logits=y_logits.float())
    d_pitch = Categorical(logits=p_logits.float())
    d_atk = Categorical(logits=a_logits.float())
    d_use = Categorical(logits=u_logits.float())
    d_hb = Categorical(logits=h_logits.float())

    if actions is None:
        sampled = {
            "move": d_move.sample(),
            "yaw": d_yaw.sample(),
            "pitch": d_pitch.sample(),
            "atk": d_atk.sample(),
            "use": d_use.sample(),
            "hb": d_hb.sample(),
        }
    else:
        sampled = actions

    log_prob = (
        d_move.log_prob(sampled["move"]).sum(dim=-1)
        + d_yaw.log_prob(sampled["yaw"])
        + d_pitch.log_prob(sampled["pitch"])
        + d_atk.log_prob(sampled["atk"])
        + d_use.log_prob(sampled["use"])
        + d_hb.log_prob(sampled["hb"])
    )
    entropy = (
        d_move.entropy().sum(dim=-1)
        + d_yaw.entropy()
        + d_pitch.entropy()
        + d_atk.entropy()
        + d_use.entropy()
        + d_hb.entropy()
    )
    return sampled, log_prob, entropy, vals


def _setup_era_rollout(
    env: HeadlessMCEnv,
    era_id: int,
    pos: Tuple[float, float, float],
    rng: random.Random,
) -> None:
    if era_id == 2:
        env.send_command("item replace entity ai_bot hotbar.0 with minecraft:stone_pickaxe 1")
        env.send_command("item replace entity ai_bot hotbar.1 with minecraft:torch 16")
        env.send_command("item replace entity ai_bot hotbar.2 with minecraft:cooked_beef 16")
    elif era_id == 3:
        env.send_command("time set 18000")
        env.send_command("item replace entity ai_bot hotbar.0 with minecraft:iron_sword 1")
        env.send_command("item replace entity ai_bot hotbar.1 with minecraft:iron_pickaxe 1")
        env.send_command("item replace entity ai_bot hotbar.2 with minecraft:cooked_beef 16")
        px, py, pz = pos
        for _ in range(rng.choice([1, 2])):
            mob = rng.choice(["zombie", "skeleton", "spider"])
            ang_m = rng.uniform(0.0, 2.0 * math.pi)
            dist_m = rng.uniform(5.0, 8.0)
            mx = px + math.cos(ang_m) * dist_m
            mz = pz + math.sin(ang_m) * dist_m
            env.send_command(f"summon minecraft:{mob} {mx:.1f} {py + 1.0:.1f} {mz:.1f}")
    elif era_id in (4, 5):
        env.send_command("item replace entity ai_bot hotbar.0 with minecraft:redstone 64")
        env.send_command("item replace entity ai_bot hotbar.1 with minecraft:redstone_torch 16")
        env.send_command("item replace entity ai_bot hotbar.2 with minecraft:piston 16")
        env.send_command("item replace entity ai_bot hotbar.3 with minecraft:cobblestone 64")
        env.send_command("item replace entity ai_bot hotbar.4 with minecraft:hopper 16")
        env.send_command("item replace entity ai_bot hotbar.5 with minecraft:chest 16")


def main() -> None:
    parser = argparse.ArgumentParser(description="Online Emergent PPO with Player-Journey Knowledge Curriculum.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--vocab", type=Path, default=VOCAB_PATH)
    parser.add_argument("--era", type=int, default=1)
    parser.add_argument("--rollouts", type=int, default=12)
    parser.add_argument("--steps-per-rollout", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--mini-batch-size", type=int, default=16)
    parser.add_argument("--tick-rate", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()

    torch.manual_seed(2026)
    np.random.seed(2026)
    rng = random.Random(2026)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    era = get_knowledge_era(args.era)

    ckpt_raw = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    policy = load_policy(args.ckpt, device)
    policy.set_stage("master")

    # Selective unfreezing: preserve knowledge heads; unfreeze experts 1..3 in Era 4-5
    expert_substrings = (
        (".experts.0.", ".experts.1.", ".experts.2.", ".experts.3.")
        if args.era >= 4
        else (".experts.0.",)
    )
    trainable_substrings = expert_substrings + (
        ".router.",
        "movement_head.",
        "dyaw_head.",
        "dpitch_head.",
        "attack_head.",
        "use_head.",
        "hotbar_head.",
        "value_head.",
    )
    for name, p in policy.named_parameters():
        p.requires_grad = any(s in name for s in trainable_substrings)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    print(
        f"[Emergent PPO] Era {era.era_id} ({era.name}) | device={device}, bf16={use_bf16}, "
        f"trainable={sum(p.numel() for p in trainable_params):,}"
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    rewarder = IntrinsicCuriosityRewarder(vocab, era_id=args.era)
    history_logs: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
        env.spawn()
        env.set_tick_rate(args.tick_rate)
        env.send_command("gamerule doDaylightCycle false")
        env.send_command("time set 18000" if args.era == 3 else "time set 6000")
        env.send_command("weather clear")
        if args.era == 3:
            env.send_command("difficulty normal")

        for r_idx in range(1, args.rollouts + 1):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rad = rng.uniform(100.0, 240.0)
            rx, rz = int(round(math.cos(ang) * rad)), int(round(math.sin(ang) * rad))
            obs, info = env.reset(x=float(rx), y=120.0, z=float(rz), clear_inventory=True)
            env.send_command(f"spreadplayers {rx} {rz} 2 16 false ai_bot")
            obs, info = env.step(ActionPacket())
            _setup_era_rollout(env, args.era, info["pos"], rng)
            obs, info = env.step(ActionPacket())
            rewarder.reset_episode(info["pos"], obs)

            seq_buf: Deque[Dict[str, np.ndarray]] = deque(maxlen=args.seq_len)
            rollout_obs: List[Dict[str, np.ndarray]] = []
            rollout_act: List[Dict[str, torch.Tensor]] = []
            rollout_logp: List[float] = []
            rollout_val: List[float] = []
            rollout_rew: List[float] = []
            rollout_done: List[float] = []

            policy.eval()
            for _ in range(args.steps_per_rollout):
                if args.era == 3:
                    goal = GoalPacket(
                        goal_type=int(GoalType.COMBAT),
                        preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                    )
                elif args.era >= 4:
                    goal = GoalPacket(
                        goal_type=int(GoalType.BUILD_BLUEPRINT),
                        preferred_expert=-1,
                    )
                else:
                    goal = GoalPacket(
                        goal_type=int(GoalType.EXPLORE),
                        preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                    )
                seq_buf.append(observation_to_tensors(obs, goal))
                seq_list = list(seq_buf)
                while len(seq_list) < args.seq_len:
                    seq_list.insert(0, seq_list[0])

                batch = _prep_seq_batch(seq_list, device)
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        out = policy(batch)
                    sampled, logp, _, val = _eval_action_dist(out)

                m_flags = [bool(v > 0.5) for v in sampled["move"][0].tolist()]
                act = decode_action(
                    m_flags,
                    int(sampled["yaw"][0].item()),
                    int(sampled["pitch"][0].item()),
                    int(sampled["atk"][0].item()),
                    int(sampled["use"][0].item()),
                    int(sampled["hb"][0].item()),
                )

                next_obs, next_info = env.step(act)
                rew, _ = rewarder.step(next_obs, next_info, act)
                done = not bool(next_info["alive"])

                # Store compact stacked window on CPU for mini-batch PPO update
                rollout_obs.append({k: np.stack([item[k] for item in seq_list], axis=0) for k in seq_list[0]})
                rollout_act.append({k: v[0].cpu() for k, v in sampled.items()})
                rollout_logp.append(float(logp[0].item()))
                rollout_val.append(float(val[0].item()))
                rollout_rew.append(float(rew))
                rollout_done.append(1.0 if done else 0.0)

                if done:
                    obs, info = env.reset(clear_inventory=False)
                    seq_buf.clear()
                else:
                    obs, info = next_obs, next_info

            # Compute GAE
            n_steps = len(rollout_rew)
            advantages = np.zeros(n_steps, dtype=np.float32)
            gae = 0.0
            next_val = 0.0
            for t in reversed(range(n_steps)):
                non_term = 1.0 - rollout_done[t]
                delta = rollout_rew[t] + 0.99 * next_val * non_term - rollout_val[t]
                gae = delta + 0.99 * 0.95 * non_term * gae
                advantages[t] = gae
                next_val = rollout_val[t]
            returns = advantages + np.asarray(rollout_val, dtype=np.float32)
            adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-6)

            # PPO Update
            policy.train()
            p_losses, v_losses, entropies = [], [], []
            indices = np.arange(n_steps)
            for _ in range(args.ppo_epochs):
                np.random.shuffle(indices)
                for start in range(0, n_steps, args.mini_batch_size):
                    mb_idx = indices[start : start + args.mini_batch_size]
                    mb_obs = {
                        k: torch.from_numpy(np.stack([rollout_obs[i][k] for i in mb_idx], axis=0)).to(device)
                        for k in rollout_obs[0]
                    }
                    for int_key in (
                        "voxels", "entity_types", "hotbar_items", "inv_summary_ids",
                        "goal_type", "goal_target_item", "goal_target_block", "goal_target_entity",
                        "mc_version_id", "preferred_expert",
                    ):
                        mb_obs[int_key] = mb_obs[int_key].long()

                    mb_act = {
                        k: torch.stack([rollout_act[i][k] for i in mb_idx], dim=0).to(device)
                        for k in rollout_act[0]
                    }
                    mb_old_logp = torch.tensor([rollout_logp[i] for i in mb_idx], dtype=torch.float32, device=device)
                    mb_adv = torch.tensor(adv_norm[mb_idx], dtype=torch.float32, device=device)
                    mb_ret = torch.tensor(returns[mb_idx], dtype=torch.float32, device=device)

                    optimizer.zero_grad(set_to_none=True)
                    out = policy(mb_obs)
                    _, new_logp, ent, new_val = _eval_action_dist(out, actions=mb_act)
                    ratio = torch.exp(new_logp - mb_old_logp)
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * mb_adv
                    p_loss = -torch.min(surr1, surr2).mean()
                    v_loss = F.mse_loss(new_val, mb_ret)
                    loss = p_loss + 0.5 * v_loss - 0.02 * ent.mean()

                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable_params, 0.5)
                    optimizer.step()

                    p_losses.append(float(p_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent.mean().item()))

            idle_ratio = rewarder.idle_ticks / max(1, rewarder.total_ticks)
            rec = {
                "rollout": r_idx,
                "mean_reward": round(float(np.mean(rollout_rew)), 4),
                "total_reward": round(float(np.sum(rollout_rew)), 2),
                "unique_cells": len(rewarder.visited_cells),
                "distance": round(rewarder.total_distance, 2),
                "unique_items": len(rewarder.discovered_items),
                "idle_ratio": round(idle_ratio, 3),
                "p_loss": round(float(np.mean(p_losses)), 4),
                "v_loss": round(float(np.mean(v_losses)), 4),
                "entropy": round(float(np.mean(entropies)), 3),
            }
            history_logs.append(rec)
            print(
                f"[Rollout {r_idx:02d}/{args.rollouts}] rew={rec['total_reward']:+.2f} "
                f"cells={rec['unique_cells']:2d} dist={rec['distance']:5.1f}m "
                f"items={rec['unique_items']} idle={rec['idle_ratio']:.2f} ent={rec['entropy']:.2f}"
            )

    elapsed = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            **ckpt_raw,
            "model_name": f"minetrce-foundation-v1-rl{args.era}",
            "model_state_dict": policy.state_dict(),
            "rl_era": args.era,
            "rl_history": history_logs,
        },
        args.out,
    )
    metrics = {
        "era": args.era,
        "era_name": era.name,
        "elapsed_s": round(elapsed, 2),
        "rollouts": args.rollouts,
        "steps_per_rollout": args.steps_per_rollout,
        "history": history_logs,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[Emergent PPO Done] Saved {args.out} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
