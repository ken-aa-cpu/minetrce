"""Outcome-Based Online PPO for Veteran Mechanics, Farms & Redstone Contraptions."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

from mc_ai.env.collect_novice_data import setup_flat_arena
from mc_ai.env.eval_novice import load_policy
from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    GoalPacket,
    GoalType,
    SkillExpert,
    decode_action,
    observation_to_tensors,
)
from mc_ai.spec.outcome_verifiers import OutcomeVerifier

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"
DEFAULT_CKPT = MC_AI_ROOT / "checkpoints" / "minetrce-foundation-v1-rl5.pt"
DEFAULT_OUT = MC_AI_ROOT / "checkpoints" / "minetrce-foundation-v1-outcome1.pt"
DEFAULT_METRICS = MC_AI_ROOT / "checkpoints" / "outcome_ppo_v1_metrics.json"


@dataclass(frozen=True)
class OutcomeTaskConfig:
    name: str
    expert: SkillExpert
    hotbar: Tuple[Tuple[str, int], ...]


CORE_OUTCOME_TASKS: Tuple[OutcomeTaskConfig, ...] = (
    OutcomeTaskConfig(
        name="cobble_gen",
        expert=SkillExpert.MECHANICS_FARM,
        hotbar=(
            ("water_bucket", 1),
            ("lava_bucket", 1),
            ("cobblestone", 64),
            ("iron_pickaxe", 1),
        ),
    ),
    OutcomeTaskConfig(
        name="sugarcane_farm",
        expert=SkillExpert.MECHANICS_FARM,
        hotbar=(
            ("water_bucket", 1),
            ("sugar_cane", 16),
            ("observer", 8),
            ("piston", 8),
            ("hopper", 8),
            ("chest", 8),
            ("sand", 32),
        ),
    ),
    OutcomeTaskConfig(
        name="redstone_power_door",
        expert=SkillExpert.REDSTONE,
        hotbar=(
            ("redstone", 64),
            ("redstone_torch", 16),
            ("lever", 8),
            ("repeater", 16),
            ("piston", 16),
            ("redstone_lamp", 16),
        ),
    ),
    OutcomeTaskConfig(
        name="hopper_sorter",
        expert=SkillExpert.REDSTONE,
        hotbar=(
            ("comparator", 16),
            ("redstone_torch", 16),
            ("hopper", 16),
            ("chest", 16),
            ("redstone", 64),
            ("repeater", 16),
        ),
    ),
)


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


def _setup_task_arena(
    env: HeadlessMCEnv,
    task: OutcomeTaskConfig,
    cx: int,
    cy: int,
    cz: int,
) -> Tuple[Any, Dict[str, Any]]:
    setup_flat_arena(env, cx, cy, cz)
    env.reset(x=cx + 0.5, y=cy + 0.1, z=cz + 0.5, clear_inventory=True)
    for slot, (item_name, count) in enumerate(task.hotbar):
        env.send_command(f"item replace entity ai_bot hotbar.{slot} with minecraft:{item_name} {count}")
    return env.step(ActionPacket())


def main() -> None:
    parser = argparse.ArgumentParser(description="Outcome-Based Online PPO for Veteran Mechanics & Redstone.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--vocab", type=Path, default=VOCAB_PATH)
    parser.add_argument("--rollouts-per-task", type=int, default=8)
    parser.add_argument("--steps-per-rollout", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--mini-batch-size", type=int, default=16)
    parser.add_argument("--tick-rate", type=int, default=200)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()

    torch.manual_seed(2026)
    np.random.seed(2026)
    rng = random.Random(2026)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))

    ckpt_raw = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    policy = load_policy(args.ckpt, device)
    policy.set_stage("master")

    # Freeze native knowledge heads & perception encoders; unfreeze experts.1..3, router, action/value heads
    trainable_substrings = (
        ".experts.1.",
        ".experts.2.",
        ".experts.3.",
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
    trainable_count = sum(p.numel() for p in trainable_params)
    print(
        f"[Outcome PPO] ckpt={args.ckpt.name} | device={device}, bf16={use_bf16}, "
        f"trainable={trainable_count:,}"
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    history_logs: List[Dict[str, Any]] = []
    task_summaries: Dict[str, Any] = {}
    t0 = time.perf_counter()

    with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
        env.spawn()
        env.set_tick_rate(args.tick_rate)
        env.send_command("gamerule doDaylightCycle false")
        env.send_command("time set 6000")
        env.send_command("weather clear")

        for t_idx, task in enumerate(CORE_OUTCOME_TASKS):
            verifier = OutcomeVerifier(vocab, task.name)
            task_rollouts: List[Dict[str, Any]] = []
            print(f"\n[Task {t_idx + 1}/{len(CORE_OUTCOME_TASKS)}] {task.name} (expert={task.expert.name})")

            for r_idx in range(1, args.rollouts_per_task + 1):
                cx = 300 + t_idx * 40
                cz = 300 + r_idx * 30
                cy = 70
                obs, info = _setup_task_arena(env, task, cx, cy, cz)
                verifier.reset(obs)

                seq_buf: Deque[Dict[str, np.ndarray]] = deque(maxlen=args.seq_len)
                rollout_obs: List[Dict[str, np.ndarray]] = []
                rollout_act: List[Dict[str, torch.Tensor]] = []
                rollout_logp: List[float] = []
                rollout_val: List[float] = []
                rollout_rew: List[float] = []
                rollout_done: List[float] = []

                policy.eval()
                for _ in range(args.steps_per_rollout):
                    goal = GoalPacket(
                        goal_type=int(GoalType.BUILD_BLUEPRINT),
                        preferred_expert=int(task.expert),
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
                    rew, _ = verifier.step(next_obs, next_info, act)
                    done = not bool(next_info.get("alive", True))

                    rollout_obs.append({k: np.stack([item[k] for item in seq_list], axis=0) for k in seq_list[0]})
                    rollout_act.append({k: v[0].cpu() for k, v in sampled.items()})
                    rollout_logp.append(float(logp[0].item()))
                    rollout_val.append(float(val[0].item()))
                    rollout_rew.append(float(rew))
                    rollout_done.append(1.0 if done else 0.0)

                    if done:
                        obs, info = _setup_task_arena(env, task, cx, cy, cz)
                        verifier.reset(obs)
                        seq_buf.clear()
                    else:
                        obs, info = next_obs, next_info

                # GAE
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

                # Clean FP32 PPO update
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

                idle_ratio = verifier.idle_ticks / max(1, verifier.total_ticks)
                rec = {
                    "task": task.name,
                    "expert": task.expert.name,
                    "rollout": r_idx,
                    "mean_reward": round(float(np.mean(rollout_rew)), 4),
                    "total_reward": round(float(np.sum(rollout_rew)), 2),
                    "outcome_hits": verifier.outcome_hits,
                    "components_seen": sorted(verifier.seen_components),
                    "idle_ratio": round(idle_ratio, 3),
                    "p_loss": round(float(np.mean(p_losses)), 4),
                    "v_loss": round(float(np.mean(v_losses)), 4),
                    "entropy": round(float(np.mean(entropies)), 3),
                }
                task_rollouts.append(rec)
                history_logs.append(rec)
                print(
                    f"  [{task.name} {r_idx:02d}/{args.rollouts_per_task}] "
                    f"rew={rec['total_reward']:+.2f} hits={rec['outcome_hits']} "
                    f"comps={len(rec['components_seen'])} idle={rec['idle_ratio']:.2f} "
                    f"ent={rec['entropy']:.2f}"
                )

            task_summaries[task.name] = {
                "expert": task.expert.name,
                "avg_reward": round(float(np.mean([r["total_reward"] for r in task_rollouts])), 2),
                "max_reward": round(float(np.max([r["total_reward"] for r in task_rollouts])), 2),
                "total_outcome_hits": int(sum(r["outcome_hits"] for r in task_rollouts)),
                "avg_outcome_hits": round(float(np.mean([r["outcome_hits"] for r in task_rollouts])), 2),
                "avg_idle_ratio": round(float(np.mean([r["idle_ratio"] for r in task_rollouts])), 3),
                "rollouts": task_rollouts,
            }

    elapsed = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            **ckpt_raw,
            "model_name": "minetrce-foundation-v1-outcome1",
            "model_state_dict": policy.state_dict(),
            "outcome_tasks": [t.name for t in CORE_OUTCOME_TASKS],
            "outcome_history": history_logs,
        },
        args.out,
    )
    metrics = {
        "ckpt_in": str(args.ckpt.name),
        "ckpt_out": str(args.out.name),
        "elapsed_s": round(elapsed, 2),
        "rollouts_per_task": args.rollouts_per_task,
        "steps_per_rollout": args.steps_per_rollout,
        "tick_rate": args.tick_rate,
        "trainable_params": trainable_count,
        "tasks": task_summaries,
        "history": history_logs,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n[Outcome PPO Done] Saved {args.out} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
