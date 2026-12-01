"""Live Headless PPO Reinforcement Learning for minetrce-novice (on top of BC checkpoint)."""

from __future__ import annotations

import argparse
import copy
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

from mc_ai.env.collect_novice_data import count_voxel_id, find_nearest_voxel, setup_flat_arena
from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.models.mc_moe_policy import MCPolicyConfig, MCSkillMoEPolicy
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    GoalPacket,
    GoalType,
    MAX_ENTITIES,
    ObservationPacket,
    SkillExpert,
    VOXEL_RADIUS,
    VOXEL_SIZE,
    decode_action,
    observation_to_tensors,
)

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"


def _tensors_to_seq_batch(
    seq_list: List[Dict[str, np.ndarray]],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    batch = {
        k: torch.from_numpy(np.stack([item[k] for item in seq_list], axis=0)).unsqueeze(0).to(device)
        for k in seq_list[0]
    }
    for int_key in (
        "voxels",
        "radar_blocks",
        "radar_biomes",
        "entity_types",
        "hotbar_items",
        "inv_summary_ids",
        "goal_type",
        "goal_target_item",
        "goal_target_block",
        "goal_target_entity",
        "mc_version_id",
        "preferred_expert",
    ):
        if int_key in batch:
            batch[int_key] = batch[int_key].long()
    return batch


def _eval_distributions(out: Dict[str, torch.Tensor], step_idx: int = -1):
    move_dist = Bernoulli(logits=out["movement_logits"][:, step_idx])
    yaw_dist = Categorical(logits=out["dyaw_logits"][:, step_idx])
    pitch_dist = Categorical(logits=out["dpitch_logits"][:, step_idx])
    atk_dist = Categorical(logits=out["attack_logits"][:, step_idx])
    use_dist = Categorical(logits=out["use_logits"][:, step_idx])
    hb_dist = Categorical(logits=out["hotbar_logits"][:, step_idx])
    val = out["value"][:, step_idx]
    return move_dist, yaw_dist, pitch_dist, atk_dist, use_dist, hb_dist, val


def _sample_action_and_logp(
    policy: MCSkillMoEPolicy,
    seq_list: List[Dict[str, np.ndarray]],
    device: torch.device,
) -> Tuple[ActionPacket, Dict[str, torch.Tensor], float, float]:
    batch = _tensors_to_seq_batch(seq_list, device)
    with torch.no_grad():
        out = policy(batch)
        move_dist, yaw_dist, pitch_dist, atk_dist, use_dist, hb_dist, val = _eval_distributions(out, -1)
        m_act = move_dist.sample()
        y_act = yaw_dist.sample()
        p_act = pitch_dist.sample()
        a_act = atk_dist.sample()
        u_act = use_dist.sample()
        h_act = hb_dist.sample()
        logp = (
            move_dist.log_prob(m_act).sum(dim=-1)
            + yaw_dist.log_prob(y_act)
            + pitch_dist.log_prob(p_act)
            + atk_dist.log_prob(a_act)
            + use_dist.log_prob(u_act)
            + hb_dist.log_prob(h_act)
        )
    decoded = decode_action(
        movement_flags=[bool(x > 0.5) for x in m_act[0].cpu().tolist()],
        dyaw_idx=int(y_act[0].item()),
        dpitch_idx=int(p_act[0].item()),
        attack_mine=int(a_act[0].item()) == 1,
        use_place=int(u_act[0].item()) == 1,
        hotbar_slot_idx=int(h_act[0].item()),
    )
    sampled = {
        "m": m_act[0].cpu(),
        "y": y_act[0].cpu(),
        "p": p_act[0].cpu(),
        "a": a_act[0].cpu(),
        "u": u_act[0].cpu(),
        "h": h_act[0].cpu(),
    }
    return decoded, sampled, float(logp[0].item()), float(val[0].item())


def collect_ppo_episode(
    task_name: str,
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    blocks: Dict[str, int],
    items: Dict[str, int],
    entities: Dict[str, int],
    cx: int,
    cy: int,
    cz: int,
    rng: random.Random,
    seq_len: int = 16,
) -> Tuple[List[Dict[str, Any]], float, Dict[str, Any]]:
    setup_flat_arena(env, cx, cy, cz)
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    transitions: List[Dict[str, Any]] = []
    ep_reward = 0.0
    extra: Dict[str, Any] = {"task": task_name}

    if task_name == "explore":
        env.send_command(f"fill {cx - 2} {cy} {cz + 2} {cx + 2} {cy} {cz + 2} minecraft:cobblestone")
        obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 6.0)
        tx = cx + rng.uniform(-5.0, 5.0)
        tz = cz + rng.uniform(4.0, 7.0)
        prev_dist = math.sqrt((tx - info["pos"][0]) ** 2 + (tz - info["pos"][2]) ** 2)
        max_steps = 60
        for _ in range(max_steps):
            if not info["alive"]:
                break
            dx, dz = tx - info["pos"][0], tz - info["pos"][2]
            goal = GoalPacket(
                goal_type=int(GoalType.EXPLORE),
                target_rel_xyz=(dx, 0.0, dz),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            history.append(observation_to_tensors(obs, goal))
            seq_list = list(history)
            act, sampled, logp, val = _sample_action_and_logp(policy, seq_list, device)
            next_obs, next_info = env.step(act)
            new_dist = math.sqrt((tx - next_info["pos"][0]) ** 2 + (tz - next_info["pos"][2]) ** 2)
            rew = 0.35 * (prev_dist - new_dist) - 0.01
            done = (not next_info["alive"]) or (new_dist <= 2.2)
            if new_dist <= 2.2:
                rew += 5.0
                extra["reached"] = True
            prev_dist = new_dist
            transitions.append({"seq": seq_list, "act": sampled, "logp": logp, "val": val, "rew": rew, "done": done})
            ep_reward += rew
            obs, info = next_obs, next_info
            if done:
                break

    elif task_name == "chop_tree":
        tx, tz = cx + rng.randint(-2, 2), cz + rng.randint(3, 5)
        env.send_command(f"fill {tx} {cy} {tz} {tx} {cy + 3} {tz} minecraft:oak_log")
        obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 1.5)
        env.send_command("item replace entity ai_bot hotbar.0 with minecraft:stone_axe 1")
        obs, info = env.observe()
        oak_id = blocks["oak_log"]
        axe_id = items["stone_axe"]
        init_logs = count_voxel_id(obs.voxels, oak_id)
        prev_logs = init_logs
        prev_xyz = find_nearest_voxel(obs.voxels, oak_id, info["pos"])
        prev_dist = math.dist(info["pos"], prev_xyz) if prev_xyz else 5.0
        for _ in range(75):
            if not info["alive"] or prev_logs == 0:
                break
            goal = GoalPacket(
                goal_type=int(GoalType.CHOP_TREE),
                target_block_id=oak_id,
                target_item_id=axe_id,
                target_rel_xyz=(0.0, 0.0, 0.0),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            history.append(observation_to_tensors(obs, goal))
            seq_list = list(history)
            act, sampled, logp, val = _sample_action_and_logp(policy, seq_list, device)
            next_obs, next_info = env.step(act)
            cur_logs = count_voxel_id(next_obs.voxels, oak_id)
            broken = max(0, prev_logs - cur_logs)
            nxt_xyz = find_nearest_voxel(next_obs.voxels, oak_id, next_info["pos"])
            new_dist = math.dist(next_info["pos"], nxt_xyz) if nxt_xyz else prev_dist
            rew = 3.0 * broken + 0.2 * (prev_dist - new_dist) - 0.01
            if act.attack_mine and new_dist <= 3.8:
                rew += 0.03
            done = (not next_info["alive"]) or (cur_logs == 0)
            prev_logs = cur_logs
            prev_dist = new_dist
            transitions.append({"seq": seq_list, "act": sampled, "logp": logp, "val": val, "rew": rew, "done": done})
            ep_reward += rew
            obs, info = next_obs, next_info
            if done:
                break
        extra["logs_broken"] = init_logs - prev_logs

    elif task_name == "mine_ore":
        tx, tz = cx + rng.randint(-1, 1), cz + rng.randint(3, 5)
        env.send_command(f"fill {tx - 1} {cy} {tz} {tx + 1} {cy + 1} {tz} minecraft:coal_ore")
        obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 1.5)
        env.send_command("item replace entity ai_bot hotbar.0 with minecraft:stone_pickaxe 1")
        obs, info = env.observe()
        coal_id = blocks["coal_ore"]
        pick_id = items["stone_pickaxe"]
        init_ores = count_voxel_id(obs.voxels, coal_id)
        prev_ores = init_ores
        prev_xyz = find_nearest_voxel(obs.voxels, coal_id, info["pos"])
        prev_dist = math.dist(info["pos"], prev_xyz) if prev_xyz else 5.0
        for _ in range(75):
            if not info["alive"] or prev_ores == 0:
                break
            goal = GoalPacket(
                goal_type=int(GoalType.MINE_ORE),
                target_block_id=coal_id,
                target_item_id=pick_id,
                target_rel_xyz=(0.0, 0.0, 0.0),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            history.append(observation_to_tensors(obs, goal))
            seq_list = list(history)
            act, sampled, logp, val = _sample_action_and_logp(policy, seq_list, device)
            next_obs, next_info = env.step(act)
            cur_ores = count_voxel_id(next_obs.voxels, coal_id)
            mined = max(0, prev_ores - cur_ores)
            nxt_xyz = find_nearest_voxel(next_obs.voxels, coal_id, next_info["pos"])
            new_dist = math.dist(next_info["pos"], nxt_xyz) if nxt_xyz else prev_dist
            rew = 3.0 * mined + 0.2 * (prev_dist - new_dist) - 0.01
            if act.attack_mine and new_dist <= 3.8:
                rew += 0.03
            done = (not next_info["alive"]) or (cur_ores == 0)
            prev_ores = cur_ores
            prev_dist = new_dist
            transitions.append({"seq": seq_list, "act": sampled, "logp": logp, "val": val, "rew": rew, "done": done})
            ep_reward += rew
            obs, info = next_obs, next_info
            if done:
                break
        extra["ores_mined"] = init_ores - prev_ores

    elif task_name == "combat":
        obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 3.0)
        env.send_command("item replace entity ai_bot hotbar.0 with minecraft:iron_sword 1")
        env.send_command("item replace entity ai_bot armor.chest with minecraft:iron_chestplate 1")
        env.send_command("item replace entity ai_bot armor.head with minecraft:iron_helmet 1")
        zx = cx + rng.uniform(-2.0, 2.0)
        zz = cz + rng.uniform(2.5, 4.5)
        env.send_command(f"summon minecraft:zombie {zx:.1f} {cy} {zz:.1f}")
        obs, info = env.observe()
        zombie_id = entities["zombie"]
        sword_id = items["iron_sword"]
        prev_z_hp = 1.0
        prev_dist = 6.0
        for _ in range(80):
            if not info["alive"]:
                break
            z_feat = next(
                (obs.entities[i] for i in range(MAX_ENTITIES) if obs.entity_mask[i] and int(obs.entities[i, 0]) == zombie_id),
                None,
            )
            if z_feat is None:
                break
            prev_dist = float(z_feat[11])
            prev_z_hp = float(z_feat[9])
            goal = GoalPacket(
                goal_type=int(GoalType.COMBAT),
                target_entity_id=zombie_id,
                target_item_id=sword_id,
                target_rel_xyz=(0.0, 0.0, 0.0),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            history.append(observation_to_tensors(obs, goal))
            seq_list = list(history)
            act, sampled, logp, val = _sample_action_and_logp(policy, seq_list, device)
            next_obs, next_info = env.step(act)
            nz = next(
                (next_obs.entities[i] for i in range(MAX_ENTITIES) if next_obs.entity_mask[i] and int(next_obs.entities[i, 0]) == zombie_id),
                None,
            )
            rew = -0.01
            done = False
            if not next_info["alive"]:
                rew -= 3.0
                done = True
            elif nz is None:
                rew += 6.0
                done = True
                extra["killed"] = True
            else:
                new_dist = float(nz[11])
                new_hp = float(nz[9])
                rew += 0.2 * (prev_dist - new_dist) + 2.0 * max(0.0, prev_z_hp - new_hp)
            transitions.append({"seq": seq_list, "act": sampled, "logp": logp, "val": val, "rew": rew, "done": done})
            ep_reward += rew
            obs, info = next_obs, next_info
            if done:
                break

    elif task_name == "build_tofu_house":
        obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz + 0.5)
        env.send_command("item replace entity ai_bot hotbar.1 with minecraft:oak_planks 64")
        obs, info = env.observe()
        planks_id = blocks["oak_planks"]
        planks_item_id = items["oak_planks"]
        air_id = blocks["air"]
        wall_targets: List[Tuple[int, int, int]] = []
        for x_off in range(-2, 3):
            wall_targets.append((cx + x_off, cy, cz + 2))
        for z_off in (1, 0, -1, -2):
            wall_targets.append((cx + 2, cy, cz + z_off))
            wall_targets.append((cx - 2, cy, cz + z_off))
        for x_off in (-1, 1):
            wall_targets.append((cx + x_off, cy, cz - 2))

        target_idx = 0
        prev_placed = 0
        for _ in range(80):
            if not info["alive"] or target_idx >= len(wall_targets):
                break
            pos = info["pos"]
            bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])
            while target_idx < len(wall_targets):
                tx, ty, tz = wall_targets[target_idx]
                rx, ry, rz = tx - bx + VOXEL_RADIUS, ty - by + VOXEL_RADIUS, tz - bz + VOXEL_RADIUS
                if 0 <= rx < VOXEL_SIZE and 0 <= ry < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                    if int(obs.voxels[ry, rz, rx]) != air_id:
                        target_idx += 1
                        continue
                break
            if target_idx >= len(wall_targets):
                break
            tx, ty, tz = wall_targets[target_idx]
            goal = GoalPacket(
                goal_type=int(GoalType.BUILD_BLUEPRINT),
                target_block_id=planks_id,
                target_item_id=planks_item_id,
                target_rel_xyz=(tx + 0.5 - pos[0], ty - pos[1], tz + 0.5 - pos[2]),
                preferred_expert=int(SkillExpert.BUILDING),
            )
            history.append(observation_to_tensors(obs, goal))
            seq_list = list(history)
            act, sampled, logp, val = _sample_action_and_logp(policy, seq_list, device)
            next_obs, next_info = env.step(act)
            cur_placed = count_voxel_id(next_obs.voxels, planks_id)
            rew = 2.5 * max(0, cur_placed - prev_placed) - 0.01
            done = (not next_info["alive"]) or (cur_placed >= len(wall_targets))
            prev_placed = cur_placed
            transitions.append({"seq": seq_list, "act": sampled, "logp": logp, "val": val, "rew": rew, "done": done})
            ep_reward += rew
            obs, info = next_obs, next_info
            if done:
                break
        extra["planks_placed"] = prev_placed

    return transitions, ep_reward, extra


def compute_gae(transitions: List[Dict[str, Any]], gamma: float = 0.99, lam: float = 0.95) -> None:
    gae = 0.0
    next_val = 0.0
    for t in reversed(range(len(transitions))):
        tr = transitions[t]
        mask = 0.0 if tr["done"] else 1.0
        delta = tr["rew"] + gamma * next_val * mask - tr["val"]
        gae = delta + gamma * lam * mask * gae
        tr["adv"] = gae
        tr["ret"] = gae + tr["val"]
        next_val = tr["val"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless PPO RL fine-tuning for minetrce-novice.")
    parser.add_argument("--bc-ckpt", type=Path, default=MC_AI_ROOT / "checkpoints" / "minetrce-novice-v3-bc.pt")
    parser.add_argument("--out", type=Path, default=MC_AI_ROOT / "checkpoints" / "minetrce-novice-v3.pt")
    parser.add_argument("--metrics-out", type=Path, default=MC_AI_ROOT / "checkpoints" / "novice_v3_ppo_metrics.json")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--tick-rate", type=int, default=400)
    args = parser.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    blocks = vocab["blocks"]["token_to_id"]
    items = vocab["items"]["token_to_id"]
    entities = vocab["entities"]["token_to_id"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.bc_ckpt, map_location=device, weights_only=False)
    cfg = MCPolicyConfig(**ckpt["config"])

    policy = MCSkillMoEPolicy(cfg).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.set_stage("novice")

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad = False

    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    rng = random.Random(2026)
    tasks = ["explore", "chop_tree", "mine_ore", "combat", "build_tofu_house"]

    best_reward = -1e9
    history_log: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
        env.spawn()
        env.set_tick_rate(args.tick_rate)
        env.send_command("gamerule doDaylightCycle false")
        env.send_command("gamerule doWeatherCycle false")
        env.send_command("time set 6000")
        env.send_command("weather clear")
        _, info0 = env.observe()
        cx, cy, cz = int(math.floor(info0["pos"][0])), max(64, int(math.floor(info0["pos"][1]))), int(math.floor(info0["pos"][2]))

        for rnd in range(1, args.rounds + 1):
            policy.eval()
            all_tr: List[Dict[str, Any]] = []
            ep_rewards: Dict[str, float] = {}
            ep_notes: Dict[str, Any] = {}

            for task_name in tasks:
                trs, r_sum, extra = collect_ppo_episode(
                    task_name, policy, env, device, blocks, items, entities, cx, cy, cz, rng
                )
                compute_gae(trs)
                all_tr.extend(trs)
                ep_rewards[task_name] = round(r_sum, 3)
                ep_notes[task_name] = extra

            if not all_tr:
                continue

            advs = torch.tensor([tr["adv"] for tr in all_tr], dtype=torch.float32, device=device)
            advs = (advs - advs.mean()) / (advs.std() + 1e-6)
            for idx, tr in enumerate(all_tr):
                tr["norm_adv"] = float(advs[idx].item())

            policy.train()
            rng.shuffle(all_tr)
            total_pi_loss = 0.0
            total_vf_loss = 0.0
            upd_steps = 0

            for _ in range(args.ppo_epochs):
                optimizer.zero_grad(set_to_none=True)
                accum_loss = torch.tensor(0.0, device=device)
                batch_cnt = 0
                for tr in all_tr:
                    batch = _tensors_to_seq_batch(tr["seq"], device)
                    out = policy(batch)
                    move_d, yaw_d, pitch_d, atk_d, use_d, hb_d, val = _eval_distributions(out, -1)
                    act_t = tr["act"]
                    new_logp = (
                        move_d.log_prob(act_t["m"].to(device)).sum(dim=-1)
                        + yaw_d.log_prob(act_t["y"].to(device))
                        + pitch_d.log_prob(act_t["p"].to(device))
                        + atk_d.log_prob(act_t["a"].to(device))
                        + use_d.log_prob(act_t["u"].to(device))
                        + hb_d.log_prob(act_t["h"].to(device))
                    )
                    old_logp = torch.tensor([tr["logp"]], device=device)
                    ratio = torch.exp(new_logp - old_logp)
                    adv = torch.tensor([tr["norm_adv"]], device=device)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
                    pi_loss = -torch.min(surr1, surr2).mean()
                    ret = torch.tensor([tr["ret"]], device=device)
                    vf_loss = 0.5 * F.mse_loss(val, ret)
                    ent = (
                        move_d.entropy().mean()
                        + yaw_d.entropy().mean()
                        + pitch_d.entropy().mean()
                        + atk_d.entropy().mean()
                        + use_d.entropy().mean()
                    )

                    # Gentle KL anchor toward BC reference to prevent catastrophic forgetting
                    with torch.no_grad():
                        ref_out = ref_policy(batch)
                    kl_yaw = F.kl_div(
                        F.log_softmax(out["dyaw_logits"][:, -1], dim=-1),
                        F.softmax(ref_out["dyaw_logits"][:, -1], dim=-1),
                        reduction="batchmean",
                    )

                    step_loss = (pi_loss + 0.5 * vf_loss - 0.005 * ent + 0.03 * kl_yaw) / 32.0
                    accum_loss = accum_loss + step_loss
                    batch_cnt += 1
                    total_pi_loss += float(pi_loss.item())
                    total_vf_loss += float(vf_loss.item())
                    upd_steps += 1

                    if batch_cnt >= 32:
                        accum_loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        accum_loss = torch.tensor(0.0, device=device)
                        batch_cnt = 0
                if batch_cnt > 0:
                    accum_loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

            mean_rew = float(np.mean(list(ep_rewards.values())))
            rec = {
                "round": rnd,
                "mean_reward": round(mean_rew, 3),
                "ep_rewards": ep_rewards,
                "ep_notes": ep_notes,
                "avg_pi_loss": round(total_pi_loss / max(1, upd_steps), 4),
                "avg_vf_loss": round(total_vf_loss / max(1, upd_steps), 4),
            }
            history_log.append(rec)
            print(f"[PPO Round {rnd:02d}/{args.rounds}] mean_rew={mean_rew:.3f} rewards={ep_rewards}")

            if mean_rew >= best_reward:
                best_reward = mean_rew
                args.out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "stage": "novice",
                        "config": cfg.__dict__,
                        "vocab_sizes": ckpt["vocab_sizes"],
                        "model_state_dict": policy.state_dict(),
                        "ppo_best_mean_reward": best_reward,
                        "ppo_round": rnd,
                    },
                    args.out,
                )

    elapsed = round(time.perf_counter() - t0, 2)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(
        json.dumps({"elapsed_s": elapsed, "best_mean_reward": best_reward, "history": history_log}, indent=2),
        encoding="utf-8",
    )
    print(f"[PPO Done] Saved {args.out} in {elapsed}s (best_mean_reward={best_reward:.3f})")


if __name__ == "__main__":
    main()
