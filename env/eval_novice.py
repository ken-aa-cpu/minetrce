"""Official Minetrce Novice Benchmark Suite (closed-loop headless MC 1.21.1)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from mc_ai.env.collect_novice_data import count_voxel_id, setup_flat_arena
from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.models.mc_moe_policy import EXPERT_NAMES, MCPolicyConfig, MCSkillMoEPolicy
from mc_ai.spec.observation_action_spec import (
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
DEFAULT_CKPT = MC_AI_ROOT / "checkpoints" / "minetrce-novice-v2.pt"
DEFAULT_METRICS_OUT = MC_AI_ROOT / "checkpoints" / "novice_v2_eval_metrics.json"


def load_policy(ckpt_path: Path, device: torch.device) -> MCSkillMoEPolicy:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = MCPolicyConfig(**ckpt["config"])
    policy = MCSkillMoEPolicy(cfg).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.set_stage(ckpt.get("stage", "novice"))
    policy.eval()
    return policy


def _predict_step(
    policy: MCSkillMoEPolicy,
    history: Deque[Dict[str, np.ndarray]],
    obs: ObservationPacket,
    goal: GoalPacket,
    device: torch.device,
):
    history.append(observation_to_tensors(obs, goal))
    seq_list = list(history)
    batch = {
        k: torch.from_numpy(np.stack([item[k] for item in seq_list], axis=0)).unsqueeze(0).to(device)
        for k in seq_list[0]
    }
    for int_key in (
        "voxels",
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
        batch[int_key] = batch[int_key].long()

    t0 = time.perf_counter()
    with torch.no_grad():
        out = policy(batch)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    last_idx = -1
    move_probs = torch.sigmoid(out["movement_logits"][0, last_idx]).cpu().numpy()
    move_flags = [bool(p >= 0.5) for p in move_probs]
    dyaw_idx = int(out["dyaw_logits"][0, last_idx].argmax().item())
    dpitch_idx = int(out["dpitch_logits"][0, last_idx].argmax().item())
    atk = bool(out["attack_logits"][0, last_idx].argmax().item() == 1)
    use = bool(out["use_logits"][0, last_idx].argmax().item() == 1)
    hb_idx = int(out["hotbar_logits"][0, last_idx].argmax().item())
    rw = out["routing_weights"][0, :, last_idx, :].mean(dim=0).cpu().numpy()

    return decode_action(move_flags, dyaw_idx, dpitch_idx, atk, use, hb_idx), rw, latency_ms


def eval_explore(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    cx: int,
    cy: int,
    cz: int,
    rng: random.Random,
    seq_len: int = 16,
) -> Dict[str, Any]:
    setup_flat_arena(env, cx, cy, cz)
    env.send_command(f"fill {cx - 2} {cy} {cz + 2} {cx + 2} {cy} {cz + 2} minecraft:cobblestone")
    obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 6.0)
    tx = cx + rng.uniform(-5.0, 5.0)
    tz = cz + rng.uniform(4.0, 7.0)
    x0, _, z0 = info["pos"]

    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(len(EXPERT_NAMES), dtype=np.float64)
    reached = False

    for _ in range(70):
        if not info["alive"]:
            break
        pos = info["pos"]
        dx, dz = tx - pos[0], tz - pos[2]
        if math.sqrt(dx * dx + dz * dz) <= 2.5:
            reached = True
            break
        goal = GoalPacket(
            goal_type=int(GoalType.EXPLORE),
            target_rel_xyz=(dx, 0.0, dz),
            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
        )
        act, rw, lat = _predict_step(policy, history, obs, goal, device)
        latencies.append(lat)
        rw_sum += rw
        obs, info = env.step(act)

    x1, _, z1 = info["pos"]
    moved = math.sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)
    n = max(1, len(latencies))
    return {
        "reached": reached,
        "moved_xz": moved,
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": rw_sum / n,
        "alive": info["alive"],
    }


def eval_chop_tree(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    blocks: Dict[str, int],
    items: Dict[str, int],
    cx: int,
    cy: int,
    cz: int,
    rng: random.Random,
    seq_len: int = 16,
) -> Dict[str, Any]:
    setup_flat_arena(env, cx, cy, cz)
    tx, tz = cx + rng.randint(-2, 2), cz + rng.randint(3, 5)
    env.send_command(f"fill {tx} {cy} {tz} {tx} {cy + 3} {tz} minecraft:oak_log")
    obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 1.5)
    env.send_command("item replace entity ai_bot hotbar.0 with minecraft:stone_axe 1")
    obs, info = env.observe()

    oak_id = blocks["oak_log"]
    axe_id = items["stone_axe"]
    init_logs = count_voxel_id(obs.voxels, oak_id)
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(len(EXPERT_NAMES), dtype=np.float64)
    atk_ticks = 0

    for _ in range(90):
        if not info["alive"] or count_voxel_id(obs.voxels, oak_id) == 0:
            break
        # Zero target_rel_xyz: must perceive oak_log from 3D voxels!
        goal = GoalPacket(
            goal_type=int(GoalType.CHOP_TREE),
            target_block_id=oak_id,
            target_item_id=axe_id,
            target_rel_xyz=(0.0, 0.0, 0.0),
            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
        )
        act, rw, lat = _predict_step(policy, history, obs, goal, device)
        if act.attack_mine:
            atk_ticks += 1
        latencies.append(lat)
        rw_sum += rw
        obs, info = env.step(act)

    rem_logs = count_voxel_id(obs.voxels, oak_id)
    n = max(1, len(latencies))
    return {
        "logs_broken": max(0, init_logs - rem_logs),
        "initial_logs": init_logs,
        "attack_ticks": atk_ticks,
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": rw_sum / n,
        "alive": info["alive"],
    }


def eval_mine_ore(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    blocks: Dict[str, int],
    items: Dict[str, int],
    cx: int,
    cy: int,
    cz: int,
    rng: random.Random,
    seq_len: int = 16,
) -> Dict[str, Any]:
    setup_flat_arena(env, cx, cy, cz)
    tx, tz = cx + rng.randint(-1, 1), cz + rng.randint(3, 5)
    env.send_command(f"fill {tx - 1} {cy} {tz} {tx + 1} {cy + 1} {tz} minecraft:coal_ore")
    obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 1.5)
    env.send_command("item replace entity ai_bot hotbar.0 with minecraft:stone_pickaxe 1")
    obs, info = env.observe()

    coal_id = blocks["coal_ore"]
    pick_id = items["stone_pickaxe"]
    init_ores = count_voxel_id(obs.voxels, coal_id)
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(len(EXPERT_NAMES), dtype=np.float64)
    atk_ticks = 0

    for _ in range(90):
        if not info["alive"] or count_voxel_id(obs.voxels, coal_id) == 0:
            break
        # Zero target_rel_xyz: must perceive coal_ore from 3D voxels!
        goal = GoalPacket(
            goal_type=int(GoalType.MINE_ORE),
            target_block_id=coal_id,
            target_item_id=pick_id,
            target_rel_xyz=(0.0, 0.0, 0.0),
            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
        )
        act, rw, lat = _predict_step(policy, history, obs, goal, device)
        if act.attack_mine:
            atk_ticks += 1
        latencies.append(lat)
        rw_sum += rw
        obs, info = env.step(act)

    rem_ores = count_voxel_id(obs.voxels, coal_id)
    n = max(1, len(latencies))
    return {
        "ores_mined": max(0, init_ores - rem_ores),
        "initial_ores": init_ores,
        "attack_ticks": atk_ticks,
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": rw_sum / n,
        "alive": info["alive"],
    }


def eval_combat(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    entities: Dict[str, int],
    items: Dict[str, int],
    cx: int,
    cy: int,
    cz: int,
    rng: random.Random,
    seq_len: int = 16,
) -> Dict[str, Any]:
    setup_flat_arena(env, cx, cy, cz)
    obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 3.0)
    env.send_command("item replace entity ai_bot hotbar.0 with minecraft:iron_sword 1")
    env.send_command("item replace entity ai_bot armor.chest with minecraft:iron_chestplate 1")
    zx = cx + rng.uniform(-2.0, 2.0)
    zz = cz + rng.uniform(2.5, 4.5)
    env.send_command(f"summon minecraft:zombie {zx:.1f} {cy} {zz:.1f}")
    obs, info = env.observe()

    zombie_id = entities["zombie"]
    sword_id = items["iron_sword"]
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(len(EXPERT_NAMES), dtype=np.float64)
    atk_ticks = 0
    killed = False

    for _ in range(95):
        if not info["alive"]:
            break
        has_zombie = any(
            obs.entity_mask[i] and int(obs.entities[i, 0]) == zombie_id
            for i in range(MAX_ENTITIES)
        )
        if not has_zombie:
            killed = True
            break
        # Zero target_rel_xyz: must perceive zombie from obs.entities!
        goal = GoalPacket(
            goal_type=int(GoalType.COMBAT),
            target_entity_id=zombie_id,
            target_item_id=sword_id,
            target_rel_xyz=(0.0, 0.0, 0.0),
            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
        )
        act, rw, lat = _predict_step(policy, history, obs, goal, device)
        if act.attack_mine:
            atk_ticks += 1
        latencies.append(lat)
        rw_sum += rw
        obs, info = env.step(act)

    n = max(1, len(latencies))
    return {
        "zombie_killed": killed,
        "alive": info["alive"],
        "attack_ticks": atk_ticks,
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": rw_sum / n,
    }


def eval_build_tofu_house(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    blocks: Dict[str, int],
    items: Dict[str, int],
    cx: int,
    cy: int,
    cz: int,
    seq_len: int = 16,
) -> Dict[str, Any]:
    setup_flat_arena(env, cx, cy, cz)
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

    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(len(EXPERT_NAMES), dtype=np.float64)
    use_ticks = 0
    target_idx = 0

    for _ in range(95):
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
        dx = tx + 0.5 - pos[0]
        dy = ty - pos[1]
        dz = tz + 0.5 - pos[2]
        goal = GoalPacket(
            goal_type=int(GoalType.BUILD_BLUEPRINT),
            target_block_id=planks_id,
            target_item_id=planks_item_id,
            target_rel_xyz=(dx, dy, dz),
            preferred_expert=int(SkillExpert.BUILDING),
        )
        act, rw, lat = _predict_step(policy, history, obs, goal, device)
        if act.use_place:
            use_ticks += 1
        latencies.append(lat)
        rw_sum += rw
        obs, info = env.step(act)

    placed = count_voxel_id(obs.voxels, planks_id)
    n = max(1, len(latencies))
    return {
        "planks_placed": placed,
        "target_planks": len(wall_targets),
        "use_ticks": use_ticks,
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": rw_sum / n,
        "alive": info["alive"],
    }


def _agg_routing(trials: List[Dict[str, Any]]) -> Dict[str, float]:
    mean_rw = np.mean([t["routing"] for t in trials], axis=0)
    return {name: round(float(mean_rw[i]), 3) for i, name in enumerate(EXPERT_NAMES)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Official Minetrce Novice Benchmark Suite.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_OUT)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    blocks = vocab["blocks"]["token_to_id"]
    items = vocab["items"]["token_to_id"]
    entities = vocab["entities"]["token_to_id"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = load_policy(args.ckpt, device)
    rng = random.Random(123)
    print(f"[Benchmark] Loaded {args.ckpt} on {device}, running {args.trials} trials/task...")

    explore_trials: List[Dict[str, Any]] = []
    chop_trials: List[Dict[str, Any]] = []
    mine_trials: List[Dict[str, Any]] = []
    combat_trials: List[Dict[str, Any]] = []
    build_trials: List[Dict[str, Any]] = []

    with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
        env.spawn()
        env.set_tick_rate(200)
        env.send_command("gamerule doDaylightCycle false")
        env.send_command("time set 6000")
        _, info0 = env.observe()
        cx, cy, cz = int(math.floor(info0["pos"][0])), max(64, int(math.floor(info0["pos"][1]))), int(math.floor(info0["pos"][2]))

        for t_idx in range(args.trials):
            explore_trials.append(eval_explore(policy, env, device, cx, cy, cz, rng))
            chop_trials.append(eval_chop_tree(policy, env, device, blocks, items, cx, cy, cz, rng))
            mine_trials.append(eval_mine_ore(policy, env, device, blocks, items, cx, cy, cz, rng))
            combat_trials.append(eval_combat(policy, env, device, entities, items, cx, cy, cz, rng))
            build_trials.append(eval_build_tofu_house(policy, env, device, blocks, items, cx, cy, cz))
            print(f"[Trial {t_idx + 1}/{args.trials}] completed.")

    all_latencies = [
        t["avg_latency_ms"]
        for group in (explore_trials, chop_trials, mine_trials, combat_trials, build_trials)
        for t in group
    ]
    summary = {
        "benchmark": "minetrce-novice-suite-v1",
        "checkpoint": str(args.ckpt.name),
        "trials_per_task": args.trials,
        "avg_latency_ms": round(float(np.mean(all_latencies)), 2),
        "explore": {
            "reached_rate": round(float(np.mean([t["reached"] for t in explore_trials])), 3),
            "avg_moved_xz": round(float(np.mean([t["moved_xz"] for t in explore_trials])), 2),
            "avg_routing": _agg_routing(explore_trials),
        },
        "chop_tree": {
            "avg_logs_broken": round(float(np.mean([t["logs_broken"] for t in chop_trials])), 2),
            "max_logs_broken": int(max(t["logs_broken"] for t in chop_trials)),
            "avg_attack_ticks": round(float(np.mean([t["attack_ticks"] for t in chop_trials])), 1),
            "avg_routing": _agg_routing(chop_trials),
        },
        "mine_ore": {
            "avg_ores_mined": round(float(np.mean([t["ores_mined"] for t in mine_trials])), 2),
            "max_ores_mined": int(max(t["ores_mined"] for t in mine_trials)),
            "avg_attack_ticks": round(float(np.mean([t["attack_ticks"] for t in mine_trials])), 1),
            "avg_routing": _agg_routing(mine_trials),
        },
        "combat": {
            "zombie_killed_rate": round(float(np.mean([t["zombie_killed"] for t in combat_trials])), 3),
            "alive_rate": round(float(np.mean([t["alive"] for t in combat_trials])), 3),
            "avg_attack_ticks": round(float(np.mean([t["attack_ticks"] for t in combat_trials])), 1),
            "avg_routing": _agg_routing(combat_trials),
        },
        "build_tofu_house": {
            "avg_planks_placed": round(float(np.mean([t["planks_placed"] for t in build_trials])), 2),
            "max_planks_placed": int(max(t["planks_placed"] for t in build_trials)),
            "avg_use_ticks": round(float(np.mean([t["use_ticks"] for t in build_trials])), 1),
            "avg_routing": _agg_routing(build_trials),
        },
    }

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Benchmark Summary]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
