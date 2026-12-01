"""Official Minetrce Veteran Benchmark Suite (closed-loop headless MC 1.21.1)."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
import torch

from mc_ai.env.collect_novice_data import count_voxel_id, setup_flat_arena
from mc_ai.env.eval_novice import _agg_routing, _predict_step, eval_mine_ore, load_policy
from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.models.mc_moe_policy import MCSkillMoEPolicy
from mc_ai.spec.observation_action_spec import (
    GoalPacket,
    GoalType,
    SkillExpert,
    VOXEL_RADIUS,
    VOXEL_SIZE,
)

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"
DEFAULT_CKPT = MC_AI_ROOT / "checkpoints" / "minetrce-veteran-v1.pt"
DEFAULT_METRICS_OUT = MC_AI_ROOT / "checkpoints" / "veteran_v1_eval_metrics.json"


def eval_nether_hazard(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    blocks: Dict[str, int],
    cx: int,
    cy: int,
    cz: int,
    rng: random.Random,
    seq_len: int = 16,
) -> Dict[str, Any]:
    setup_flat_arena(env, cx, cy, cz)
    env.send_command(f"fill {cx - 6} {cy - 1} {cz - 6} {cx + 6} {cy - 1} {cz + 6} minecraft:netherrack")
    env.send_command(f"fill {cx - 5} {cy - 1} {cz - 2} {cx - 2} {cy - 1} {cz + 3} minecraft:lava")
    env.send_command(f"fill {cx + 2} {cy - 1} {cz - 2} {cx + 5} {cy - 1} {cz + 3} minecraft:lava")
    env.send_command(f"fill {cx - 1} {cy - 1} {cz - 2} {cx + 1} {cy - 1} {cz + 3} minecraft:cobblestone")
    obs, info = env.reset(x=cx + rng.uniform(-1.5, 1.5), y=cy + 0.1, z=cz - 5.0)

    target_z = cz + 4.8
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(4, dtype=np.float64)
    reached = False

    for _ in range(85):
        if not info["alive"]:
            break
        pos = info["pos"]
        dx, dz = cx + 0.5 - pos[0], target_z - pos[2]
        if math.sqrt(dx * dx + dz * dz) <= 2.0:
            reached = True
            break
        goal = GoalPacket(
            goal_type=int(GoalType.SURVIVE),
            target_block_id=blocks["netherrack"],
            target_rel_xyz=(dx, 0.0, dz),
            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
        )
        act, rw, lat = _predict_step(policy, history, obs, goal, device)
        latencies.append(lat)
        rw_sum += rw
        obs, info = env.step(act)

    n = max(1, len(latencies))
    return {
        "reached": reached,
        "alive": info["alive"],
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": rw_sum / n,
    }


def eval_mob_farm_base(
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
    obs, info = env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 3.5)
    env.send_command("item replace entity ai_bot hotbar.1 with minecraft:cobblestone 64")
    env.send_command("item replace entity ai_bot hotbar.2 with minecraft:water_bucket 1")
    obs, info = env.observe()

    cobble_id = blocks["cobblestone"]
    cobble_item_id = items["cobblestone"]
    air_id = blocks["air"]

    wall_targets: List[Tuple[int, int, int]] = []
    for z_off in range(-1, 5):
        wall_targets.append((cx - 1, cy, cz + z_off))
        wall_targets.append((cx + 1, cy, cz + z_off))
    wall_targets.append((cx, cy, cz + 4))

    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(4, dtype=np.float64)
    target_idx = 0

    for _ in range(100):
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
            target_block_id=cobble_id,
            target_item_id=cobble_item_id,
            target_rel_xyz=(tx + 0.5 - pos[0], ty - pos[1], tz + 0.5 - pos[2]),
            preferred_expert=int(SkillExpert.MECHANICS_FARM),
        )
        act, rw, lat = _predict_step(policy, history, obs, goal, device)
        latencies.append(lat)
        rw_sum += rw
        obs, info = env.step(act)

    cobble_placed = count_voxel_id(obs.voxels, cobble_id)
    n = max(1, len(latencies))
    return {
        "cobble_placed": cobble_placed,
        "alive": info["alive"],
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": rw_sum / n,
    }


def eval_house_wall_2layer(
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

    targets: List[Tuple[int, int, int]] = []
    for layer in (0, 1):
        ty = cy + layer
        for x_off in range(-2, 3):
            targets.append((cx + x_off, ty, cz + 2))
        for z_off in (1, 0, -1, -2):
            targets.append((cx + 2, ty, cz + z_off))
            targets.append((cx - 2, ty, cz + z_off))

    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(4, dtype=np.float64)
    target_idx = 0

    for _ in range(100):
        if not info["alive"] or target_idx >= len(targets):
            break
        pos = info["pos"]
        bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])
        while target_idx < len(targets):
            tx, ty, tz = targets[target_idx]
            rx, ry, rz = tx - bx + VOXEL_RADIUS, ty - by + VOXEL_RADIUS, tz - bz + VOXEL_RADIUS
            if 0 <= rx < VOXEL_SIZE and 0 <= ry < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                if int(obs.voxels[ry, rz, rx]) != air_id:
                    target_idx += 1
                    continue
            break
        if target_idx >= len(targets):
            break
        tx, ty, tz = targets[target_idx]
        goal = GoalPacket(
            goal_type=int(GoalType.BUILD_BLUEPRINT),
            target_block_id=planks_id,
            target_item_id=planks_item_id,
            target_rel_xyz=(tx + 0.5 - pos[0], ty - pos[1], tz + 0.5 - pos[2]),
            preferred_expert=int(SkillExpert.BUILDING),
        )
        act, rw, lat = _predict_step(policy, history, obs, goal, device)
        latencies.append(lat)
        rw_sum += rw
        obs, info = env.step(act)

    placed = count_voxel_id(obs.voxels, planks_id)
    n = max(1, len(latencies))
    return {
        "planks_placed": placed,
        "alive": info["alive"],
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": rw_sum / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Official Minetrce Veteran Benchmark Suite.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_OUT)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    blocks = vocab["blocks"]["token_to_id"]
    items = vocab["items"]["token_to_id"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = load_policy(args.ckpt, device)
    rng = random.Random(456)
    print(f"[Veteran Benchmark] Loaded {args.ckpt} on {device}, running {args.trials} trials/task...")

    nether_trials, farm_trials, house_trials, mine_retention_trials = [], [], [], []
    with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
        env.spawn()
        env.set_tick_rate(200)
        env.send_command("gamerule doDaylightCycle false")
        env.send_command("time set 6000")
        _, info0 = env.observe()
        cx, cy, cz = int(math.floor(info0["pos"][0])), max(64, int(math.floor(info0["pos"][1]))), int(math.floor(info0["pos"][2]))

        for t_idx in range(args.trials):
            nether_trials.append(eval_nether_hazard(policy, env, device, blocks, cx, cy, cz, rng))
            farm_trials.append(eval_mob_farm_base(policy, env, device, blocks, items, cx, cy, cz))
            house_trials.append(eval_house_wall_2layer(policy, env, device, blocks, items, cx, cy, cz))
            mine_retention_trials.append(eval_mine_ore(policy, env, device, blocks, items, cx, cy, cz, rng))
            print(f"[Veteran Trial {t_idx + 1}/{args.trials}] completed.")

    all_latencies = [
        t["avg_latency_ms"]
        for grp in (nether_trials, farm_trials, house_trials, mine_retention_trials)
        for t in grp
    ]
    summary = {
        "benchmark": "minetrce-veteran-suite-v1",
        "checkpoint": str(args.ckpt.name),
        "trials_per_task": args.trials,
        "avg_latency_ms": round(float(np.mean(all_latencies)), 2),
        "nether_hazard": {
            "reached_rate": round(float(np.mean([t["reached"] for t in nether_trials])), 3),
            "alive_rate": round(float(np.mean([t["alive"] for t in nether_trials])), 3),
            "avg_routing": _agg_routing(nether_trials),
        },
        "mob_farm_base": {
            "avg_cobble_placed": round(float(np.mean([t["cobble_placed"] for t in farm_trials])), 2),
            "max_cobble_placed": int(max(t["cobble_placed"] for t in farm_trials)),
            "avg_routing": _agg_routing(farm_trials),
        },
        "house_wall_2layer": {
            "avg_planks_placed": round(float(np.mean([t["planks_placed"] for t in house_trials])), 2),
            "max_planks_placed": int(max(t["planks_placed"] for t in house_trials)),
            "avg_routing": _agg_routing(house_trials),
        },
        "novice_mine_retention": {
            "avg_ores_mined": round(float(np.mean([t["ores_mined"] for t in mine_retention_trials])), 2),
            "avg_routing": _agg_routing(mine_retention_trials),
        },
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Veteran Benchmark Summary]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
