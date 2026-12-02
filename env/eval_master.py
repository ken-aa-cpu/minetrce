"""Official Minetrce Master Benchmark Suite (closed-loop headless MC 1.21.1)."""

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
from mc_ai.env.eval_novice import _agg_routing, _predict_step, load_policy
from mc_ai.env.eval_veteran import eval_house_wall_2layer, eval_mob_farm_base
from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.models.mc_moe_policy import MCSkillMoEPolicy
from mc_ai.spec.observation_action_spec import (
    GoalPacket,
    GoalType,
    MAX_ENTITIES,
    SkillExpert,
    VOXEL_RADIUS,
    VOXEL_SIZE,
)

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"
DEFAULT_CKPT = MC_AI_ROOT / "checkpoints" / "minetrce-master-v1.pt"
DEFAULT_METRICS_OUT = MC_AI_ROOT / "checkpoints" / "master_v1_eval_metrics.json"


def _run_redstone_plan(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    air_id: int,
    plan: List[Tuple[int, int, int, int, int]],
    max_ticks: int = 100,
    seq_len: int = 16,
) -> Tuple[Any, Dict[str, Any], List[float], np.ndarray]:
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(4, dtype=np.float64)
    target_idx = 0
    obs, info = env.observe()

    for _ in range(max_ticks):
        if not info["alive"] or target_idx >= len(plan):
            break
        pos = info["pos"]
        bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])
        while target_idx < len(plan):
            tx, ty, tz, _, _ = plan[target_idx]
            rx, ry, rz = tx - bx + VOXEL_RADIUS, ty - by + VOXEL_RADIUS, tz - bz + VOXEL_RADIUS
            if 0 <= rx < VOXEL_SIZE and 0 <= ry < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                if int(obs.voxels[ry, rz, rx]) != air_id:
                    target_idx += 1
                    continue
            break
        if target_idx >= len(plan):
            break

        tx, ty, tz, blk_id, itm_id = plan[target_idx]
        goal = GoalPacket(
            goal_type=int(GoalType.BUILD_BLUEPRINT),
            target_block_id=blk_id,
            target_item_id=itm_id,
            target_rel_xyz=(tx + 0.5 - pos[0], ty - pos[1], tz + 0.5 - pos[2]),
            preferred_expert=int(SkillExpert.REDSTONE),
        )
        act, rw, lat = _predict_step(policy, history, obs, goal, device)
        latencies.append(lat)
        rw_sum += rw
        obs, info = env.step(act)

    n = max(1, len(latencies))
    return obs, info, latencies, rw_sum / n


def eval_redstone_circuit(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    blocks: Dict[str, int],
    items: Dict[str, int],
    cx: int,
    cy: int,
    cz: int,
) -> Dict[str, Any]:
    setup_flat_arena(env, cx, cy, cz)
    env.send_command(f"setblock {cx} {cy} {cz + 4} minecraft:redstone_lamp")
    env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 3.5)
    env.send_command("item replace entity ai_bot hotbar.1 with minecraft:redstone 64")
    env.send_command("item replace entity ai_bot hotbar.2 with minecraft:redstone_torch 16")

    wire_id = blocks["redstone_wire"]
    wire_item = items["redstone"]
    torch_id = blocks["redstone_torch"]
    torch_item = items["redstone_torch"]

    plan = [
        (cx, cy, cz + 3, wire_id, wire_item),
        (cx, cy, cz + 2, wire_id, wire_item),
        (cx, cy, cz + 1, wire_id, wire_item),
        (cx, cy, cz, wire_id, wire_item),
        (cx, cy, cz - 1, torch_id, torch_item),
    ]
    obs, info, latencies, routing = _run_redstone_plan(policy, env, device, blocks["air"], plan, max_ticks=100)
    placed = count_voxel_id(obs.voxels, wire_id) + count_voxel_id(obs.voxels, torch_id)
    return {
        "redstone_placed": placed,
        "alive": info["alive"],
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": routing,
    }


def eval_redstone_piston_gate(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    blocks: Dict[str, int],
    items: Dict[str, int],
    cx: int,
    cy: int,
    cz: int,
) -> Dict[str, Any]:
    setup_flat_arena(env, cx, cy, cz)
    env.send_command(f"setblock {cx + 1} {cy} {cz + 3} minecraft:piston[facing=up]")
    env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 3.5)
    env.send_command("item replace entity ai_bot hotbar.1 with minecraft:redstone 64")
    env.send_command("item replace entity ai_bot hotbar.2 with minecraft:repeater 16")
    env.send_command("item replace entity ai_bot hotbar.3 with minecraft:redstone_torch 16")

    wire_id = blocks["redstone_wire"]
    wire_item = items["redstone"]
    rep_id = blocks["repeater"]
    rep_item = items["repeater"]
    torch_id = blocks["redstone_torch"]
    torch_item = items["redstone_torch"]

    plan = [
        (cx, cy, cz + 3, wire_id, wire_item),
        (cx, cy, cz + 2, rep_id, rep_item),
        (cx, cy, cz + 1, wire_id, wire_item),
        (cx, cy, cz, torch_id, torch_item),
    ]
    obs, info, latencies, routing = _run_redstone_plan(policy, env, device, blocks["air"], plan, max_ticks=100)
    placed = (
        count_voxel_id(obs.voxels, wire_id)
        + count_voxel_id(obs.voxels, rep_id)
        + count_voxel_id(obs.voxels, torch_id)
    )
    return {
        "components_placed": placed,
        "alive": info["alive"],
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": routing,
    }


def eval_end_crystal_combat(
    policy: MCSkillMoEPolicy,
    env: HeadlessMCEnv,
    device: torch.device,
    entities: Dict[str, int],
    cx: int,
    cy: int,
    cz: int,
    rng: random.Random,
    seq_len: int = 16,
) -> Dict[str, Any]:
    setup_flat_arena(env, cx, cy, cz)
    env.send_command(f"fill {cx - 6} {cy - 1} {cz - 6} {cx + 6} {cy - 1} {cz + 6} minecraft:end_stone")
    env.send_command(f"setblock {cx} {cy} {cz + 3} minecraft:obsidian")
    env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 2.5)
    env.send_command("item replace entity ai_bot hotbar.0 with minecraft:diamond_sword 1")
    env.send_command("effect give ai_bot minecraft:resistance 30 3 true")
    env.send_command(f"summon minecraft:end_crystal {cx + 0.5} {cy + 1} {cz + 3.5}")
    angle = rng.uniform(0, 2 * math.pi)
    dist_m = rng.uniform(3.8, 5.0)
    mx = cx + 0.5 + math.cos(angle) * dist_m
    mz = cz + 0.5 + math.sin(angle) * dist_m
    env.send_command(f"summon minecraft:zombie {mx:.2f} {cy} {mz:.2f}")
    obs, info = env.observe()

    crystal_id = entities["end_crystal"]
    zombie_id = entities["zombie"]
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    latencies: List[float] = []
    rw_sum = np.zeros(4, dtype=np.float64)
    atk_ticks = 0
    crystal_destroyed = False
    mob_killed = False

    for _ in range(100):
        if not info["alive"]:
            break
        has_crystal = any(
            obs.entity_mask[i] and int(obs.entities[i, 0]) == crystal_id
            for i in range(MAX_ENTITIES)
        )
        has_hostile = any(
            obs.entity_mask[i] and (int(obs.entities[i, 0]) == zombie_id or float(obs.entities[i, 10]) > 0.5)
            for i in range(MAX_ENTITIES)
        )
        if not has_crystal:
            crystal_destroyed = True
        if crystal_destroyed and not has_hostile:
            mob_killed = True
            break

        goal = GoalPacket(
            goal_type=int(GoalType.COMBAT),
            target_entity_id=crystal_id if has_crystal else zombie_id,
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
        "crystal_destroyed": crystal_destroyed,
        "mob_killed": mob_killed,
        "alive": info["alive"],
        "attack_ticks": atk_ticks,
        "steps": len(latencies),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "routing": rw_sum / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Official Minetrce Master Benchmark Suite.")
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
    rng = random.Random(789)
    print(f"[Master Benchmark] Loaded {args.ckpt} on {device}, running {args.trials} trials/task...")

    circuit_trials, piston_trials, end_trials, farm_trials, house_trials = [], [], [], [], []
    with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
        env.spawn()
        env.set_tick_rate(200)
        env.send_command("gamerule doDaylightCycle false")
        env.send_command("time set 6000")
        _, info0 = env.observe()
        cx, cy, cz = (
            int(math.floor(info0["pos"][0])),
            max(64, int(math.floor(info0["pos"][1]))),
            int(math.floor(info0["pos"][2])),
        )

        for t_idx in range(args.trials):
            circuit_trials.append(eval_redstone_circuit(policy, env, device, blocks, items, cx, cy, cz))
            piston_trials.append(eval_redstone_piston_gate(policy, env, device, blocks, items, cx, cy, cz))
            end_trials.append(eval_end_crystal_combat(policy, env, device, entities, cx, cy, cz, rng))
            farm_trials.append(eval_mob_farm_base(policy, env, device, blocks, items, cx, cy, cz))
            house_trials.append(eval_house_wall_2layer(policy, env, device, blocks, items, cx, cy, cz))
            print(f"[Master Trial {t_idx + 1}/{args.trials}] completed.")

    all_latencies = [
        t["avg_latency_ms"]
        for grp in (circuit_trials, piston_trials, end_trials, farm_trials, house_trials)
        for t in grp
    ]
    summary = {
        "benchmark": "minetrce-master-suite-v1",
        "checkpoint": str(args.ckpt.name),
        "trials_per_task": args.trials,
        "avg_latency_ms": round(float(np.mean(all_latencies)), 2),
        "redstone_circuit": {
            "avg_redstone_placed": round(float(np.mean([t["redstone_placed"] for t in circuit_trials])), 2),
            "max_redstone_placed": int(max(t["redstone_placed"] for t in circuit_trials)),
            "avg_routing": _agg_routing(circuit_trials),
        },
        "redstone_piston_gate": {
            "avg_components_placed": round(float(np.mean([t["components_placed"] for t in piston_trials])), 2),
            "max_components_placed": int(max(t["components_placed"] for t in piston_trials)),
            "avg_routing": _agg_routing(piston_trials),
        },
        "end_crystal_combat": {
            "crystal_destroyed_rate": round(float(np.mean([t["crystal_destroyed"] for t in end_trials])), 3),
            "mob_killed_rate": round(float(np.mean([t["mob_killed"] for t in end_trials])), 3),
            "alive_rate": round(float(np.mean([t["alive"] for t in end_trials])), 3),
            "avg_attack_ticks": round(float(np.mean([t["attack_ticks"] for t in end_trials])), 1),
            "avg_routing": _agg_routing(end_trials),
        },
        "mob_farm_retention": {
            "avg_cobble_placed": round(float(np.mean([t["cobble_placed"] for t in farm_trials])), 2),
            "max_cobble_placed": int(max(t["cobble_placed"] for t in farm_trials)),
            "avg_routing": _agg_routing(farm_trials),
        },
        "house_wall_retention": {
            "avg_planks_placed": round(float(np.mean([t["planks_placed"] for t in house_trials])), 2),
            "max_planks_placed": int(max(t["planks_placed"] for t in house_trials)),
            "avg_routing": _agg_routing(house_trials),
        },
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Master Benchmark Summary]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
