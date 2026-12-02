"""100% Local Zero-API RSI Data Flywheel for minetrce (Phase A/B/C/D)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from mc_ai.env.collect_novice_data import (
    count_voxel_id,
    find_nearest_voxel,
    randomize_initial_heading,
    setup_flat_arena,
)
from mc_ai.env.eval_novice import _predict_step, load_policy
from mc_ai.env.local_teacher import LocalRescueTeacher, MistakeDetector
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
    encode_action,
    observation_to_tensors,
)
from mc_ai.train.train_foundation_a100 import (
    FoundationSequenceDataset,
    probe_semantic_zero_shot,
)
from mc_ai.train.train_native_knowledge_policy import (
    NativeKnowledgeDataset,
    evaluate_knowledge,
    probe_version_ore_levels,
)
from mc_ai.train.train_novice_from_scratch import compute_losses

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"
DEFAULT_CKPT = MC_AI_ROOT / "checkpoints" / "minetrce-foundation-v1.pt"
DEFAULT_OUT_CKPT = MC_AI_ROOT / "checkpoints" / "minetrce-flywheel-c1.pt"
DEFAULT_METRICS_OUT = MC_AI_ROOT / "checkpoints" / "rsi_flywheel_c1_metrics.json"
DEFAULT_DAGGER_OUT = MC_AI_ROOT / "data" / "trajectories" / "flywheel_cycle1_dagger.npz"

FLYWHEEL_TASKS: Tuple[str, ...] = (
    "real_chop_wood",
    "real_mine_ore",
    "real_combat_survive",
    "real_build_redstone",
)

KNOWLEDGE_HEAD_PREFIXES: Tuple[str, ...] = (
    "ore_target_y_head.",
    "ore_dir_head.",
    "tool_tier_head.",
    "prereq_item_head.",
)


def count_inventory_items(obs: ObservationPacket, item_ids: Optional[Sequence[int]] = None) -> int:
    """Count total items (or specific item IDs) across hotbar and inventory summary."""
    target_set = {int(i) for i in item_ids if int(i) > 0} if item_ids else None
    total = 0
    for idx in range(len(obs.hotbar_items)):
        iid = int(obs.hotbar_items[idx])
        if iid <= 0:
            continue
        if target_set is None or iid in target_set:
            total += int(round(float(obs.hotbar_counts[idx]) * 64.0))
    for idx in range(len(obs.inv_summary_ids)):
        iid = int(obs.inv_summary_ids[idx])
        if iid <= 0:
            continue
        if target_set is None or iid in target_set:
            total += int(round(float(obs.inv_summary_counts[idx]) * 64.0))
    return total


def count_hostiles(obs: ObservationPacket) -> int:
    return sum(
        1
        for i in range(MAX_ENTITIES)
        if obs.entity_mask[i] and float(obs.entities[i, 10]) > 0.5
    )


def filter_episode_steps(steps: List[Dict[str, Any]], episode_won: bool) -> List[Dict[str, Any]]:
    """Local physics win-filter: keep native+teacher on wins; keep ONLY teacher slices on losses."""
    if episode_won:
        return list(steps)
    return [s for s in steps if bool(s.get("is_teacher", False))]


def _step_to_record(
    ep_id: int,
    task_id: int,
    obs: ObservationPacket,
    goal: GoalPacket,
    action: ActionPacket,
    is_teacher: bool,
) -> Dict[str, Any]:
    t = observation_to_tensors(obs, goal)
    enc = encode_action(action)
    rec: Dict[str, Any] = {
        "episode_id": np.int64(ep_id),
        "task_id": np.int64(task_id),
        "is_teacher": is_teacher,
        "act_movement": enc["movement"],
        "act_dyaw": np.int64(enc["dyaw_idx"]),
        "act_dpitch": np.int64(enc["dpitch_idx"]),
        "act_attack": np.int64(enc["attack_mine"]),
        "act_use": np.int64(enc["use_place"]),
        "act_hotbar": np.int64(enc["hotbar_slot_idx"]),
    }
    for k in (
        "voxels",
        "radar_height",
        "radar_blocks",
        "radar_biomes",
        "entity_types",
        "entity_feats",
        "entity_mask",
        "self_state",
        "hotbar_items",
        "hotbar_counts",
        "inv_summary_ids",
        "inv_summary_counts",
        "goal_type",
        "goal_target_item",
        "goal_target_block",
        "goal_target_entity",
        "goal_rel_xyz",
        "mc_version_id",
        "preferred_expert",
    ):
        rec[k] = t[k]
    return rec


def _save_records_npz(records: List[Dict[str, Any]], out_path: Path) -> int:
    if not records:
        raise ValueError("No trajectory records to save.")
    keys = [k for k in records[0].keys() if k != "is_teacher"]
    packed = {k: np.stack([r[k] for r in records], axis=0) for k in keys}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **packed)
    return len(records)


def _setup_flywheel_task(
    env: HeadlessMCEnv,
    task_name: str,
    vocab: Dict[str, Any],
    rng: random.Random,
    base_cx: int,
    base_cy: int,
    base_cz: int,
) -> Dict[str, Any]:
    blocks = vocab["blocks"]["token_to_id"]
    items = vocab["items"]["token_to_id"]
    entities = vocab["entities"]["token_to_id"]

    env.send_command("gamerule doTileDrops true")
    env.send_command("gamerule doMobLoot true")
    env.send_command("gamerule doDaylightCycle false")
    env.send_command("weather clear")
    env.send_command("kill @e[type=!player,distance=..48]")

    if task_name in ("real_chop_wood", "real_mine_ore", "real_combat_survive"):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = rng.uniform(70.0, 220.0)
        rx = int(round(math.cos(ang) * rad))
        rz = int(round(math.sin(ang) * rad))
        env.send_command(f"time set {18000 if task_name == 'real_combat_survive' else 6000}")
        env.send_command(f"difficulty {'normal' if task_name == 'real_combat_survive' else 'peaceful'}")
        env.reset(x=float(rx), y=120.0, z=float(rz), clear_inventory=True)
        env.send_command(f"spreadplayers {rx} {rz} 2 12 false {env.bot_name}")
        env.step(ActionPacket())
        obs, info = randomize_initial_heading(env, rng)
        pos = info["pos"]
        bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])

        if task_name == "real_chop_wood":
            blk_name = rng.choice([b for b in ("oak_log", "birch_log", "spruce_log") if b in blocks])
            blk_id = blocks[blk_name]
            itm_id = items[blk_name]
            slot = rng.randint(0, 8)
            env.send_command(f"item replace entity {env.bot_name} hotbar.{slot} with minecraft:iron_axe 1")
            if find_nearest_voxel(obs.voxels, blk_id, pos) is None:
                h_rad = math.radians(info["yaw"])
                tx = bx + int(round(-math.sin(h_rad) * 4.0))
                tz = bz + int(round(math.cos(h_rad) * 4.0))
                env.send_command(f"fill {tx} {by} {tz} {tx} {by + 3} {tz} minecraft:{blk_name}")
            obs, info = env.step(ActionPacket())
            return {
                "obs": obs,
                "info": info,
                "goal_type": int(GoalType.CHOP_TREE),
                "target_block_id": blk_id,
                "target_item_id": itm_id,
                "target_entity_id": 0,
                "expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                "watch_item_ids": [itm_id],
                "plan": None,
            }

        if task_name == "real_mine_ore":
            blk_name = rng.choice([b for b in ("coal_ore", "iron_ore", "copper_ore") if b in blocks])
            blk_id = blocks[blk_name]
            drop_name = {"coal_ore": "coal", "iron_ore": "raw_iron", "copper_ore": "raw_copper"}.get(blk_name, blk_name)
            itm_id = items.get(drop_name, items.get(blk_name, 0))
            slot = rng.randint(0, 8)
            env.send_command(f"item replace entity {env.bot_name} hotbar.{slot} with minecraft:iron_pickaxe 1")
            h_rad = math.radians(info["yaw"])
            tx = bx + int(round(-math.sin(h_rad) * 4.0))
            tz = bz + int(round(math.cos(h_rad) * 4.0))
            env.send_command(f"fill {tx} {by} {tz} {tx + 1} {by + 1} {tz + 1} minecraft:{blk_name}")
            obs, info = env.step(ActionPacket())
            return {
                "obs": obs,
                "info": info,
                "goal_type": int(GoalType.MINE_ORE),
                "target_block_id": blk_id,
                "target_item_id": itm_id,
                "target_entity_id": 0,
                "expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                "watch_item_ids": [itm_id, items.get(blk_name, 0)],
                "plan": None,
            }

        # real_combat_survive
        slots = rng.sample(range(9), 2)
        sword_slot, food_slot = slots[0], slots[1]
        env.send_command(f"item replace entity {env.bot_name} hotbar.{sword_slot} with minecraft:iron_sword 1")
        env.send_command(f"item replace entity {env.bot_name} hotbar.{food_slot} with minecraft:cooked_beef 16")
        mob_name = rng.choice([m for m in ("zombie", "skeleton", "spider") if m in entities])
        mob_id = entities[mob_name]
        for _ in range(2):
            m_ang = rng.uniform(0.0, 2.0 * math.pi)
            dist_m = rng.uniform(5.0, 7.5)
            mx = pos[0] + math.cos(m_ang) * dist_m
            mz = pos[2] + math.sin(m_ang) * dist_m
            env.send_command(f"summon minecraft:{mob_name} {mx:.1f} {pos[1] + 0.5:.1f} {mz:.1f}")
        obs, info = env.step(ActionPacket())
        return {
            "obs": obs,
            "info": info,
            "goal_type": int(GoalType.COMBAT),
            "target_block_id": 0,
            "target_item_id": items["iron_sword"],
            "target_entity_id": mob_id,
            "expert": int(SkillExpert.ACTIVITY_SURVIVAL),
            "watch_item_ids": [items.get("rotten_flesh", 0), items.get("bone", 0), items.get("string", 0)],
            "plan": None,
        }

    # real_build_redstone
    env.send_command("time set 6000")
    env.send_command("difficulty peaceful")
    setup_flat_arena(env, base_cx, base_cy, base_cz)
    env.send_command(f"setblock {base_cx} {base_cy} {base_cz + 4} minecraft:redstone_lamp")
    env.reset(x=base_cx + 0.5, y=base_cy + 0.1, z=base_cz - 3.5, clear_inventory=True)
    env.send_command("item replace entity ai_bot hotbar.1 with minecraft:redstone 64")
    env.send_command("item replace entity ai_bot hotbar.2 with minecraft:redstone_torch 16")
    obs, info = env.step(ActionPacket())

    wire_id = blocks["redstone_wire"]
    wire_item = items["redstone"]
    torch_id = blocks["redstone_torch"]
    torch_item = items["redstone_torch"]
    plan = [
        (base_cx, base_cy, base_cz + 3, wire_id, wire_item),
        (base_cx, base_cy, base_cz + 2, wire_id, wire_item),
        (base_cx, base_cy, base_cz + 1, wire_id, wire_item),
        (base_cx, base_cy, base_cz, wire_id, wire_item),
        (base_cx, base_cy, base_cz - 1, torch_id, torch_item),
    ]
    return {
        "obs": obs,
        "info": info,
        "goal_type": int(GoalType.BUILD_BLUEPRINT),
        "target_block_id": wire_id,
        "target_item_id": wire_item,
        "target_entity_id": 0,
        "expert": int(SkillExpert.REDSTONE),
        "watch_item_ids": [],
        "plan": plan,
    }


def _build_step_goal(
    task_name: str,
    setup_state: Dict[str, Any],
    obs: ObservationPacket,
    info: Dict[str, Any],
    air_id: int,
    plan_idx: int,
) -> Tuple[GoalPacket, int, int]:
    pos = info["pos"]
    bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])

    if task_name == "real_build_redstone" and setup_state["plan"] is not None:
        plan = setup_state["plan"]
        while plan_idx < len(plan):
            tx, ty, tz, _, _ = plan[plan_idx]
            rx, ry, rz = tx - bx + VOXEL_RADIUS, ty - by + VOXEL_RADIUS, tz - bz + VOXEL_RADIUS
            if 0 <= rx < VOXEL_SIZE and 0 <= ry < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                if int(obs.voxels[ry, rz, rx]) != air_id:
                    plan_idx += 1
                    continue
            break
        if plan_idx < len(plan):
            tx, ty, tz, blk_id, itm_id = plan[plan_idx]
            goal = GoalPacket(
                goal_type=int(GoalType.BUILD_BLUEPRINT),
                target_block_id=blk_id,
                target_item_id=itm_id,
                target_rel_xyz=(tx + 0.5 - pos[0], ty - pos[1], tz + 0.5 - pos[2]),
                preferred_expert=int(SkillExpert.REDSTONE),
            )
            return goal, plan_idx, len(plan) - plan_idx

        goal = GoalPacket(
            goal_type=int(GoalType.BUILD_BLUEPRINT),
            target_block_id=setup_state["target_block_id"],
            target_item_id=setup_state["target_item_id"],
            target_rel_xyz=(0.0, 0.0, 0.0),
            preferred_expert=int(SkillExpert.REDSTONE),
        )
        return goal, plan_idx, 0

    if task_name in ("real_chop_wood", "real_mine_ore"):
        blk_id = setup_state["target_block_id"]
        target_xyz = find_nearest_voxel(obs.voxels, blk_id, pos)
        rel = (
            (target_xyz[0] - pos[0], target_xyz[1] - pos[1], target_xyz[2] - pos[2])
            if target_xyz is not None
            else (0.0, 0.0, 0.0)
        )
        tgt_count = count_voxel_id(obs.voxels, blk_id)
        goal = GoalPacket(
            goal_type=setup_state["goal_type"],
            target_block_id=blk_id,
            target_item_id=setup_state["target_item_id"],
            target_rel_xyz=rel,
            preferred_expert=setup_state["expert"],
        )
        return goal, plan_idx, tgt_count

    # real_combat_survive
    hostiles = [
        obs.entities[i]
        for i in range(MAX_ENTITIES)
        if obs.entity_mask[i] and float(obs.entities[i, 10]) > 0.5
    ]
    rel = (0.0, 0.0, 0.0)
    if hostiles:
        hostiles.sort(key=lambda e: float(e[11]))
        rel = (float(hostiles[0][1]), float(hostiles[0][2]), float(hostiles[0][3]))
    goal = GoalPacket(
        goal_type=int(GoalType.COMBAT),
        target_entity_id=setup_state["target_entity_id"],
        target_item_id=setup_state["target_item_id"],
        target_rel_xyz=rel,
        preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
    )
    return goal, plan_idx, len(hostiles)


def run_episode(
    env: HeadlessMCEnv,
    policy: MCSkillMoEPolicy,
    device: torch.device,
    vocab: Dict[str, Any],
    task_name: str,
    task_id: int,
    ep_id: int,
    rng: random.Random,
    base_cx: int,
    base_cy: int,
    base_cz: int,
    teacher: Optional[LocalRescueTeacher] = None,
    max_ticks: int = 90,
    seq_len: int = 16,
    rescue_ticks: int = 20,
    collect_dagger: bool = False,
) -> Dict[str, Any]:
    """Run one closed-loop episode; teacher=None guarantees pure-native evaluation."""
    air_id = int(vocab["blocks"]["token_to_id"]["air"])
    state = _setup_flywheel_task(env, task_name, vocab, rng, base_cx, base_cy, base_cz)
    obs: ObservationPacket = state["obs"]
    info: Dict[str, Any] = state["info"]

    init_items = count_inventory_items(obs, state["watch_item_ids"]) if state["watch_item_ids"] else 0
    init_blocks = (
        count_voxel_id(obs.voxels, state["target_block_id"]) if state["target_block_id"] > 0 else 0
    )
    init_hostiles = count_hostiles(obs)
    max_items_gained = 0
    max_blocks_broken = 0
    max_mobs_killed = 0
    max_blocks_placed = 0

    detector = MistakeDetector(window_size=15)
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)
    steps: List[Dict[str, Any]] = []
    plan_idx = 0
    rescue_remaining = 0
    active_mistake: Optional[str] = None
    spin_events = 0
    stuck_events = 0
    whiff_events = 0
    teacher_steps = 0
    ep_steps = 0
    back_steps = 0
    jump_steps = 0

    for _ in range(max_ticks):
        if not info["alive"]:
            break
        if task_name == "real_build_redstone" and state["plan"] is not None and plan_idx >= len(state["plan"]):
            break

        goal, plan_idx, tgt_count = _build_step_goal(task_name, state, obs, info, air_id, plan_idx)
        cur_items = count_inventory_items(obs, state["watch_item_ids"]) if state["watch_item_ids"] else 0
        items_gained = max(0, cur_items - init_items)
        max_items_gained = max(max_items_gained, items_gained)

        if teacher is not None and rescue_remaining > 0:
            action = teacher.act(obs, info, goal, vocab, mistake=active_mistake)
            is_teacher = True
            rescue_remaining -= 1
            if rescue_remaining == 0:
                active_mistake = None
            teacher_steps += 1
        else:
            action, _, _ = _predict_step(policy, history, obs, goal, device)
            is_teacher = False

        ep_steps += 1
        if action.back:
            back_steps += 1
        if action.jump:
            jump_steps += 1

        if collect_dagger:
            steps.append(_step_to_record(ep_id, task_id, obs, goal, action, is_teacher))

        obs, info = env.step(action)

        # Update physics progress trackers
        cur_items_after = count_inventory_items(obs, state["watch_item_ids"]) if state["watch_item_ids"] else 0
        max_items_gained = max(max_items_gained, max(0, cur_items_after - init_items))
        if task_name in ("real_chop_wood", "real_mine_ore"):
            cur_blocks = count_voxel_id(obs.voxels, state["target_block_id"])
            max_blocks_broken = max(max_blocks_broken, max(0, init_blocks - cur_blocks))
        elif task_name == "real_combat_survive":
            cur_hostiles = count_hostiles(obs)
            max_mobs_killed = max(max_mobs_killed, max(0, init_hostiles - cur_hostiles))
        elif task_name == "real_build_redstone":
            wire_cnt = count_voxel_id(obs.voxels, vocab["blocks"]["token_to_id"]["redstone_wire"])
            torch_cnt = count_voxel_id(obs.voxels, vocab["blocks"]["token_to_id"]["redstone_torch"])
            max_blocks_placed = max(max_blocks_placed, wire_cnt + torch_cnt)

        # Mistake detection
        progress_scalar = cur_items_after + max_blocks_placed + max_mobs_killed
        mistake = detector.update(
            x=info["pos"][0],
            z=info["pos"][2],
            yaw=info["yaw"],
            attack_mine=action.attack_mine,
            target_count=tgt_count,
            items_count=progress_scalar,
        )
        if mistake == "spinning":
            spin_events += 1
        elif mistake == "stuck":
            stuck_events += 1
        elif mistake == "whiffing":
            whiff_events += 1

        if mistake is not None and teacher is not None and rescue_remaining == 0:
            rescue_remaining = rescue_ticks
            active_mistake = mistake
            detector.reset()

    if task_name in ("real_chop_wood", "real_mine_ore"):
        won = (max_items_gained > 0) or (max_blocks_broken > 0)
        effective_items = max_items_gained
    elif task_name == "real_combat_survive":
        won = bool(info["alive"]) and (max_mobs_killed > 0 or max_items_gained > 0)
        effective_items = max_items_gained + max_mobs_killed
    else:
        won = max_blocks_placed >= 1
        effective_items = max_blocks_placed

    kept_steps = filter_episode_steps(steps, won) if collect_dagger else []
    return {
        "task": task_name,
        "won": bool(won),
        "alive": bool(info["alive"]),
        "items_gained": int(effective_items),
        "raw_items_gained": int(max_items_gained),
        "blocks_broken": int(max_blocks_broken),
        "mobs_killed": int(max_mobs_killed),
        "blocks_placed": int(max_blocks_placed),
        "spin_triggered": spin_events > 0,
        "stuck_triggered": stuck_events > 0,
        "whiff_triggered": whiff_events > 0,
        "spin_events": spin_events,
        "stuck_events": stuck_events,
        "whiff_events": whiff_events,
        "teacher_steps": teacher_steps,
        "total_steps": len(steps),
        "ep_steps": ep_steps,
        "back_steps": back_steps,
        "jump_steps": jump_steps,
        "back_rate": round(back_steps / max(1, ep_steps), 4),
        "jump_rate": round(jump_steps / max(1, ep_steps), 4),
        "kept_steps": kept_steps,
    }


def evaluate_pure_native(
    env: HeadlessMCEnv,
    policy: MCSkillMoEPolicy,
    device: torch.device,
    vocab: Dict[str, Any],
    eval_episodes: int,
    base_cx: int,
    base_cy: int,
    base_cz: int,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Phase A / Phase D: Pure-native evaluation with LocalRescueTeacher COMPLETELY REMOVED."""
    rng = random.Random(seed)
    results: List[Dict[str, Any]] = []
    per_task: Dict[str, Dict[str, Any]] = {}
    ep_id = 0

    for t_id, t_name in enumerate(FLYWHEEL_TASKS):
        t_res: List[Dict[str, Any]] = []
        for _ in range(eval_episodes):
            res = run_episode(
                env=env,
                policy=policy,
                device=device,
                vocab=vocab,
                task_name=t_name,
                task_id=t_id,
                ep_id=ep_id,
                rng=rng,
                base_cx=base_cx,
                base_cy=base_cy,
                base_cz=base_cz,
                teacher=None,  # Teacher OFF
                collect_dagger=False,
            )
            ep_id += 1
            t_res.append(res)
            results.append(res)
        per_task[t_name] = {
            "native_win_rate": round(float(np.mean([r["won"] for r in t_res])), 4),
            "spin_rate": round(float(np.mean([r["spin_triggered"] for r in t_res])), 4),
            "stuck_rate": round(float(np.mean([r["stuck_triggered"] for r in t_res])), 4),
            "back_rate": round(float(sum(r["back_steps"] for r in t_res) / max(1, sum(r["ep_steps"] for r in t_res))), 4),
            "jump_rate": round(float(sum(r["jump_steps"] for r in t_res) / max(1, sum(r["ep_steps"] for r in t_res))), 4),
            "avg_items_gained": round(float(np.mean([r["items_gained"] for r in t_res])), 3),
        }

    return {
        "native_win_rate": round(float(np.mean([r["won"] for r in results])), 4),
        "spin_rate": round(float(np.mean([r["spin_triggered"] for r in results])), 4),
        "stuck_rate": round(float(np.mean([r["stuck_triggered"] for r in results])), 4),
        "back_rate": round(float(sum(r["back_steps"] for r in results) / max(1, sum(r["ep_steps"] for r in results))), 4),
        "jump_rate": round(float(sum(r["jump_steps"] for r in results) / max(1, sum(r["ep_steps"] for r in results))), 4),
        "avg_items_gained": round(float(np.mean([r["items_gained"] for r in results])), 3),
        "total_episodes": len(results),
        "per_task": per_task,
    }


def _kl_logits(cur_logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    cur_log_p = F.log_softmax(cur_logits.float().flatten(0, 1), dim=-1)
    ref_p = F.softmax(ref_logits.float().flatten(0, 1), dim=-1)
    return F.kl_div(cur_log_p, ref_p, reduction="batchmean")


def _compute_kl_anchor_loss(out: Dict[str, torch.Tensor], ref_out: Dict[str, torch.Tensor]) -> torch.Tensor:
    kl_loss = (
        _kl_logits(out["dyaw_logits"], ref_out["dyaw_logits"])
        + _kl_logits(out["dpitch_logits"], ref_out["dpitch_logits"])
        + _kl_logits(out["attack_logits"], ref_out["attack_logits"])
        + _kl_logits(out["use_logits"], ref_out["use_logits"])
    )
    move_mse = F.mse_loss(
        torch.sigmoid(out["movement_logits"].float()),
        torch.sigmoid(ref_out["movement_logits"].float()),
    )
    return kl_loss + move_mse


def _finetune_cycle(
    ckpt_in: Path,
    ckpt_out: Path,
    dagger_path: Path,
    vocab: Dict[str, Any],
    device: torch.device,
    epochs: int,
    lr: float,
    batch_size: int,
    grad_accum_steps: int,
    seq_len: int,
    kl_coef: float = 0.15,
    ref_ckpt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Phase C: Anti-forgetting replay fine-tuning with frozen knowledge heads & KL anchor."""
    ckpt = torch.load(ckpt_in, map_location=device, weights_only=False)
    cfg = MCPolicyConfig(**ckpt["config"])
    policy = MCSkillMoEPolicy(cfg).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.set_stage("master")
    policy.unfreeze_experts([int(e) for e in SkillExpert])

    # Freeze native knowledge heads so zero MC knowledge is forgotten
    frozen_names: List[str] = []
    for name, param in policy.named_parameters():
        if name.startswith(KNOWLEDGE_HEAD_PREFIXES):
            param.requires_grad = False
            frozen_names.append(name)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    use_amp = use_bf16 or use_fp16

    # Frozen reference copy of starting Cycle 0 policy for KL-divergence anchoring (runs under bf16 autocast)
    ref_policy: Optional[MCSkillMoEPolicy] = None
    if kl_coef > 0.0:
        anchor_path = ref_ckpt_path if ref_ckpt_path is not None else ckpt_in
        ref_ckpt = ckpt if anchor_path == ckpt_in else torch.load(anchor_path, map_location=device, weights_only=False)
        ref_cfg = MCPolicyConfig(**ref_ckpt["config"])
        ref_policy = MCSkillMoEPolicy(ref_cfg).to(device)
        ref_policy.load_state_dict(ref_ckpt["model_state_dict"])
        ref_policy.set_stage("master")
        ref_policy.eval()
        for p in ref_policy.parameters():
            p.requires_grad = False

    dagger_npz = np.load(dagger_path)
    dagger_arrays = {k: dagger_npz[k] for k in dagger_npz.files}
    dagger_eps = {int(x) for x in np.unique(dagger_arrays["episode_id"])}
    dagger_ds = FoundationSequenceDataset(dagger_arrays, dagger_eps, seq_len=seq_len, stride=1)

    replay_paths = [
        MC_AI_ROOT / "data" / "trajectories" / "open_world_v1_dataset.npz",
        MC_AI_ROOT / "data" / "trajectories" / "novice_v3_dataset.npz",
        MC_AI_ROOT / "data" / "trajectories" / "veteran_v1_dataset.npz",
        MC_AI_ROOT / "data" / "trajectories" / "master_v1_dataset.npz",
    ]
    atk_pos = float((dagger_arrays["act_attack"] == 1).sum())
    atk_neg = float((dagger_arrays["act_attack"] == 0).sum())
    use_pos = float((dagger_arrays["act_use"] == 1).sum())
    use_neg = float((dagger_arrays["act_use"] == 0).sum())
    move_pos = dagger_arrays["act_movement"].sum(axis=0).astype(np.float64)
    move_neg = float(len(dagger_arrays["act_movement"])) - move_pos

    rng = np.random.default_rng(2026)
    replay_sets: List[Dataset] = []
    for rp in replay_paths:
        if not rp.is_file():
            continue
        r_npz = np.load(rp)
        r_arrays = {k: r_npz[k] for k in r_npz.files}
        eps = sorted({int(x) for x in np.unique(r_arrays["episode_id"])})
        rng.shuffle(eps)
        keep_eps = set(eps[: max(2, int(len(eps) * 0.50))])
        replay_sets.append(FoundationSequenceDataset(r_arrays, keep_eps, seq_len=seq_len, stride=5))
        atk_pos += float((r_arrays["act_attack"] == 1).sum())
        atk_neg += float((r_arrays["act_attack"] == 0).sum())
        use_pos += float((r_arrays["act_use"] == 1).sum())
        use_neg += float((r_arrays["act_use"] == 0).sum())
        r_move_pos = r_arrays["act_movement"].sum(axis=0).astype(np.float64)
        move_pos += r_move_pos
        move_neg += float(len(r_arrays["act_movement"])) - r_move_pos

    # Enforce balanced ~60% existing replay + ~40% new DAgger/verified-win windows
    train_sets: List[Dataset] = []
    n_dagger_raw = len(dagger_ds)
    replay_ds: Optional[Dataset] = ConcatDataset(replay_sets) if replay_sets else None
    n_replay_raw = len(replay_ds) if replay_ds is not None else 0
    if n_dagger_raw > 0 and replay_ds is not None and n_replay_raw > 0:
        repeat_n = max(1, min(8, int(round((0.40 / 0.60) * n_replay_raw / n_dagger_raw))))
        n_dagger_eff = repeat_n * n_dagger_raw
        n_replay_target = int(round(n_dagger_eff * (0.60 / 0.40)))
        if n_replay_raw > n_replay_target and n_replay_target > 0:
            sel_idx = rng.choice(n_replay_raw, size=n_replay_target, replace=False)
            replay_final: Dataset = Subset(replay_ds, sel_idx.tolist())
        else:
            replay_final = replay_ds
        n_replay_eff = len(replay_final)
        train_sets = [dagger_ds] * repeat_n + [replay_final]
    else:
        if n_dagger_raw > 0:
            train_sets.append(dagger_ds)
        if replay_ds is not None and n_replay_raw > 0:
            train_sets.append(replay_ds)
        n_dagger_eff = n_dagger_raw
        n_replay_eff = n_replay_raw

    replay_ratio = round(n_replay_eff / max(1, n_replay_eff + n_dagger_eff), 4)
    dagger_ratio = round(n_dagger_eff / max(1, n_replay_eff + n_dagger_eff), 4)

    attack_weights = torch.tensor([1.0, min(6.0, max(1.0, atk_neg) / max(1.0, atk_pos))], device=device)
    use_weights = torch.tensor([1.0, min(8.0, max(1.0, use_neg) / max(1.0, use_pos))], device=device)
    move_pos_weight = torch.tensor(
        [1.2, 1.0, 1.0, 1.0, 3.5, 1.0, 1.5],
        dtype=torch.float32,
        device=device,
    )
    print(f"[Phase C] movement_pos_weight={[round(float(x), 2) for x in move_pos_weight.tolist()]}")
    train_ds = ConcatDataset(train_sets)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    k_path = MC_AI_ROOT / "data" / "processed" / "native_mc_knowledge.npz"
    k_npz = np.load(k_path)
    k_arrays = {k: k_npz[k] for k in k_npz.files}
    k_val_ds = NativeKnowledgeDataset(k_arrays, np.arange(min(400, len(k_arrays["goal_type"]))))
    k_val_loader = DataLoader(k_val_ds, batch_size=64, shuffle=False)

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    t0 = time.perf_counter()
    epoch_losses: List[float] = []
    epoch_kl_losses: List[float] = []
    for ep in range(1, epochs + 1):
        policy.train()
        ep_loss = 0.0
        ep_kl = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for b_idx, batch in enumerate(train_loader, start=1):
            dev_batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = policy(dev_batch)
                loss, _ = compute_losses(
                    out,
                    dev_batch,
                    attack_weights,
                    use_weights,
                    movement_pos_weight=move_pos_weight,
                )
                kl_val = 0.0
                if ref_policy is not None and kl_coef > 0.0:
                    with torch.no_grad():
                        ref_out = ref_policy(dev_batch)
                    kl_loss = _compute_kl_anchor_loss(out, ref_out)
                    loss = loss + kl_coef * kl_loss
                    kl_val = float(kl_loss.item())
                scaled_loss = loss / max(1, grad_accum_steps)
            scaler.scale(scaled_loss).backward()
            if b_idx % max(1, grad_accum_steps) == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            ep_loss += float(loss.item())
            ep_kl += kl_val
            steps += 1
        if steps % max(1, grad_accum_steps) != 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        avg_loss = ep_loss / max(1, steps)
        avg_kl = ep_kl / max(1, steps)
        epoch_losses.append(round(avg_loss, 4))
        epoch_kl_losses.append(round(avg_kl, 4))
        print(f"[Phase C Epoch {ep}/{epochs}] loss={avg_loss:.4f} kl={avg_kl:.4f} (batches={steps})")

    if ref_policy is not None:
        del ref_policy
        if device.type == "cuda":
            torch.cuda.empty_cache()

    policy.eval()
    k_eval = evaluate_knowledge(policy, k_val_loader, device, amp_dtype, use_amp)
    ver_probes = probe_version_ore_levels(policy, vocab, device)
    sem_probes = probe_semantic_zero_shot(policy, vocab, device)

    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": "master",
            "model_name": ckpt_out.stem,
            "config": cfg.__dict__,
            "vocab_sizes": ckpt.get("vocab_sizes", vocab["sizes"]),
            "semantic_tables_loaded": ckpt.get("semantic_tables_loaded", True),
            "model_state_dict": policy.state_dict(),
            "knowledge_eval": k_eval,
        },
        ckpt_out,
    )
    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bf16": use_bf16,
        "kl_coef": kl_coef,
        "lr": lr,
        "epochs": epochs,
        "frozen_knowledge_params": len(frozen_names),
        "dagger_steps": int(len(dagger_arrays["episode_id"])),
        "dagger_windows": len(dagger_ds),
        "dagger_effective_windows": n_dagger_eff,
        "replay_windows": n_replay_eff,
        "replay_ratio": replay_ratio,
        "dagger_ratio": dagger_ratio,
        "total_train_windows": len(train_ds),
        "epoch_losses": epoch_losses,
        "epoch_kl_losses": epoch_kl_losses,
        "knowledge_eval": k_eval,
        "version_probes": ver_probes,
        "semantic_zero_shot_probes": sem_probes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="100% Local Zero-API RSI Data Flywheel for minetrce.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--cycle-id", type=int, default=1)
    parser.add_argument("--episodes-per-task", type=int, default=6)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--tick-rate", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--kl-coef", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--dagger-out", type=Path, default=None)
    args = parser.parse_args()

    if args.out is None:
        args.out = MC_AI_ROOT / "checkpoints" / f"minetrce-flywheel-c{args.cycle_id}.pt"
    if args.metrics_out is None:
        args.metrics_out = MC_AI_ROOT / "checkpoints" / f"rsi_flywheel_c{args.cycle_id}_metrics.json"
    if args.dagger_out is None:
        args.dagger_out = MC_AI_ROOT / "data" / "trajectories" / f"flywheel_cycle{args.cycle_id}_dagger.npz"

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = LocalRescueTeacher(vocab)
    current_ckpt = args.ckpt
    cycle_reports: List[Dict[str, Any]] = []

    for cycle_idx in range(1, args.cycles + 1):
        print(f"\n=== RSI Flywheel Cycle {cycle_idx}/{args.cycles} (ckpt={current_ckpt.name}) ===")
        policy = load_policy(current_ckpt, device)

        # Phase A & B: Single headless Fabric 1.21.1 server on port 25599
        with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
            env.spawn()
            env.set_tick_rate(args.tick_rate)
            _, info0 = env.observe()
            base_cx = int(math.floor(info0["pos"][0]))
            base_cy = max(64, int(math.floor(info0["pos"][1])))
            base_cz = int(math.floor(info0["pos"][2]))

            print("[Phase A] Baseline Pure-Native Eval (Teacher OFF)...")
            baseline_eval = evaluate_pure_native(
                env, policy, device, vocab, args.eval_episodes, base_cx, base_cy, base_cz, seed=2026
            )
            print("[Phase A Result]", json.dumps(baseline_eval, indent=2))

            print(f"[Phase B] DAgger Flywheel Rollout ({args.episodes_per_task} eps/task = {args.episodes_per_task * len(FLYWHEEL_TASKS)} eps)...")
            rng = random.Random(3000 + cycle_idx)
            dagger_records: List[Dict[str, Any]] = []
            rollout_wins = 0
            rollout_total = 0
            ep_id = 0
            for t_id, t_name in enumerate(FLYWHEEL_TASKS):
                for _ in range(args.episodes_per_task):
                    res = run_episode(
                        env=env,
                        policy=policy,
                        device=device,
                        vocab=vocab,
                        task_name=t_name,
                        task_id=t_id,
                        ep_id=ep_id,
                        rng=rng,
                        base_cx=base_cx,
                        base_cy=base_cy,
                        base_cz=base_cz,
                        teacher=teacher,
                        collect_dagger=True,
                    )
                    ep_id += 1
                    rollout_total += 1
                    if res["won"]:
                        rollout_wins += 1
                    dagger_records.extend(res["kept_steps"])
                    print(
                        f"  [{t_name}] won={res['won']} items={res['items_gained']} "
                        f"teacher={res['teacher_steps']} kept={len(res['kept_steps'])}/{res['total_steps']}"
                    )

        saved_steps = _save_records_npz(dagger_records, args.dagger_out)
        print(f"[Phase B Done] Saved {saved_steps} filtered DAgger steps -> {args.dagger_out}")

        # Phase C: Anti-Forgetting Replay Fine-Tuning (MC server closed)
        del policy
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"[Phase C] Anti-Forgetting Replay Fine-Tuning (bf16, kl_coef={args.kl_coef})...")
        train_stats = _finetune_cycle(
            ckpt_in=current_ckpt,
            ckpt_out=args.out,
            dagger_path=args.dagger_out,
            vocab=vocab,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seq_len=args.seq_len,
            kl_coef=args.kl_coef,
            ref_ckpt_path=args.ckpt,
        )

        # Phase D: Post-Cycle Pure-Native Eval (Teacher OFF) + Gating
        policy_new = load_policy(args.out, device)
        with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
            env.spawn()
            env.set_tick_rate(args.tick_rate)
            _, info0 = env.observe()
            base_cx = int(math.floor(info0["pos"][0]))
            base_cy = max(64, int(math.floor(info0["pos"][1])))
            base_cz = int(math.floor(info0["pos"][2]))

            print("[Phase D] Post-Cycle Pure-Native Eval (Teacher OFF)...")
            post_eval = evaluate_pure_native(
                env, policy_new, device, vocab, args.eval_episodes, base_cx, base_cy, base_cz, seed=2026
            )
            print("[Phase D Result]", json.dumps(post_eval, indent=2))

        promoted = (
            post_eval["native_win_rate"] > baseline_eval["native_win_rate"]
            or (
                post_eval["native_win_rate"] == baseline_eval["native_win_rate"]
                and (
                    (post_eval["spin_rate"] + post_eval["stuck_rate"])
                    < (baseline_eval["spin_rate"] + baseline_eval["stuck_rate"])
                    or post_eval["avg_items_gained"] > baseline_eval["avg_items_gained"]
                )
            )
        )
        cycle_num = args.cycle_id if args.cycles == 1 else cycle_idx
        cycle_report = {
            "cycle": cycle_num,
            "base_checkpoint": current_ckpt.name,
            "new_checkpoint": args.out.name,
            "cycle0_pure_native": baseline_eval,
            f"cycle{cycle_num}_pure_native": post_eval,
            "dagger_rollout_win_rate": round(rollout_wins / max(1, rollout_total), 4),
            "dagger_kept_steps": saved_steps,
            "train_stats": train_stats,
            "promoted": bool(promoted),
        }
        cycle_reports.append(cycle_report)
        if promoted:
            current_ckpt = args.out

    payload = cycle_reports[-1] if len(cycle_reports) == 1 else {"cycles": cycle_reports}
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[RSI Flywheel Complete] Metrics saved -> {args.metrics_out}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
