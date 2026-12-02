"""Build native tensor knowledge & internal Thought Chain dataset (zero LLM required)."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

MC_AI_ROOT = Path(__file__).resolve().parents[1]
if str(MC_AI_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_AI_ROOT.parent))

from mc_ai.spec.observation_action_spec import (
    ENTITY_FEAT_DIM,
    GoalType,
    HOTBAR_SIZE,
    MAX_ENTITIES,
    PlanToken,
    RADAR_SIZE,
    SELF_STATE_DIM,
    SkillExpert,
    THOUGHT_CHAIN_LEN,
    VOXEL_RADIUS,
    VOXEL_SIZE,
)

RAW_DIR = MC_AI_ROOT / "data" / "raw"
PROCESSED_DIR = MC_AI_ROOT / "data" / "processed"
OUT_PATH = PROCESSED_DIR / "native_mc_knowledge.npz"

VERSION_TO_ID: Dict[str, int] = {
    "1.21.1": 0,
    "1.20.4": 1,
    "1.18.2": 2,
    "1.16.5": 3,
}

ORE_TOOL_TIER: Dict[str, int] = {
    "coal_ore": 1,     # wood+
    "copper_ore": 2,   # stone+
    "iron_ore": 2,     # stone+
    "lapis_ore": 2,    # stone+
    "gold_ore": 3,     # iron+
    "redstone_ore": 3, # iron+
    "diamond_ore": 3,  # iron+
    "emerald_ore": 3,  # iron+
}


def _blank_sample(air_id: int) -> Dict[str, np.ndarray]:
    return {
        "voxels": np.full((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), air_id, dtype=np.int32),
        "radar_height": np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.float32),
        "radar_blocks": np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
        "radar_biomes": np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
        "entity_types": np.zeros((MAX_ENTITIES,), dtype=np.int32),
        "entity_feats": np.zeros((MAX_ENTITIES, ENTITY_FEAT_DIM - 1), dtype=np.float32),
        "entity_mask": np.zeros((MAX_ENTITIES,), dtype=bool),
        "self_state": np.zeros((SELF_STATE_DIM,), dtype=np.float32),
        "hotbar_items": np.zeros((HOTBAR_SIZE,), dtype=np.int32),
        "hotbar_counts": np.zeros((HOTBAR_SIZE,), dtype=np.float32),
        "goal_type": np.int64(GoalType.SURVIVE),
        "goal_target_item": np.int64(0),
        "goal_target_block": np.int64(0),
        "goal_target_entity": np.int64(0),
        "goal_rel_xyz": np.zeros((3,), dtype=np.float32),
        "mc_version_id": np.int64(0),
        "preferred_expert": np.int64(SkillExpert.ACTIVITY_SURVIVAL),
        # Knowledge & Thought Chain supervision targets (-1 / -1.0 = ignore mask)
        "k_think_mode": np.int64(-1),
        "k_thought_chain": np.full((THOUGHT_CHAIN_LEN,), -1, dtype=np.int64),
        "k_ore_target_y": np.float32(-1.0),
        "k_ore_dir": np.int64(-1),
        "k_tool_tier": np.int64(-1),
        "k_prereq_item": np.int64(-1),
    }


def _infer_tool_tier(harvest_tools: Dict[str, Any] | None, items_by_id: Dict[int, str]) -> int:
    if not harvest_tools:
        return 0
    names = [items_by_id.get(int(tid), "") for tid in harvest_tools.keys()]
    has_wood = any("wooden_" in n for n in names)
    has_stone = any("stone_" in n for n in names)
    has_iron = any("iron_" in n for n in names)
    has_diamond = any("diamond_" in n for n in names)
    if has_wood:
        return 1
    if has_stone:
        return 2
    if has_iron:
        return 3
    if has_diamond:
        return 4
    return 0


def build_native_knowledge_tensors(seed: int = 42) -> Dict[str, int]:
    rng = random.Random(seed)
    vocab = json.loads((PROCESSED_DIR / "vocab_1_21_1.json").read_text(encoding="utf-8"))
    ore_rules = json.loads((PROCESSED_DIR / "ore_rules_by_version.json").read_text(encoding="utf-8"))
    blocks_121 = json.loads((RAW_DIR / "1.21.1" / "blocks.json").read_text(encoding="utf-8"))
    items_121 = json.loads((RAW_DIR / "1.21.1" / "items.json").read_text(encoding="utf-8"))

    b_vocab = vocab["blocks"]["token_to_id"]
    i_vocab = vocab["items"]["token_to_id"]
    e_vocab = vocab["entities"]["token_to_id"]
    items_by_id = {int(it["id"]): str(it["name"]) for it in items_121}
    air_id = b_vocab["air"]
    stone_id = b_vocab["stone"]
    cobble_id = b_vocab["cobblestone"]

    samples: List[Dict[str, np.ndarray]] = []
    counts = {"ore_y": 0, "tech_tree": 0, "block_tier": 0, "adaptive_cot": 0}

    # 1. Cross-Version Ore Y-Level & Direction (4 versions x ores x 80 random Y)
    for ver, ver_id in VERSION_TO_ID.items():
        vdata = ore_rules["versions"][ver]
        y_min = vdata["world_height"]["min_y"]
        y_max = vdata["world_height"]["max_y"]
        for ore_name, info in vdata["ores"].items():
            best_y = int(info["best_y"])
            ore_bid = b_vocab.get(ore_name, 1)
            tier = ORE_TOOL_TIER.get(ore_name, 2)
            for _ in range(80):
                cur_y = rng.randint(max(-60, y_min + 2), min(250, y_max - 10))
                diff = best_y - cur_y
                if diff < -8:
                    ore_dir = 0  # go_lower
                    dir_tok = int(PlanToken.GO_LOWER_Y)
                elif diff > 8:
                    ore_dir = 2  # go_higher
                    dir_tok = int(PlanToken.GO_HIGHER_Y)
                else:
                    ore_dir = 1  # stay
                    dir_tok = int(PlanToken.STAY_Y_STRIP_MINE)

                s = _blank_sample(air_id)
                s["self_state"][0] = 1.0
                s["self_state"][1] = 1.0
                s["self_state"][9] = np.float32((cur_y + 64.0) / 384.0)
                s["mc_version_id"] = np.int64(ver_id)
                s["goal_type"] = np.int64(GoalType.MINE_ORE)
                s["goal_target_block"] = np.int64(ore_bid)
                s["preferred_expert"] = np.int64(SkillExpert.ACTIVITY_SURVIVAL)

                s["k_think_mode"] = np.int64(1)
                s["k_thought_chain"] = np.array(
                    [int(PlanToken.CHECK_VERSION_ORE_Y), dir_tok, int(PlanToken.EQUIP_PICKAXE), int(PlanToken.STAY_Y_STRIP_MINE)],
                    dtype=np.int64,
                )
                s["k_ore_target_y"] = np.float32((best_y + 64.0) / 384.0)
                s["k_ore_dir"] = np.int64(ore_dir)
                s["k_tool_tier"] = np.int64(tier)
                samples.append(s)
                counts["ore_y"] += 1

    # 2. Diamond-Gear & Survival Tech-Tree Prerequisites (hotbar current item -> next prereq item + PlanTokens)
    tech_transitions: List[Tuple[str, str, str, int, List[int]]] = [
        # (current_in_hotbar, goal_item, prereq_item, tool_tier, plan_tokens)
        ("air", "diamond_chestplate", "oak_log", 0, [PlanToken.NEED_WOOD_TOOLS, PlanToken.EQUIP_AXE, PlanToken.CRAFT_WORKBENCH, PlanToken.NEED_DIAMOND_GEAR]),
        ("oak_log", "diamond_chestplate", "crafting_table", 0, [PlanToken.CRAFT_WORKBENCH, PlanToken.NEED_WOOD_TOOLS, PlanToken.NEED_STONE_TOOLS, PlanToken.NEED_DIAMOND_GEAR]),
        ("wooden_pickaxe", "diamond_chestplate", "cobblestone", 1, [PlanToken.NEED_STONE_TOOLS, PlanToken.EQUIP_PICKAXE, PlanToken.NEED_IRON_TOOLS, PlanToken.NEED_DIAMOND_GEAR]),
        ("stone_pickaxe", "diamond_chestplate", "iron_ore", 2, [PlanToken.NEED_IRON_TOOLS, PlanToken.CHECK_VERSION_ORE_Y, PlanToken.EQUIP_PICKAXE, PlanToken.SMELT_ORE]),
        ("iron_ore", "diamond_chestplate", "furnace", 2, [PlanToken.SMELT_ORE, PlanToken.NEED_IRON_TOOLS, PlanToken.CHECK_VERSION_ORE_Y, PlanToken.NEED_DIAMOND_GEAR]),
        ("iron_ingot", "diamond_chestplate", "iron_pickaxe", 2, [PlanToken.NEED_IRON_TOOLS, PlanToken.EQUIP_PICKAXE, PlanToken.GO_LOWER_Y, PlanToken.NEED_DIAMOND_GEAR]),
        ("iron_pickaxe", "diamond_chestplate", "diamond", 3, [PlanToken.CHECK_VERSION_ORE_Y, PlanToken.GO_LOWER_Y, PlanToken.STAY_Y_STRIP_MINE, PlanToken.NEED_DIAMOND_GEAR]),
        ("diamond", "diamond_chestplate", "diamond_chestplate", 3, [PlanToken.NEED_DIAMOND_GEAR, PlanToken.CRAFT_WORKBENCH, PlanToken.GOAL_COMPLETE, PlanToken.GOAL_COMPLETE]),
        ("iron_pickaxe", "diamond_pickaxe", "diamond", 3, [PlanToken.CHECK_VERSION_ORE_Y, PlanToken.GO_LOWER_Y, PlanToken.STAY_Y_STRIP_MINE, PlanToken.NEED_DIAMOND_GEAR]),
        ("stone_pickaxe", "iron_pickaxe", "iron_ore", 2, [PlanToken.NEED_IRON_TOOLS, PlanToken.CHECK_VERSION_ORE_Y, PlanToken.EQUIP_PICKAXE, PlanToken.SMELT_ORE]),
        ("wooden_pickaxe", "stone_pickaxe", "cobblestone", 1, [PlanToken.NEED_STONE_TOOLS, PlanToken.EQUIP_PICKAXE, PlanToken.CRAFT_WORKBENCH, PlanToken.GOAL_COMPLETE]),
        ("oak_log", "crafting_table", "oak_planks", 0, [PlanToken.CRAFT_WORKBENCH, PlanToken.NEED_WOOD_TOOLS, PlanToken.GOAL_COMPLETE, PlanToken.GOAL_COMPLETE]),
    ]
    for cur_name, goal_name, prereq_name, tier, ptoks in tech_transitions:
        cur_id = 0 if cur_name == "air" else i_vocab.get(cur_name, 1)
        goal_id = i_vocab.get(goal_name, 1)
        prereq_id = i_vocab.get(prereq_name, 1)
        for _ in range(120):
            s = _blank_sample(air_id)
            s["self_state"][0] = 1.0
            s["self_state"][1] = 1.0
            s["self_state"][9] = np.float32((rng.randint(10, 80) + 64.0) / 384.0)
            if cur_id != 0:
                slot = rng.randint(0, 3)
                s["hotbar_items"][slot] = cur_id
                s["hotbar_counts"][slot] = np.float32(rng.uniform(0.02, 0.5))
            s["goal_type"] = np.int64(GoalType.CRAFT)
            s["goal_target_item"] = np.int64(goal_id)
            s["preferred_expert"] = np.int64(SkillExpert.ACTIVITY_SURVIVAL)

            s["k_think_mode"] = np.int64(1)
            s["k_thought_chain"] = np.array([int(x) for x in ptoks], dtype=np.int64)
            s["k_tool_tier"] = np.int64(tier)
            s["k_prereq_item"] = np.int64(prereq_id)
            samples.append(s)
            counts["tech_tree"] += 1

    # 3. Real 1.21.1 Block Harvest Tool Tiers
    valid_blocks = [b for b in blocks_121 if b["name"] in b_vocab and b["name"] not in ("air", "cave_air", "void_air")]
    for _ in range(1200):
        b = rng.choice(valid_blocks)
        bid = b_vocab[b["name"]]
        tier = _infer_tool_tier(b.get("harvestTools"), items_by_id)
        s = _blank_sample(air_id)
        s["self_state"][0] = 1.0
        s["self_state"][1] = 1.0
        s["voxels"][VOXEL_RADIUS + 1, VOXEL_RADIUS + 2, VOXEL_RADIUS] = bid
        s["goal_type"] = np.int64(GoalType.MINE_ORE)
        s["goal_target_block"] = np.int64(bid)
        s["k_tool_tier"] = np.int64(tier)
        samples.append(s)
        counts["block_tier"] += 1

    # 4. Adaptive Reflex vs Think Scenarios (Walled-off mob in farm vs Open hostile / Lava)
    zombie_id = e_vocab.get("zombie", 1)
    creeper_id = e_vocab.get("creeper", 1)
    for _ in range(300):
        # A: Walled-off mob while building mob farm -> think_mode=1 (IGNORE_WALLED_MOB)
        s = _blank_sample(air_id)
        s["self_state"][0] = 1.0
        s["self_state"][1] = 1.0
        # Place wall between bot and zombie at dz=+2
        s["voxels"][VOXEL_RADIUS : VOXEL_RADIUS + 3, VOXEL_RADIUS + 2, VOXEL_RADIUS - 1 : VOXEL_RADIUS + 2] = cobble_id
        dist = rng.uniform(4.0, 8.5)
        s["entity_types"][0] = zombie_id
        s["entity_feats"][0] = np.array([0.0, 0.0, dist, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, dist], dtype=np.float32)
        s["entity_mask"][0] = True
        s["goal_type"] = np.int64(GoalType.BUILD_BLUEPRINT)
        s["goal_target_block"] = np.int64(cobble_id)
        s["preferred_expert"] = np.int64(SkillExpert.MECHANICS_FARM)
        s["k_think_mode"] = np.int64(1)
        s["k_thought_chain"] = np.array(
            [int(PlanToken.IGNORE_WALLED_MOB), int(PlanToken.EQUIP_BLOCKS), int(PlanToken.BUILD_WATER_CHANNEL), int(PlanToken.GOAL_COMPLETE)],
            dtype=np.int64,
        )
        samples.append(s)
        counts["adaptive_cot"] += 1

        # B: Unblocked hostile right in front -> think_mode=0 (reflex ENGAGE_HOSTILE)
        s2 = _blank_sample(air_id)
        s2["self_state"][0] = rng.uniform(0.5, 0.95)
        s2["self_state"][1] = 0.9
        dist2 = rng.uniform(1.8, 4.5)
        eid = rng.choice([zombie_id, creeper_id])
        s2["entity_types"][0] = eid
        s2["entity_feats"][0] = np.array([rng.uniform(-1.0, 1.0), 0.0, dist2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, dist2], dtype=np.float32)
        s2["entity_mask"][0] = True
        s2["goal_type"] = np.int64(GoalType.COMBAT)
        s2["goal_target_entity"] = np.int64(eid)
        s2["preferred_expert"] = np.int64(SkillExpert.ACTIVITY_SURVIVAL)
        s2["k_think_mode"] = np.int64(0)
        s2["k_thought_chain"] = np.array(
            [int(PlanToken.NO_THINK), int(PlanToken.ENGAGE_HOSTILE), int(PlanToken.EQUIP_SWORD), int(PlanToken.NO_THINK)],
            dtype=np.int64,
        )
        samples.append(s2)
        counts["adaptive_cot"] += 1

        # C: In lava hazard -> think_mode=0 (reflex AVOID_LAVA_HAZARD)
        s3 = _blank_sample(air_id)
        s3["self_state"][0] = rng.uniform(0.3, 0.8)
        s3["self_state"][6] = 1.0  # in_lava = True
        s3["voxels"][VOXEL_RADIUS, VOXEL_RADIUS, VOXEL_RADIUS] = b_vocab.get("lava", stone_id)
        s3["goal_type"] = np.int64(GoalType.SURVIVE)
        s3["preferred_expert"] = np.int64(SkillExpert.ACTIVITY_SURVIVAL)
        s3["k_think_mode"] = np.int64(0)
        s3["k_thought_chain"] = np.array(
            [int(PlanToken.NO_THINK), int(PlanToken.AVOID_LAVA_HAZARD), int(PlanToken.NO_THINK), int(PlanToken.NO_THINK)],
            dtype=np.int64,
        )
        samples.append(s3)
        counts["adaptive_cot"] += 1

    rng.shuffle(samples)
    stacked = {k: np.stack([s[k] for s in samples], axis=0) for k in samples[0]}
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **stacked)
    return {"total": len(samples), **counts}


if __name__ == "__main__":
    summary = build_native_knowledge_tensors()
    print(f"Generated {summary['total']} native knowledge tensor samples -> {OUT_PATH}")
    print("Breakdown:", summary)
