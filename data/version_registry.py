"""Dynamic Minecraft version registry, rule lookup, and version-agnostic semantic tag tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

MC_AI_ROOT = Path(__file__).resolve().parents[1]
if str(MC_AI_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_AI_ROOT.parent))

from mc_ai.data.fetch_mc_knowledge import download_minecraft_data
from mc_ai.spec.observation_action_spec import UNK_TOKEN_ID

RAW_DIR = MC_AI_ROOT / "data" / "raw"
PROCESSED_DIR = MC_AI_ROOT / "data" / "processed"
VOCAB_PATH = PROCESSED_DIR / "vocab_1_21_1.json"
ORE_RULES_PATH = PROCESSED_DIR / "ore_rules_by_version.json"
SEMANTIC_TABLES_PATH = PROCESSED_DIR / "semantic_tables_1_21_1.npz"

ANCHOR_VERSIONS: Tuple[str, ...] = ("1.16.5", "1.21.1", "26.1")

# 16-dim block semantic vector:
# [0:is_air, 1:is_solid, 2:is_liquid, 3:is_hazard, 4:is_log_wood, 5:is_planks_building,
#  6:is_ore, 7:is_redstone, 8:is_functional, 9:is_foliage_dirt, 10:is_stone_ground,
#  11:hardness_norm, 12:needs_pickaxe, 13:needs_axe, 14:needs_shovel, 15:min_tool_tier_norm]
BLOCK_SEMANTIC_DIM: int = 16

# 12-dim item semantic vector:
# [0:is_pickaxe, 1:is_axe, 2:is_sword, 3:is_shovel, 4:is_ranged_weapon, 5:is_armor,
#  6:is_food, 7:is_block_placeable, 8:is_redstone_item, 9:is_fuel_or_ore,
#  10:tier_norm, 11:food_points_norm]
ITEM_SEMANTIC_DIM: int = 12


def _parse_version_tuple(version: str) -> Tuple[int, ...]:
    parts: List[int] = []
    for p in version.split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _infer_min_tool_tier(name: str, hardness: float) -> float:
    n = name.lower()
    if any(k in n for k in ("obsidian", "ancient_debris", "respawn_anchor", "crying_obsidian")):
        return 1.0  # diamond (tier 4 / 4)
    if any(k in n for k in ("diamond_ore", "emerald_ore", "gold_ore", "redstone_ore")):
        return 0.75  # iron (tier 3 / 4)
    if any(k in n for k in ("iron_ore", "copper_ore", "lapis_ore", "raw_iron_block", "raw_copper_block")):
        return 0.50  # stone (tier 2 / 4)
    if any(k in n for k in ("stone", "cobblestone", "deepslate", "coal_ore", "netherrack", "end_stone", "bricks")):
        return 0.25  # wood (tier 1 / 4)
    if hardness >= 20.0:
        return 1.0
    if hardness >= 3.0:
        return 0.5
    return 0.0


def extract_block_semantic_vector(block_entry: Dict[str, Any]) -> np.ndarray:
    """Convert a minecraft-data block entry into a version-agnostic 16-dim semantic vector."""
    vec = np.zeros((BLOCK_SEMANTIC_DIM,), dtype=np.float32)
    name = str(block_entry.get("name", "")).lower()
    material = str(block_entry.get("material", "")).lower()
    bbox = str(block_entry.get("boundingBox", "empty")).lower()
    raw_h = block_entry.get("hardness")
    hardness = 50.0 if raw_h is None else max(0.0, float(raw_h))

    is_air = name in ("air", "cave_air", "void_air")
    is_liquid = name in ("water", "lava", "flowing_water", "flowing_lava", "bubble_column")
    is_solid = (bbox == "block") and not is_air and not is_liquid
    is_hazard = any(
        k in name
        for k in (
            "lava",
            "fire",
            "magma",
            "cactus",
            "sweet_berry_bush",
            "wither_rose",
            "campfire",
            "powder_snow",
        )
    )
    is_log_wood = name.endswith(("_log", "_stem", "_wood", "_hyphae"))
    is_planks_building = any(
        k in name
        for k in (
            "planks",
            "cobblestone",
            "bricks",
            "terracotta",
            "concrete",
            "sandstone",
            "polished_",
            "smooth_stone",
        )
    )
    is_ore = "_ore" in name or name == "ancient_debris"
    is_redstone = any(
        k in name
        for k in (
            "redstone",
            "repeater",
            "comparator",
            "piston",
            "observer",
            "dispenser",
            "dropper",
            "hopper",
            "lever",
            "button",
            "pressure_plate",
            "target",
            "crafter",
        )
    )
    is_functional = any(
        k in name
        for k in (
            "crafting_table",
            "furnace",
            "blast_furnace",
            "smoker",
            "chest",
            "barrel",
            "anvil",
            "smithing_table",
            "enchanting_table",
            "brewing_stand",
            "_bed",
            "portal",
        )
    )
    is_foliage_dirt = any(
        k in name
        for k in ("leaves", "dirt", "grass_block", "sand", "gravel", "mud", "clay", "moss", "mycelium", "podzol")
    )
    is_stone_ground = any(
        k in name
        for k in ("stone", "deepslate", "netherrack", "end_stone", "basalt", "blackstone", "tuff", "andesite", "granite", "diorite")
    )

    needs_pickaxe = "pickaxe" in material or is_ore or (is_stone_ground and not is_foliage_dirt)
    needs_axe = "axe" in material or is_log_wood or "planks" in name
    needs_shovel = "shovel" in material or any(k in name for k in ("dirt", "grass_block", "sand", "gravel", "clay", "mud"))

    vec[0] = float(is_air)
    vec[1] = float(is_solid)
    vec[2] = float(is_liquid)
    vec[3] = float(is_hazard)
    vec[4] = float(is_log_wood)
    vec[5] = float(is_planks_building)
    vec[6] = float(is_ore)
    vec[7] = float(is_redstone)
    vec[8] = float(is_functional)
    vec[9] = float(is_foliage_dirt)
    vec[10] = float(is_stone_ground)
    vec[11] = float(min(1.0, hardness / 50.0))
    vec[12] = float(needs_pickaxe)
    vec[13] = float(needs_axe)
    vec[14] = float(needs_shovel)
    vec[15] = float(_infer_min_tool_tier(name, hardness))
    return vec


def extract_item_semantic_vector(
    item_entry: Dict[str, Any],
    food_map: Dict[str, float],
    block_names: Set[str],
) -> np.ndarray:
    """Convert a minecraft-data item entry into a version-agnostic 12-dim semantic vector."""
    vec = np.zeros((ITEM_SEMANTIC_DIM,), dtype=np.float32)
    name = str(item_entry.get("name", "")).lower()

    tier = 0.0
    if name.startswith("wooden_") or "leather_" in name:
        tier = 0.2
    elif name.startswith("stone_") or "chainmail_" in name or name.startswith("golden_"):
        tier = 0.4
    elif name.startswith("iron_"):
        tier = 0.6
    elif name.startswith("diamond_"):
        tier = 0.8
    elif name.startswith("netherite_"):
        tier = 1.0

    food_pts = float(food_map.get(name, 0.0))
    vec[0] = float(name.endswith("_pickaxe"))
    vec[1] = float(name.endswith("_axe"))
    vec[2] = float(name.endswith("_sword") or name in ("trident", "mace"))
    vec[3] = float(name.endswith("_shovel"))
    vec[4] = float(name in ("bow", "crossbow", "arrow", "spectral_arrow", "tipped_arrow", "wind_charge"))
    vec[5] = float(any(name.endswith(s) for s in ("_helmet", "_chestplate", "_leggings", "_boots")) or name == "shield")
    vec[6] = float(food_pts > 0.0)
    vec[7] = float(name in block_names)
    vec[8] = float(
        any(k in name for k in ("redstone", "repeater", "comparator", "piston", "observer", "lever", "crafter"))
    )
    vec[9] = float(
        any(k in name for k in ("coal", "charcoal", "ingot", "diamond", "emerald", "netherite", "raw_", "blaze_rod", "stick"))
    )
    vec[10] = float(tier)
    vec[11] = float(min(1.0, food_pts / 20.0))
    return vec


def build_semantic_tables(vocab: Dict[str, Any], version: str = "1.21.1") -> Dict[str, np.ndarray]:
    """Build semantic lookup tables aligned to canonical vocab token IDs."""
    ver_dir = RAW_DIR / version
    blocks_list = json.loads((ver_dir / "blocks.json").read_text(encoding="utf-8"))
    items_list = json.loads((ver_dir / "items.json").read_text(encoding="utf-8"))
    foods_list = json.loads((ver_dir / "foods.json").read_text(encoding="utf-8"))

    blocks_by_name = {b["name"]: b for b in blocks_list}
    items_by_name = {it["name"]: it for it in items_list}
    food_map = {f["name"]: float(f.get("foodPoints", 0.0)) for f in foods_list}
    block_names = set(blocks_by_name.keys())

    b_tok2id: Dict[str, int] = vocab["blocks"]["token_to_id"]
    i_tok2id: Dict[str, int] = vocab["items"]["token_to_id"]

    block_sem = np.zeros((len(b_tok2id), BLOCK_SEMANTIC_DIM), dtype=np.float32)
    for name, idx in b_tok2id.items():
        if name in blocks_by_name:
            block_sem[idx] = extract_block_semantic_vector(blocks_by_name[name])

    item_sem = np.zeros((len(i_tok2id), ITEM_SEMANTIC_DIM), dtype=np.float32)
    for name, idx in i_tok2id.items():
        if name in items_by_name:
            item_sem[idx] = extract_item_semantic_vector(items_by_name[name], food_map, block_names)

    SEMANTIC_TABLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SEMANTIC_TABLES_PATH, block_semantics=block_sem, item_semantics=item_sem)
    return {"block_semantics": block_sem, "item_semantics": item_sem}


class VersionRuleLookup:
    """External zero-hallucination rule, recipe, and semantic fallback lookup across MC versions."""

    def __init__(self, vocab: Optional[Dict[str, Any]] = None) -> None:
        self.vocab = vocab or json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        self.ore_rules = json.loads(ORE_RULES_PATH.read_text(encoding="utf-8"))
        self._cache: Dict[str, Dict[str, Any]] = {}

    def _load_version(self, version: str) -> Dict[str, Any]:
        if version not in self._cache:
            ver_dir = RAW_DIR / version
            if not ver_dir.is_dir():
                raise FileNotFoundError(f"Cached version '{version}' not found under {RAW_DIR}")
            blocks = json.loads((ver_dir / "blocks.json").read_text(encoding="utf-8"))
            items = json.loads((ver_dir / "items.json").read_text(encoding="utf-8"))
            recipes = json.loads((ver_dir / "recipes.json").read_text(encoding="utf-8"))
            foods = json.loads((ver_dir / "foods.json").read_text(encoding="utf-8"))
            self._cache[version] = {
                "blocks_by_name": {b["name"]: b for b in blocks},
                "items_by_id": {int(it["id"]): it["name"] for it in items},
                "items_by_name": {it["name"]: it for it in items},
                "recipes": recipes,
                "food_map": {f["name"]: float(f.get("foodPoints", 0.0)) for f in foods},
            }
        return self._cache[version]

    def world_rules(self, version: str) -> Dict[str, Any]:
        vt = _parse_version_tuple(version)
        is_modern_world = vt >= (1, 18, 0)
        is_post_1_20 = vt >= (1, 20, 0)
        is_post_1_9 = vt >= (1, 9, 0)
        ore_key = "1.16.5" if vt < (1, 18, 0) else "1.21.1"
        ore_entry = self.ore_rules.get("versions", {}).get(ore_key, {}).get("ores", {})
        ore_opt = {k: v.get("best_y") for k, v in ore_entry.items() if isinstance(v, dict) and "best_y" in v}
        return {
            "version": version,
            "min_y": -64 if is_modern_world else 0,
            "max_y": 320 if is_modern_world else 256,
            "mob_spawn_max_light": 0 if is_modern_world else 7,
            "has_attack_cooldown": is_post_1_9,
            "needs_smithing_template": is_post_1_20,
            "ore_optimal_y": ore_opt,
        }

    def lookup_recipe(self, version: str, item_name: str) -> Optional[List[str]]:
        data = self._load_version(version)
        item_entry = data["items_by_name"].get(item_name)
        if not item_entry:
            return None
        recipes_for_item = data["recipes"].get(str(item_entry["id"]))
        if not recipes_for_item:
            return None
        first = recipes_for_item[0]
        ing_ids: List[int] = []
        if "inShape" in first:
            for row in first["inShape"]:
                for cell in row:
                    if isinstance(cell, int):
                        ing_ids.append(cell)
        elif "ingredients" in first:
            for cell in first["ingredients"]:
                if isinstance(cell, int):
                    ing_ids.append(cell)
        return [data["items_by_id"].get(i, f"id:{i}") for i in ing_ids]

    def describe_unknown_block(self, version: str, block_name: str) -> Tuple[int, np.ndarray]:
        """Return (vocab_id_or_UNK, 16-dim semantic vector) for any block in `version`, including unseen future blocks."""
        tok_id = int(self.vocab["blocks"]["token_to_id"].get(block_name, UNK_TOKEN_ID))
        data = self._load_version(version)
        entry = data["blocks_by_name"].get(block_name)
        if entry is None:
            return tok_id, np.zeros((BLOCK_SEMANTIC_DIM,), dtype=np.float32)
        return tok_id, extract_block_semantic_vector(entry)


def main() -> None:
    resolved = download_minecraft_data(ANCHOR_VERSIONS, force=False)
    print("Cached anchor versions:", resolved)
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    tables = build_semantic_tables(vocab, version="1.21.1")
    print(
        "Built semantic tables:",
        {k: tuple(v.shape) for k, v in tables.items()},
        "->",
        SEMANTIC_TABLES_PATH,
    )

    lookup = VersionRuleLookup(vocab)
    for ver in ANCHOR_VERSIONS:
        print(f"[Rules {ver}]", lookup.world_rules(ver))

    b_121 = set(lookup._load_version("1.21.1")["blocks_by_name"].keys())
    b_261 = set(lookup._load_version("26.1")["blocks_by_name"].keys())
    new_in_261 = sorted(b_261 - b_121)
    print(f"Blocks in 26.1 not in 1.21.1: {len(new_in_261)}, sample={new_in_261[:8]}")
    for sample_blk in new_in_261[:3]:
        tid, svec = lookup.describe_unknown_block("26.1", sample_blk)
        print(f"  26.1 unseen '{sample_blk}' -> token_id={tid} (UNK={UNK_TOKEN_ID}), semantic_sum={float(svec.sum()):.2f}")


if __name__ == "__main__":
    main()
