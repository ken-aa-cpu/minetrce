"""Outcome-Based RL Verifiers for Veteran Mechanics, Farms & Redstone Contraptions."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Iterable, Set, Tuple

import numpy as np

from mc_ai.spec.observation_action_spec import ActionPacket, ObservationPacket

OUTCOME_TRACKS: Dict[str, Tuple[str, ...]] = {
    "mechanics_farm": (
        "cobble_gen",
        "sugarcane_farm",
        "mob_farm_loot",
        "iron_golem_farm",
    ),
    "redstone": (
        "redstone_power_door",
        "hopper_sorter",
        "auto_smelter",
    ),
}

ALL_OUTCOME_TASKS: Tuple[str, ...] = tuple(
    task for track_tasks in OUTCOME_TRACKS.values() for task in track_tasks
)

_TASK_COMPONENTS: Dict[str, Tuple[str, ...]] = {
    "cobble_gen": ("water", "lava", "cobblestone"),
    "sugarcane_farm": ("water", "sugar_cane", "observer", "piston", "hopper", "chest"),
    "mob_farm_loot": ("water", "hopper", "chest"),
    "iron_golem_farm": ("water", "lava", "hopper", "chest"),
    "redstone_power_door": (
        "redstone_wire",
        "redstone_torch",
        "redstone_wall_torch",
        "lever",
        "repeater",
        "piston",
        "sticky_piston",
        "redstone_lamp",
    ),
    "hopper_sorter": (
        "comparator",
        "redstone_torch",
        "redstone_wall_torch",
        "hopper",
        "chest",
        "redstone_wire",
        "repeater",
    ),
    "auto_smelter": ("furnace", "blast_furnace", "hopper", "chest"),
}

_TASK_LOOT_ITEMS: Dict[str, Tuple[str, ...]] = {
    "cobble_gen": ("cobblestone",),
    "sugarcane_farm": ("sugar_cane",),
    "mob_farm_loot": ("rotten_flesh", "bone", "string", "gunpowder", "arrow"),
    "iron_golem_farm": ("iron_ingot", "poppy"),
}

_POWER_SOURCE_BLOCKS: Tuple[str, ...] = (
    "redstone_wire",
    "redstone_torch",
    "redstone_wall_torch",
    "lever",
    "repeater",
)


def _any_adjacent_6(voxels: np.ndarray, ids_a: Set[int], ids_b: Set[int]) -> bool:
    """Check if any block in ids_a is 6-neighbor adjacent to any block in ids_b in 3D voxels."""
    if not ids_a or not ids_b:
        return False
    mask_a = np.isin(voxels, list(ids_a))
    if not np.any(mask_a):
        return False
    mask_b = np.isin(voxels, list(ids_b))
    if not np.any(mask_b):
        return False

    if np.any(mask_a[:, :, :-1] & mask_b[:, :, 1:]) or np.any(mask_a[:, :, 1:] & mask_b[:, :, :-1]):
        return True
    if np.any(mask_a[:, :-1, :] & mask_b[:, 1:, :]) or np.any(mask_a[:, 1:, :] & mask_b[:, :-1, :]):
        return True
    if np.any(mask_a[:-1, :, :] & mask_b[1:, :, :]) or np.any(mask_a[1:, :, :] & mask_b[:-1, :, :]):
        return True
    return False


class OutcomeVerifier:
    """Coordinate-free physical outcome verifier for veteran mechanics and redstone tasks."""

    def __init__(self, vocab: Dict[str, Any], task_name: str) -> None:
        if task_name not in ALL_OUTCOME_TASKS:
            raise ValueError(f"Unknown outcome task '{task_name}'. Valid: {ALL_OUTCOME_TASKS}")
        self.task_name = task_name
        self.block_to_id: Dict[str, int] = vocab.get("blocks", {}).get("token_to_id", {})
        self.item_to_id: Dict[str, int] = vocab.get("items", {}).get("token_to_id", {})

        self.component_ids: Dict[str, int] = {
            name: int(self.block_to_id[name])
            for name in _TASK_COMPONENTS.get(task_name, ())
            if name in self.block_to_id
        }
        self.loot_item_ids: Dict[str, int] = {
            name: int(self.item_to_id[name])
            for name in _TASK_LOOT_ITEMS.get(task_name, ())
            if name in self.item_to_id
        }

        self.water_id = int(self.block_to_id.get("water", -1))
        self.lava_id = int(self.block_to_id.get("lava", -1))
        self.cobble_block_id = int(self.block_to_id.get("cobblestone", -1))
        self.cobble_item_id = int(self.item_to_id.get("cobblestone", -1))
        self.piston_head_id = int(self.block_to_id.get("piston_head", -1))
        self.lamp_id = int(self.block_to_id.get("redstone_lamp", -1))
        self.comparator_id = int(self.block_to_id.get("comparator", -1))
        self.hopper_id = int(self.block_to_id.get("hopper", -1))
        self.furnace_ids: Set[int] = {
            int(self.block_to_id[n])
            for n in ("furnace", "blast_furnace")
            if n in self.block_to_id
        }
        self.power_source_ids: Set[int] = {
            int(self.block_to_id[n])
            for n in _POWER_SOURCE_BLOCKS
            if n in self.block_to_id
        }

        self.pos_history: Deque[Tuple[float, float, float]] = deque(maxlen=10)
        self.prev_component_counts: Dict[str, int] = {}
        self.seen_components: Set[str] = set()
        self.prev_item_counts: Dict[str, int] = {}
        self.water_lava_awarded: bool = False
        self.contraption_awarded: bool = False
        self.outcome_hits: int = 0
        self.idle_ticks: int = 0
        self.total_ticks: int = 0

    def _count_block_id(self, voxels: np.ndarray, block_id: int) -> int:
        if block_id <= 0:
            return 0
        return int(np.sum(voxels == block_id))

    def _get_item_count(self, obs: ObservationPacket, item_id: int) -> int:
        if item_id <= 0:
            return 0
        total = 0
        for slot_id, norm_cnt in zip(obs.hotbar_items, obs.hotbar_counts):
            if int(slot_id) == item_id:
                total += max(1, int(round(float(norm_cnt) * 64.0)))
        for slot_id, norm_cnt in zip(obs.inv_summary_ids, obs.inv_summary_counts):
            if int(slot_id) == item_id:
                total += max(1, int(round(float(norm_cnt) * 64.0)))
        return total

    def _snapshot_components(self, voxels: np.ndarray) -> Dict[str, int]:
        return {name: self._count_block_id(voxels, bid) for name, bid in self.component_ids.items()}

    def _snapshot_items(self, obs: ObservationPacket) -> Dict[str, int]:
        return {name: self._get_item_count(obs, iid) for name, iid in self.loot_item_ids.items()}

    def reset(self, obs: ObservationPacket) -> None:
        self.pos_history.clear()
        self.prev_component_counts = self._snapshot_components(obs.voxels)
        self.seen_components = {name for name, cnt in self.prev_component_counts.items() if cnt > 0}
        self.prev_item_counts = self._snapshot_items(obs)
        self.water_lava_awarded = False
        self.contraption_awarded = False
        self.outcome_hits = 0
        self.idle_ticks = 0
        self.total_ticks = 0

    def step(
        self,
        obs: ObservationPacket,
        info: Dict[str, Any],
        action: ActionPacket,
    ) -> Tuple[float, Dict[str, float]]:
        self.total_ticks += 1
        alive = bool(info.get("alive", True))
        pos = tuple(float(v) for v in info.get("pos", (0.0, 0.0, 0.0)))
        self.pos_history.append((pos[0], pos[1], pos[2]))

        curr_comp = self._snapshot_components(obs.voxels)
        curr_items = self._snapshot_items(obs)

        r_components = 0.0
        r_outcome = 0.0
        r_safety = 0.0

        # Component placement shaping (newly placed functional blocks)
        for name, cnt in curr_comp.items():
            prev_cnt = self.prev_component_counts.get(name, 0)
            if cnt > 0 and name not in self.seen_components:
                self.seen_components.add(name)
                r_components += 0.5
            elif cnt > prev_cnt and action.use_place:
                r_components += min(0.6, 0.2 * (cnt - prev_cnt))

        if self.task_name == "cobble_gen":
            has_water = self._count_block_id(obs.voxels, self.water_id) > 0
            has_lava = self._count_block_id(obs.voxels, self.lava_id) > 0
            if has_water and has_lava and not self.water_lava_awarded:
                self.water_lava_awarded = True
                r_outcome += 2.0
                self.outcome_hits += 1

            prev_cob_blk = self.prev_component_counts.get("cobblestone", 0)
            curr_cob_blk = curr_comp.get("cobblestone", 0)
            prev_cob_inv = self.prev_item_counts.get("cobblestone", 0)
            curr_cob_inv = curr_items.get("cobblestone", 0)

            inv_spent = max(0, prev_cob_inv - curr_cob_inv)
            new_cob_voxels = max(0, (curr_cob_blk - prev_cob_blk) - inv_spent)
            mined_cob_inv = max(0, curr_cob_inv - prev_cob_inv)
            cob_events = new_cob_voxels + mined_cob_inv
            if cob_events > 0:
                r_outcome += 5.0 * min(cob_events, 4)
                self.outcome_hits += min(cob_events, 4)

            if float(obs.self_state[6]) > 0.5:
                r_safety -= 0.3

        elif self.task_name == "sugarcane_farm":
            delta_cane = max(0, curr_items.get("sugar_cane", 0) - self.prev_item_counts.get("sugar_cane", 0))
            if delta_cane > 0:
                r_outcome += 4.0 * min(delta_cane, 4)
                self.outcome_hits += min(delta_cane, 4)

        elif self.task_name == "mob_farm_loot":
            loot_gain = 0
            for name in _TASK_LOOT_ITEMS["mob_farm_loot"]:
                loot_gain += max(0, curr_items.get(name, 0) - self.prev_item_counts.get(name, 0))
            if loot_gain > 0:
                r_outcome += 5.0 * min(loot_gain, 4)
                self.outcome_hits += min(loot_gain, 4)

        elif self.task_name == "iron_golem_farm":
            loot_gain = 0
            for name in _TASK_LOOT_ITEMS["iron_golem_farm"]:
                loot_gain += max(0, curr_items.get(name, 0) - self.prev_item_counts.get(name, 0))
            if loot_gain > 0:
                r_outcome += 6.0 * min(loot_gain, 4)
                self.outcome_hits += min(loot_gain, 4)

        elif self.task_name == "redstone_power_door":
            if not self.contraption_awarded:
                extended = self._count_block_id(obs.voxels, self.piston_head_id) > 0
                lamp_powered = (
                    self.lamp_id > 0
                    and _any_adjacent_6(obs.voxels, {self.lamp_id}, self.power_source_ids)
                )
                if extended or lamp_powered:
                    self.contraption_awarded = True
                    r_outcome += 6.0
                    self.outcome_hits += 1

        elif self.task_name == "hopper_sorter":
            if not self.contraption_awarded:
                if (
                    self.comparator_id > 0
                    and self.hopper_id > 0
                    and _any_adjacent_6(obs.voxels, {self.comparator_id}, {self.hopper_id})
                ):
                    self.contraption_awarded = True
                    r_outcome += 5.0
                    self.outcome_hits += 1

        elif self.task_name == "auto_smelter":
            if not self.contraption_awarded:
                if (
                    self.hopper_id > 0
                    and self.furnace_ids
                    and _any_adjacent_6(obs.voxels, {self.hopper_id}, self.furnace_ids)
                ):
                    self.contraption_awarded = True
                    r_outcome += 5.0
                    self.outcome_hits += 1

        r_vital = -3.0 if not alive else 0.0

        r_idle = 0.0
        if len(self.pos_history) >= 10:
            p0 = self.pos_history[0]
            disp = math.sqrt((pos[0] - p0[0]) ** 2 + (pos[2] - p0[2]) ** 2)
            if disp < 0.15 and not action.attack_mine and not action.use_place:
                r_idle = -0.03
                self.idle_ticks += 1

        self.prev_component_counts = curr_comp
        self.prev_item_counts = curr_items

        total = r_outcome + r_components + r_safety + r_idle + r_vital
        return float(total), {
            "r_outcome": float(r_outcome),
            "r_components": float(r_components),
            "r_safety": float(r_safety),
            "r_idle": float(r_idle),
            "r_vital": float(r_vital),
        }
