"""Player-Journey Knowledge Curriculum (5 Progressive Eras) & Intrinsic Curiosity Rewarder for Emergence."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Set, Tuple

from mc_ai.spec.observation_action_spec import ActionPacket, GoalType, ObservationPacket


@dataclass(frozen=True)
class KnowledgeEra:
    era_id: int
    name: str
    diary_theme: str
    unlocked_concepts: Tuple[str, ...]
    target_discovery_items: Tuple[str, ...]
    allowed_goal_types: Tuple[int, ...]


KNOWLEDGE_ERAS: Dict[int, KnowledgeEra] = {
    1: KnowledgeEra(
        era_id=1,
        name="first_day_survival",
        diary_theme="Punch first tree, craft planks & crafting table, wooden/stone pickaxe, survive sunset.",
        unlocked_concepts=("wood", "planks", "sticks", "crafting_table", "wooden_pickaxe", "stone_pickaxe", "dirt_shelter", "food"),
        target_discovery_items=(
            "oak_log", "birch_log", "spruce_log", "oak_planks", "spruce_planks",
            "stick", "crafting_table", "cobblestone", "wooden_pickaxe", "stone_pickaxe", "dirt", "apple",
        ),
        allowed_goal_types=(int(GoalType.EXPLORE), int(GoalType.CHOP_TREE), int(GoalType.SURVIVE), int(GoalType.EAT)),
    ),
    2: KnowledgeEra(
        era_id=2,
        name="caves_and_iron",
        diary_theme="Brave caves, mine coal & iron, smelt in furnace, avoid digging straight into lava, reach diamond Y=-58.",
        unlocked_concepts=("coal", "raw_iron", "iron_ingot", "furnace", "torch", "iron_pickaxe", "diamond", "lava_avoidance"),
        target_discovery_items=(
            "coal", "raw_iron", "iron_ingot", "furnace", "torch", "iron_pickaxe",
            "raw_gold", "redstone", "diamond", "shield",
        ),
        allowed_goal_types=(int(GoalType.EXPLORE), int(GoalType.MINE_ORE), int(GoalType.CRAFT), int(GoalType.COMBAT), int(GoalType.SURVIVE)),
    ),
    3: KnowledgeEra(
        era_id=3,
        name="nether_and_end",
        diary_theme="Build obsidian portal, hunt blazes & endermen, craft eyes of ender, destroy end crystals & defeat dragon.",
        unlocked_concepts=("obsidian", "flint_and_steel", "blaze_rod", "ender_pearl", "ender_eye", "end_crystal", "ender_dragon"),
        target_discovery_items=("obsidian", "blaze_rod", "blaze_powder", "ender_pearl", "ender_eye", "bow", "arrow"),
        allowed_goal_types=(int(GoalType.EXPLORE), int(GoalType.COMBAT), int(GoalType.GO_TO), int(GoalType.SURVIVE)),
    ),
    4: KnowledgeEra(
        era_id=4,
        name="redstone_discovery",
        diary_theme="Experiment with redstone dust, torches, repeaters, pistons, levers, and automated doors/lamps.",
        unlocked_concepts=("redstone", "redstone_torch", "repeater", "piston", "lever", "redstone_lamp"),
        target_discovery_items=("redstone", "redstone_torch", "repeater", "comparator", "piston", "lever", "redstone_lamp"),
        allowed_goal_types=(int(GoalType.EXPLORE), int(GoalType.BUILD_BLUEPRINT), int(GoalType.CRAFT)),
    ),
    5: KnowledgeEra(
        era_id=5,
        name="technical_mechanics",
        diary_theme="Master water streams, hoppers, chests, light-level=0 spawning, and automated resource farms.",
        unlocked_concepts=("hopper", "chest", "water_bucket", "mob_spawning_light_0", "automated_farms"),
        target_discovery_items=("hopper", "chest", "water_bucket", "lava_bucket", "dispenser", "observer"),
        allowed_goal_types=(int(GoalType.EXPLORE), int(GoalType.BUILD_BLUEPRINT), int(GoalType.SURVIVE)),
    ),
}


def get_knowledge_era(era_id: int) -> KnowledgeEra:
    return KNOWLEDGE_ERAS.get(int(era_id), KNOWLEDGE_ERAS[1])


class IntrinsicCuriosityRewarder:
    """Open-ended intrinsic motivation rewarder (novel 3D exploration + item discovery + vitality - idle)."""

    def __init__(self, vocab: Dict[str, Any], era_id: int = 1) -> None:
        self.era = get_knowledge_era(era_id)
        item_to_id = vocab["items"]["token_to_id"]
        self.target_item_ids: Set[int] = {
            int(item_to_id[name]) for name in self.era.target_discovery_items if name in item_to_id
        }
        self.visited_cells: Set[Tuple[int, int, int]] = set()
        self.discovered_items: Set[int] = set()
        self.pos_history: Deque[Tuple[float, float, float]] = deque(maxlen=10)
        self.prev_health: float | None = None
        self.total_distance: float = 0.0
        self.idle_ticks: int = 0
        self.total_ticks: int = 0

    def reset_episode(self, pos: Tuple[float, float, float], obs: ObservationPacket) -> None:
        self.visited_cells.clear()
        self.discovered_items.clear()
        self.pos_history.clear()
        self.pos_history.append(pos)
        self.prev_health = float(obs.self_state[0])
        self.total_distance = 0.0
        self.idle_ticks = 0
        self.total_ticks = 0
        cell = (math.floor(pos[0] / 4.0), math.floor(pos[1] / 4.0), math.floor(pos[2] / 4.0))
        self.visited_cells.add(cell)
        for iid in list(obs.hotbar_items) + list(obs.inv_summary_ids):
            if int(iid) > 1:
                self.discovered_items.add(int(iid))

    def step(
        self,
        obs: ObservationPacket,
        info: Dict[str, Any],
        action: ActionPacket,
    ) -> Tuple[float, Dict[str, float]]:
        self.total_ticks += 1
        pos = info["pos"]
        alive = bool(info.get("alive", True))

        if self.pos_history:
            prev = self.pos_history[-1]
            step_dist = math.sqrt((pos[0] - prev[0]) ** 2 + (pos[2] - prev[2]) ** 2)
            if step_dist < 10.0:
                self.total_distance += step_dist
        self.pos_history.append(pos)

        # 1. Spatial novelty (4x4x4m 3D grid cells)
        r_explore = 0.0
        cell = (math.floor(pos[0] / 4.0), math.floor(pos[1] / 4.0), math.floor(pos[2] / 4.0))
        if cell not in self.visited_cells:
            self.visited_cells.add(cell)
            r_explore = 0.18

        # 2. Item discovery (curriculum-gated bonus for Era targets)
        r_discovery = 0.0
        for iid in list(obs.hotbar_items) + list(obs.inv_summary_ids):
            val = int(iid)
            if val > 1 and val not in self.discovered_items:
                self.discovered_items.add(val)
                r_discovery += 3.0 if val in self.target_item_ids else 1.5

        # 3. Interaction shaping (encourage active mining/breaking rather than passive staring)
        r_interact = 0.03 if (action.attack_mine and action.forward) else (0.015 if action.attack_mine else 0.0)

        # 4. Vitality & hazard avoidance
        r_vital = 0.0
        hp = float(obs.self_state[0])
        if not alive:
            r_vital -= 3.0
        else:
            if self.prev_health is not None:
                delta_hp = hp - self.prev_health
                if delta_hp < -0.02:
                    r_vital += 1.5 * delta_hp
                elif delta_hp > 0.05:
                    r_vital += 0.5
            if float(obs.self_state[6]) > 0.5:  # in_lava
                r_vital -= 0.2
        self.prev_health = hp

        # 5. Anti-freeze / idle penalty
        r_idle = 0.0
        if len(self.pos_history) >= 10:
            p0 = self.pos_history[0]
            disp = math.sqrt((pos[0] - p0[0]) ** 2 + (pos[2] - p0[2]) ** 2)
            if disp < 0.15 and not action.attack_mine and not action.use_place:
                r_idle = -0.04
                self.idle_ticks += 1

        total = r_explore + r_discovery + r_interact + r_vital + r_idle
        return total, {
            "r_explore": r_explore,
            "r_discovery": r_discovery,
            "r_interact": r_interact,
            "r_vital": r_vital,
            "r_idle": r_idle,
        }
