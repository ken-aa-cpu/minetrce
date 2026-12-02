"""Open-World diverse multi-task trajectory collector in Headless Fabric 1.21.1.

Collects trajectories on natural procedural terrain (hills, forests, water, night)
across all 4 Skill-MoE experts with randomized hotbar slots, rotated blueprints,
diverse block/ore/entity targets, terrain traversal, and combat+eating recovery.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from mc_ai.env.collect_novice_data import (
    aim_delta,
    find_nearest_voxel,
    randomize_initial_heading,
)
from mc_ai.env.mc_env import HeadlessMCEnv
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

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"
OUT_DATASET_PATH = MC_AI_ROOT / "data" / "trajectories" / "open_world_v1_dataset.npz"
OUT_SUMMARY_PATH = MC_AI_ROOT / "data" / "trajectories" / "open_world_v1_summary.json"

TASK_NAMES: Tuple[str, ...] = (
    "open_terrain_traverse",
    "open_gather_diverse",
    "open_random_blueprint",
    "open_combat_eat",
    "open_mechanics_redstone",
)


def rotate_offset(dx: int, dy: int, dz: int, rot: int) -> Tuple[int, int, int]:
    """Rotate local (dx, dy, dz) around Y by rot * 90 degrees."""
    r = rot % 4
    if r == 0:
        return dx, dy, dz
    if r == 1:
        return -dz, dy, dx
    if r == 2:
        return -dx, dy, -dz
    return dz, dy, -dx


def _solid_ahead(obs: ObservationPacket, yaw_deg: float, air_id: int, non_solid_ids: set[int]) -> bool:
    """Check 1-2 blocks ahead at feet level in the egocentric 15x15x15 voxel grid."""
    rad = math.radians(yaw_deg)
    fx = -math.sin(rad)
    fz = math.cos(rad)
    for dist in (1.0, 1.8):
        rx = VOXEL_RADIUS + int(round(fx * dist))
        rz = VOXEL_RADIUS + int(round(fz * dist))
        if 0 <= rx < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
            feet_blk = int(obs.voxels[VOXEL_RADIUS, rz, rx])
            if feet_blk != air_id and feet_blk not in non_solid_ids:
                return True
    return False


class OpenWorldCollector:
    def __init__(self, env: HeadlessMCEnv, vocab: Dict[str, Any], seed: int = 2026) -> None:
        self.env = env
        self.rng = random.Random(seed)
        self.blocks = vocab["blocks"]["token_to_id"]
        self.items = vocab["items"]["token_to_id"]
        self.entities = vocab["entities"]["token_to_id"]

        self.air_id = self.blocks["air"]
        self.non_solid_ids: set[int] = {
            self.blocks[k]
            for k in (
                "air",
                "cave_air",
                "void_air",
                "water",
                "short_grass",
                "tall_grass",
                "fern",
                "dandelion",
                "poppy",
                "snow",
                "vine",
            )
            if k in self.blocks
        }

        self.anchor_pool: List[Tuple[int, int]] = []
        for idx in range(24):
            ang = (2.0 * math.pi * idx) / 24.0 + self.rng.uniform(-0.1, 0.1)
            rad = self.rng.uniform(85.0, 260.0)
            self.anchor_pool.append((int(round(math.cos(ang) * rad)), int(round(math.sin(ang) * rad))))

        self.buffers: Dict[str, List[np.ndarray]] = {
            "episode_id": [],
            "task_id": [],
            "voxels": [],
            "radar_height": [],
            "radar_blocks": [],
            "radar_biomes": [],
            "entity_types": [],
            "entity_feats": [],
            "entity_mask": [],
            "self_state": [],
            "hotbar_items": [],
            "hotbar_counts": [],
            "inv_summary_ids": [],
            "inv_summary_counts": [],
            "goal_type": [],
            "goal_target_item": [],
            "goal_target_block": [],
            "goal_target_entity": [],
            "goal_rel_xyz": [],
            "mc_version_id": [],
            "preferred_expert": [],
            "act_movement": [],
            "act_dyaw": [],
            "act_dpitch": [],
            "act_attack": [],
            "act_use": [],
            "act_hotbar": [],
        }

    def _record_step(
        self,
        ep_id: int,
        task_id: int,
        obs: ObservationPacket,
        goal: GoalPacket,
        action: ActionPacket,
    ) -> None:
        t = observation_to_tensors(obs, goal)
        enc = encode_action(action)
        self.buffers["episode_id"].append(np.int64(ep_id))
        self.buffers["task_id"].append(np.int64(task_id))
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
            self.buffers[k].append(t[k])
        self.buffers["act_movement"].append(enc["movement"])
        self.buffers["act_dyaw"].append(np.int64(enc["dyaw_idx"]))
        self.buffers["act_dpitch"].append(np.int64(enc["dpitch_idx"]))
        self.buffers["act_attack"].append(np.int64(enc["attack_mine"]))
        self.buffers["act_use"].append(np.int64(enc["use_place"]))
        self.buffers["act_hotbar"].append(np.int64(enc["hotbar_slot_idx"]))

    def sample_open_world_spot(
        self,
        night: bool = False,
    ) -> Tuple[ObservationPacket, Dict[str, Any]]:
        """Teleport the bot to a random natural surface location away from (0,0) arenas."""
        self.env.send_command("kill @e[type=!player,distance=..48]")
        time_val = 18000 if night else self.rng.choice([1000, 6000, 12500])
        self.env.send_command(f"time set {time_val}")

        obs: ObservationPacket | None = None
        info: Dict[str, Any] = {}
        for _ in range(6):
            ax, az = self.rng.choice(self.anchor_pool)
            rx = ax + self.rng.randint(-8, 8)
            rz = az + self.rng.randint(-8, 8)
            self.env.reset(x=float(rx), y=120.0, z=float(rz), clear_inventory=True)
            self.env.send_command(f"spreadplayers {rx} {rz} 2 16 false {self.env.bot_name}")
            obs, info = self.env.step(ActionPacket())
            obs, info = self.env.step(ActionPacket())
            in_lava = float(obs.self_state[6]) > 0.5
            if info["alive"] and not in_lava:
                break

        obs, info = randomize_initial_heading(self.env, self.rng)
        return obs, info

    def _place_sequence(
        self,
        ep_id: int,
        task_id: int,
        obs: ObservationPacket,
        info: Dict[str, Any],
        plan: List[Tuple[int, int, int, int, int, int]],
        expert: SkillExpert,
        max_ticks: int = 100,
    ) -> Tuple[int, ObservationPacket, Dict[str, Any]]:
        steps = 0
        target_idx = 0
        for tick_idx in range(max_ticks):
            if not info["alive"] or target_idx >= len(plan):
                break
            pos = info["pos"]
            bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])

            while target_idx < len(plan):
                tx, ty, tz, _, _, _ = plan[target_idx]
                rx, ry, rz = tx - bx + VOXEL_RADIUS, ty - by + VOXEL_RADIUS, tz - bz + VOXEL_RADIUS
                if 0 <= rx < VOXEL_SIZE and 0 <= ry < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                    if int(obs.voxels[ry, rz, rx]) not in self.non_solid_ids:
                        target_idx += 1
                        continue
                break

            if target_idx >= len(plan):
                break

            tx, ty, tz, blk_id, itm_id, slot_idx = plan[target_idx]
            aim_xyz = (tx + 0.5, ty + 0.15, tz + 0.5)
            dx, dy, dz = tx + 0.5 - pos[0], ty - pos[1], tz + 0.5 - pos[2]
            dist = math.sqrt(dx * dx + dz * dz)
            goal = GoalPacket(
                goal_type=int(GoalType.BUILD_BLUEPRINT),
                target_block_id=blk_id,
                target_item_id=itm_id,
                target_rel_xyz=(dx, dy, dz),
                preferred_expert=int(expert),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], aim_xyz)
            aligned = abs(dyaw) <= 12.0 and abs(dpitch) <= 12.0
            cur_slot = int(obs.self_state[11] * 8 + 0.5)
            blocked = _solid_ahead(obs, info["yaw"], self.air_id, self.non_solid_ids)
            act = ActionPacket(
                forward=dist > 2.7,
                back=dist < 1.25,
                jump=blocked or float(obs.self_state[5]) > 0.5,
                dyaw=dyaw,
                dpitch=dpitch,
                use_place=(1.2 <= dist <= 3.8 and aligned and tick_idx % 2 == 0),
                hotbar_slot=slot_idx if cur_slot != slot_idx else -1,
            )
            self._record_step(ep_id, task_id, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        return steps, obs, info

    def run_terrain_traverse(self, ep_id: int) -> Tuple[int, str]:
        """Task 0: Navigate across natural hills, trees, and water toward surface waypoints."""
        obs, info = self.sample_open_world_spot(night=False)
        steps = 0
        reached = 0
        for wp_idx in range(2):
            pos = info["pos"]
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            dist_wp = self.rng.uniform(18.0, 28.0)
            tx = pos[0] + math.cos(ang) * dist_wp
            tz = pos[2] + math.sin(ang) * dist_wp
            ty = pos[1]
            for tick_idx in range(45):
                if not info["alive"]:
                    break
                pos = info["pos"]
                dx, dy, dz = tx - pos[0], ty - pos[1], tz - pos[2]
                dist = math.sqrt(dx * dx + dz * dz)
                if dist < 2.0:
                    reached += 1
                    break
                goal = GoalPacket(
                    goal_type=int(GoalType.GO_TO),
                    target_rel_xyz=(dx, dy, dz),
                    preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                )
                dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], (tx, pos[1] + 1.4, tz))
                blocked = _solid_ahead(obs, info["yaw"], self.air_id, self.non_solid_ids)
                in_water = float(obs.self_state[5]) > 0.5
                act = ActionPacket(
                    forward=True,
                    jump=blocked or in_water or (tick_idx % 18 == 0 and dist > 6.0),
                    sprint=(abs(dyaw) <= 20.0 and not in_water and not blocked),
                    dyaw=dyaw,
                    dpitch=dpitch,
                )
                self._record_step(ep_id, 0, obs, goal, act)
                obs, info = self.env.step(act)
                steps += 1
        return steps, f"waypoints_reached={reached}"

    def run_gather_diverse(self, ep_id: int) -> Tuple[int, str]:
        """Task 1: Chop diverse logs or mine diverse ores/blocks on natural terrain with random hotbar slots."""
        obs, info = self.sample_open_world_spot(night=False)
        pos = info["pos"]
        bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])
        mode = self.rng.choice(["chop", "mine"])
        slot_idx = self.rng.randint(0, 8)

        if mode == "chop":
            log_choices = [k for k in ("oak_log", "birch_log", "spruce_log", "dark_oak_log") if k in self.blocks]
            blk_name = self.rng.choice(log_choices)
            tool_name = "iron_axe"
            goal_type = GoalType.CHOP_TREE
            self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{slot_idx} with minecraft:{tool_name} 1")
            # Try natural log first; if none nearby, place a 4-block natural-style trunk ahead
            blk_id = self.blocks[blk_name]
            if find_nearest_voxel(obs.voxels, blk_id, pos) is None:
                ang = math.radians(info["yaw"])
                tx = bx + int(round(-math.sin(ang) * 4.0))
                tz = bz + int(round(math.cos(ang) * 4.0))
                self.env.send_command(f"fill {tx} {by} {tz} {tx} {by + 3} {tz} minecraft:{blk_name}")
        else:
            ore_pool = [
                ("coal_ore", "iron_pickaxe"),
                ("iron_ore", "iron_pickaxe"),
                ("copper_ore", "iron_pickaxe"),
                ("gold_ore", "iron_pickaxe"),
                ("diamond_ore", "iron_pickaxe"),
                ("deepslate_diamond_ore", "diamond_pickaxe"),
                ("stone", "iron_pickaxe"),
                ("sand", "iron_shovel"),
                ("gravel", "iron_shovel"),
            ]
            ore_pool = [(b, t) for b, t in ore_pool if b in self.blocks and t in self.items]
            blk_name, tool_name = self.rng.choice(ore_pool)
            goal_type = GoalType.MINE_ORE
            self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{slot_idx} with minecraft:{tool_name} 1")
            blk_id = self.blocks[blk_name]
            ang = math.radians(info["yaw"])
            tx = bx + int(round(-math.sin(ang) * 4.0))
            tz = bz + int(round(math.cos(ang) * 4.0))
            self.env.send_command(f"fill {tx} {by} {tz} {tx + 1} {by + 1} {tz + 1} minecraft:{blk_name}")

        obs, info = self.env.step(ActionPacket())
        itm_id = self.items.get(blk_name, self.items[tool_name])
        steps = 0
        mined_hits = 0
        for tick_idx in range(75):
            if not info["alive"]:
                break
            pos = info["pos"]
            target_xyz = find_nearest_voxel(obs.voxels, blk_id, pos)
            if target_xyz is None:
                # Re-center or explore briefly if cleared
                break
            dx, dy, dz = target_xyz[0] - pos[0], target_xyz[1] - pos[1], target_xyz[2] - pos[2]
            dist = math.sqrt(dx * dx + dz * dz)
            goal = GoalPacket(
                goal_type=int(goal_type),
                target_block_id=blk_id,
                target_item_id=itm_id,
                target_rel_xyz=(dx, dy, dz),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], target_xyz)
            aligned = abs(dyaw) <= 12.0 and abs(dpitch) <= 12.0
            cur_slot = int(obs.self_state[11] * 8 + 0.5)
            blocked = _solid_ahead(obs, info["yaw"], self.air_id, self.non_solid_ids)
            attack = dist <= 3.8 and aligned
            if attack:
                mined_hits += 1
            act = ActionPacket(
                forward=dist > 2.3,
                jump=blocked or float(obs.self_state[5]) > 0.5,
                dyaw=dyaw,
                dpitch=dpitch,
                attack_mine=attack,
                hotbar_slot=slot_idx if cur_slot != slot_idx else -1,
            )
            self._record_step(ep_id, 1, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        return steps, f"mode={mode},blk={blk_name},hits={mined_hits}"

    def run_random_blueprint(self, ep_id: int) -> Tuple[int, str]:
        """Task 2: Build randomized 3D shapes with random rotation, material, and hotbar slot."""
        obs, info = self.sample_open_world_spot(night=False)
        pos = info["pos"]
        bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])
        # Clear only above-ground foliage/air obstruction near placement zone
        self.env.send_command(f"fill {bx - 4} {by} {bz - 4} {bx + 4} {by + 4} {bz + 4} minecraft:air")
        self.env.send_command(f"fill {bx - 4} {by - 1} {bz - 4} {bx + 4} {by - 1} {bz + 4} minecraft:stone")
        obs, info = self.env.step(ActionPacket())

        mat_choices = [
            m for m in ("cobblestone", "oak_planks", "stone_bricks", "spruce_planks", "deepslate_bricks")
            if m in self.blocks and m in self.items
        ]
        mat = self.rng.choice(mat_choices)
        blk_id = self.blocks[mat]
        itm_id = self.items[mat]
        slot_idx = self.rng.randint(0, 8)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{slot_idx} with minecraft:{mat} 64")
        obs, info = self.env.step(ActionPacket())

        shape = self.rng.choice(["L_wall", "pillar_tower", "bridge_span", "mini_shelter", "staircase"])
        rot = self.rng.randint(0, 3)
        if shape == "L_wall":
            rel_coords = [(x, 0, 2) for x in range(-1, 3)] + [(2, 0, z) for z in range(1, -2, -1)] + [(x, 1, 2) for x in range(0, 3)]
        elif shape == "pillar_tower":
            rel_coords = [(0, y, 2) for y in range(4)] + [(1, y, 2) for y in range(3)]
        elif shape == "bridge_span":
            rel_coords = [(0, 0, z) for z in range(2, 6)] + [(1, 0, z) for z in range(2, 6)]
        elif shape == "mini_shelter":
            rel_coords = [(-1, 0, 2), (0, 0, 2), (1, 0, 2), (-1, 1, 2), (1, 1, 2), (-1, 2, 2), (0, 2, 2), (1, 2, 2)]
        else:  # staircase
            rel_coords = [(0, 0, 2), (0, 0, 3), (0, 1, 3), (0, 0, 4), (0, 1, 4), (0, 2, 4)]

        plan: List[Tuple[int, int, int, int, int, int]] = []
        for dx, dy, dz in rel_coords:
            rx, ry, rz = rotate_offset(dx, dy, dz, rot)
            plan.append((bx + rx, by + ry, bz + rz, blk_id, itm_id, slot_idx))

        steps, obs, info = self._place_sequence(ep_id, 2, obs, info, plan, SkillExpert.BUILDING, max_ticks=95)
        return steps, f"shape={shape},mat={mat},rot={rot * 90}"

    def run_combat_eat(self, ep_id: int) -> Tuple[int, str]:
        """Task 3: Night combat against hostile mobs on natural terrain with health-triggered eating."""
        obs, info = self.sample_open_world_spot(night=True)
        slots = self.rng.sample(range(9), 2)
        sword_slot, food_slot = slots[0], slots[1]
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{sword_slot} with minecraft:iron_sword 1")
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{food_slot} with minecraft:cooked_beef 16")
        if self.rng.random() < 0.65:
            self.env.send_command(f"effect give {self.env.bot_name} hunger 3 40")
            self.env.send_command(f"damage {self.env.bot_name} 11")
            for _ in range(3):
                self.env.step(ActionPacket())

        mob_choices = [m for m in ("zombie", "skeleton", "spider") if m in self.entities]
        mob_name = self.rng.choice(mob_choices)
        mob_id = self.entities[mob_name]
        sword_id = self.items["iron_sword"]
        food_id = self.items["cooked_beef"]

        pos = info["pos"]
        n_mobs = self.rng.choice([1, 2])
        for i in range(n_mobs):
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            dist_m = self.rng.uniform(5.0, 8.5)
            mx = pos[0] + math.cos(ang) * dist_m
            mz = pos[2] + math.sin(ang) * dist_m
            self.env.send_command(f"summon minecraft:{mob_name} {mx:.1f} {pos[1] + 0.5:.1f} {mz:.1f}")
        obs, info = self.env.step(ActionPacket())

        steps = 0
        ate_ticks = 0
        for tick_idx in range(85):
            if not info["alive"]:
                break
            pos = info["pos"]
            health = float(obs.self_state[0])
            food_level = float(obs.self_state[1])
            hostiles = [
                obs.entities[i]
                for i in range(MAX_ENTITIES)
                if obs.entity_mask[i] and float(obs.entities[i, 10]) > 0.5
            ]
            cur_slot = int(obs.self_state[11] * 8 + 0.5)

            if (health < 0.65 or food_level < 0.75) and float(obs.hotbar_counts[food_slot]) > 0.0:
                ate_ticks += 1
                goal = GoalPacket(
                    goal_type=int(GoalType.EAT),
                    target_item_id=food_id,
                    preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                )
                act = ActionPacket(
                    back=bool(hostiles),
                    jump=float(obs.self_state[5]) > 0.5,
                    use_place=True,
                    hotbar_slot=food_slot if cur_slot != food_slot else -1,
                )
            elif hostiles:
                hostiles.sort(key=lambda e: float(e[11]))
                tgt = hostiles[0]
                edx, edy, edz = float(tgt[1]), float(tgt[2]), float(tgt[3])
                dist = math.sqrt(edx * edx + edz * edz)
                aim_xyz = (pos[0] + edx, pos[1] + edy + 0.9, pos[2] + edz)
                dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], aim_xyz)
                aligned = abs(dyaw) <= 15.0
                goal = GoalPacket(
                    goal_type=int(GoalType.COMBAT),
                    target_entity_id=int(tgt[0]),
                    target_item_id=sword_id,
                    target_rel_xyz=(edx, edy, edz),
                    preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                )
                blocked = _solid_ahead(obs, info["yaw"], self.air_id, self.non_solid_ids)
                act = ActionPacket(
                    forward=dist > 2.2,
                    sprint=dist > 3.8,
                    jump=blocked or (dist < 3.2 and tick_idx % 8 == 0),
                    dyaw=dyaw,
                    dpitch=dpitch,
                    attack_mine=(dist <= 3.6 and aligned and tick_idx % 2 == 0),
                    hotbar_slot=sword_slot if cur_slot != sword_slot else -1,
                )
            else:
                goal = GoalPacket(
                    goal_type=int(GoalType.COMBAT),
                    target_entity_id=mob_id,
                    preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                )
                act = ActionPacket(dyaw=30.0, hotbar_slot=sword_slot if cur_slot != sword_slot else -1)

            self._record_step(ep_id, 3, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        return steps, f"mob={mob_name},ate_ticks={ate_ticks},alive={info['alive']}"

    def run_mechanics_redstone(self, ep_id: int) -> Tuple[int, str]:
        """Task 4: Rotated mechanics/farm or redstone placement with randomized hotbar slots."""
        obs, info = self.sample_open_world_spot(night=False)
        pos = info["pos"]
        bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])
        self.env.send_command(f"fill {bx - 4} {by} {bz - 4} {bx + 4} {by + 3} {bz + 4} minecraft:air")
        self.env.send_command(f"fill {bx - 4} {by - 1} {bz - 4} {bx + 4} {by - 1} {bz + 4} minecraft:stone")
        obs, info = self.env.step(ActionPacket())

        rot = self.rng.randint(0, 3)
        submode = self.rng.choice(["mechanics", "redstone"])
        slots = self.rng.sample(range(9), 3)

        if submode == "mechanics":
            expert = SkillExpert.MECHANICS_FARM
            cobble_b, cobble_i = self.blocks["cobblestone"], self.items["cobblestone"]
            chest_b, chest_i = self.blocks["chest"], self.items["chest"]
            hopper_b, hopper_i = self.blocks["hopper"], self.items["hopper"]
            self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{slots[0]} with minecraft:cobblestone 64")
            self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{slots[1]} with minecraft:chest 8")
            self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{slots[2]} with minecraft:hopper 8")
            raw_plan = [
                (0, 0, 3, chest_b, chest_i, slots[1]),
                (0, 0, 2, hopper_b, hopper_i, slots[2]),
                (-1, 0, 2, cobble_b, cobble_i, slots[0]),
                (1, 0, 2, cobble_b, cobble_i, slots[0]),
                (-1, 1, 2, cobble_b, cobble_i, slots[0]),
                (1, 1, 2, cobble_b, cobble_i, slots[0]),
            ]
        else:
            expert = SkillExpert.REDSTONE
            wire_b, wire_i = self.blocks["redstone_wire"], self.items["redstone"]
            torch_b, torch_i = self.blocks["redstone_torch"], self.items["redstone_torch"]
            lamp_b, lamp_i = self.blocks["redstone_lamp"], self.items["redstone_lamp"]
            self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{slots[0]} with minecraft:redstone 64")
            self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{slots[1]} with minecraft:redstone_torch 16")
            self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.{slots[2]} with minecraft:redstone_lamp 8")
            raw_plan = [
                (0, 0, 4, lamp_b, lamp_i, slots[2]),
                (0, 0, 3, wire_b, wire_i, slots[0]),
                (0, 0, 2, wire_b, wire_i, slots[0]),
                (1, 0, 2, wire_b, wire_i, slots[0]),
                (1, 0, 1, torch_b, torch_i, slots[1]),
            ]

        obs, info = self.env.step(ActionPacket())
        plan: List[Tuple[int, int, int, int, int, int]] = []
        for dx, dy, dz, b_id, i_id, s_idx in raw_plan:
            rx, ry, rz = rotate_offset(dx, dy, dz, rot)
            plan.append((bx + rx, by + ry, bz + rz, b_id, i_id, s_idx))

        steps, obs, info = self._place_sequence(ep_id, 4, obs, info, plan, expert, max_ticks=90)
        return steps, f"submode={submode},rot={rot * 90}"

    def save(self, out_path: Path, summary_path: Path) -> Dict[str, Any]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stacked = {k: np.stack(v, axis=0) for k, v in self.buffers.items()}
        np.savez_compressed(out_path, **stacked)

        task_counts = {
            name: int((stacked["task_id"] == idx).sum())
            for idx, name in enumerate(TASK_NAMES)
        }
        expert_counts = {
            str(int(e)): int((stacked["preferred_expert"] == int(e)).sum())
            for e in SkillExpert
        }
        summary = {
            "total_steps": int(len(stacked["episode_id"])),
            "total_episodes": int(len(np.unique(stacked["episode_id"]))),
            "task_counts": task_counts,
            "expert_counts": expert_counts,
            "attack_rate": round(float((stacked["act_attack"] == 1).mean()), 4),
            "use_rate": round(float((stacked["act_use"] == 1).mean()), 4),
            "hotbar_switch_rate": round(float((stacked["act_hotbar"] > 0).mean()), 4),
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Open-World diverse trajectories in Fabric 1.21.1.")
    parser.add_argument("--episodes-per-task", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tick-rate", type=int, default=400)
    parser.add_argument("--out", type=Path, default=OUT_DATASET_PATH)
    parser.add_argument("--summary-out", type=Path, default=OUT_SUMMARY_PATH)
    args = parser.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
        env.spawn()
        env.set_tick_rate(args.tick_rate)
        env.send_command("gamerule doDaylightCycle false")
        env.send_command("gamerule doWeatherCycle false")
        env.send_command("weather clear")

        collector = OpenWorldCollector(env, vocab, seed=args.seed)
        tasks = [
            ("open_terrain_traverse", collector.run_terrain_traverse),
            ("open_gather_diverse", collector.run_gather_diverse),
            ("open_random_blueprint", collector.run_random_blueprint),
            ("open_combat_eat", collector.run_combat_eat),
            ("open_mechanics_redstone", collector.run_mechanics_redstone),
        ]

        ep_id = 0
        for rep in range(args.episodes_per_task):
            for name, fn in tasks:
                n_steps, note = fn(ep_id)
                if rep < 2 or (rep + 1) % 10 == 0 or rep == args.episodes_per_task - 1:
                    print(
                        f"[OpenWorld Ep {ep_id:03d}] {name} ({rep + 1}/{args.episodes_per_task}): "
                        f"{n_steps} steps | {note}"
                    )
                ep_id += 1

        summary = collector.save(args.out, args.summary_out)
        elapsed = time.perf_counter() - t0
        print(f"Saved Open-World dataset to {args.out} in {elapsed:.1f}s:", summary)


if __name__ == "__main__":
    main()
