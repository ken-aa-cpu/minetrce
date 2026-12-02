"""100% Local MistakeDetector & Rescue Teacher for RSI Data Flywheel (zero external LLM/API)."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Iterable, Optional, Tuple

import numpy as np

from mc_ai.env.collect_novice_data import aim_delta, find_nearest_voxel, wrap_deg
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    GoalPacket,
    GoalType,
    MAX_ENTITIES,
    ObservationPacket,
    VOXEL_RADIUS,
    VOXEL_SIZE,
)

NON_SOLID_NAMES: Tuple[str, ...] = (
    "air",
    "cave_air",
    "void_air",
    "water",
    "short_grass",
    "tall_grass",
    "fern",
    "large_fern",
    "dandelion",
    "poppy",
    "snow",
    "vine",
    "oak_leaves",
    "birch_leaves",
    "spruce_leaves",
    "dark_oak_leaves",
)


class MistakeDetector:
    """Tracks a rolling window of bot state and detects spinning, stuck, or whiffing failures."""

    def __init__(
        self,
        window_size: int = 15,
        spin_dyaw_deg: float = 180.0,
        spin_max_disp: float = 1.0,
        stuck_max_disp: float = 0.35,
        whiff_min_attack_ticks: int = 12,
    ) -> None:
        self.window_size = int(window_size)
        self.spin_dyaw_deg = float(spin_dyaw_deg)
        self.spin_max_disp = float(spin_max_disp)
        self.stuck_max_disp = float(stuck_max_disp)
        self.whiff_min_attack_ticks = int(whiff_min_attack_ticks)
        # Each entry: (x, z, yaw, attack_mine, target_count, items_count)
        self.window: Deque[Tuple[float, float, float, bool, int, int]] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self.window.clear()

    def update(
        self,
        x: float,
        z: float,
        yaw: float,
        attack_mine: bool,
        target_count: int,
        items_count: int = 0,
    ) -> Optional[str]:
        self.window.append((float(x), float(z), float(yaw), bool(attack_mine), int(target_count), int(items_count)))
        return self.detect()

    def detect(self) -> Optional[str]:
        if len(self.window) < self.window_size:
            return None

        pts = list(self.window)
        x0, z0, _, _, tgt0, itm0 = pts[0]
        x1, z1, _, _, tgt1, itm1 = pts[-1]
        disp = math.hypot(x1 - x0, z1 - z0)

        cum_abs_dyaw = 0.0
        attack_ticks = 0
        for idx, (_, _, yaw_i, atk_i, _, _) in enumerate(pts):
            if atk_i:
                attack_ticks += 1
            if idx > 0:
                cum_abs_dyaw += abs(wrap_deg(yaw_i - pts[idx - 1][2]))

        made_progress = (tgt1 < tgt0) or (itm1 > itm0)

        # 1. Spinning: large cumulative yaw rotation with minimal horizontal displacement
        if cum_abs_dyaw > self.spin_dyaw_deg and disp < self.spin_max_disp:
            return "spinning"

        # 2. Whiffing: swinging/mining >= 12 ticks without reducing target block/entity count
        if attack_ticks >= self.whiff_min_attack_ticks and tgt1 >= tgt0 and itm1 <= itm0:
            return "whiffing"

        # 3. Stuck: minimal displacement without breaking blocks or gaining items
        if disp < self.stuck_max_disp and not made_progress:
            return "stuck"

        return None


class LocalRescueTeacher:
    """Deterministic local rescue policy using 15x15x15 voxel obstacle checks and aim_delta."""

    def __init__(self, vocab: Dict[str, Any]) -> None:
        self.vocab = vocab
        self.blocks: Dict[str, int] = vocab["blocks"]["token_to_id"]
        self.items: Dict[str, int] = vocab["items"]["token_to_id"]
        self.entities: Dict[str, int] = vocab["entities"]["token_to_id"]

        self.air_id: int = int(self.blocks.get("air", 0))
        self.non_solid_ids: set[int] = {
            int(self.blocks[name]) for name in NON_SOLID_NAMES if name in self.blocks
        }
        self.non_solid_ids.add(self.air_id)

        self.axe_ids = self._collect_item_ids(("diamond_axe", "iron_axe", "stone_axe", "wooden_axe"))
        self.pickaxe_ids = self._collect_item_ids(("diamond_pickaxe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe"))
        self.sword_ids = self._collect_item_ids(("diamond_sword", "iron_sword", "stone_sword", "wooden_sword"))
        self.food_ids = self._collect_item_ids(("cooked_beef", "bread", "cooked_porkchop", "apple", "baked_potato"))

    def _collect_item_ids(self, names: Iterable[str]) -> list[int]:
        return [int(self.items[n]) for n in names if n in self.items]

    @staticmethod
    def _find_hotbar_slot(obs: ObservationPacket, candidate_ids: Iterable[int]) -> int:
        cand_set = {int(i) for i in candidate_ids if int(i) > 0}
        if not cand_set:
            return -1
        for slot in range(len(obs.hotbar_items)):
            if int(obs.hotbar_items[slot]) in cand_set and float(obs.hotbar_counts[slot]) > 0.0:
                return slot
        return -1

    def check_ledge_ahead(self, obs: ObservationPacket, yaw_deg: float) -> Tuple[bool, bool]:
        """Check 1-2 blocks ahead in 15x15x15 voxels for (has_1block_ledge, has_tall_obstacle)."""
        rad = math.radians(yaw_deg)
        fx = -math.sin(rad)
        fz = math.cos(rad)
        has_ledge = False
        has_tall = False
        for dist in (1.0, 1.75):
            rx = VOXEL_RADIUS + int(round(fx * dist))
            rz = VOXEL_RADIUS + int(round(fz * dist))
            if 0 <= rx < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                feet_blk = int(obs.voxels[VOXEL_RADIUS, rz, rx])
                head_blk = int(obs.voxels[VOXEL_RADIUS + 1, rz, rx])
                feet_solid = feet_blk not in self.non_solid_ids
                head_solid = head_blk not in self.non_solid_ids
                if feet_solid and not head_solid:
                    has_ledge = True
                elif feet_solid and head_solid:
                    has_tall = True
        return has_ledge, has_tall

    def _side_clearance(self, obs: ObservationPacket, yaw_deg: float) -> int:
        """Count non-solid feet+head voxels along a given heading (1..2 blocks out)."""
        rad = math.radians(yaw_deg)
        fx = -math.sin(rad)
        fz = math.cos(rad)
        clear = 0
        for dist in (1.0, 1.75):
            rx = VOXEL_RADIUS + int(round(fx * dist))
            rz = VOXEL_RADIUS + int(round(fz * dist))
            if 0 <= rx < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                if int(obs.voxels[VOXEL_RADIUS, rz, rx]) in self.non_solid_ids:
                    clear += 1
                if int(obs.voxels[VOXEL_RADIUS + 1, rz, rx]) in self.non_solid_ids:
                    clear += 1
        return clear

    def _stuck_avoidance_steer(self, obs: ObservationPacket, yaw_deg: float) -> Tuple[bool, bool, float]:
        """Choose (left, right, dyaw) to route around head-level obstacles in 15x15x15 voxels."""
        left_clear = self._side_clearance(obs, yaw_deg - 45.0)
        right_clear = self._side_clearance(obs, yaw_deg + 45.0)
        if left_clear >= right_clear:
            return True, False, -22.0
        return False, True, 22.0

    def act(
        self,
        obs: ObservationPacket,
        info: Dict[str, Any],
        goal: GoalPacket,
        vocab: Optional[Dict[str, Any]] = None,
        mistake: Optional[str] = None,
    ) -> ActionPacket:
        """Compute a clean local recovery ActionPacket with stuck obstacle-avoidance & combat recovery."""
        _ = vocab  # Signature compatibility if caller passes vocab explicitly
        pos = tuple(float(v) for v in info["pos"])
        yaw = float(info["yaw"])
        pitch = float(info["pitch"])
        cur_slot = int(obs.self_state[11] * 8.0 + 0.5)
        in_water = float(obs.self_state[5]) > 0.5
        has_ledge, has_tall = self.check_ledge_ahead(obs, yaw)
        should_jump = has_ledge or in_water or (mistake == "stuck")

        gtype = int(goal.goal_type)

        # Stuck obstacle-avoidance: route around 2-block walls/trees instead of pushing head-on
        if mistake == "stuck" and has_tall:
            steer_left, steer_right, steer_dyaw = self._stuck_avoidance_steer(obs, yaw)
            return ActionPacket(
                forward=True,
                left=steer_left,
                right=steer_right,
                jump=True,
                dyaw=steer_dyaw,
            )

        # 1. Chop tree / Mine ore: lock onto nearest target voxel (or fallback to goal_rel_xyz)
        if gtype in (int(GoalType.CHOP_TREE), int(GoalType.MINE_ORE)):
            desired_ids = self.axe_ids if gtype == int(GoalType.CHOP_TREE) else self.pickaxe_ids
            want_slot = self._find_hotbar_slot(obs, desired_ids)
            hb_cmd = want_slot if (want_slot >= 0 and cur_slot != want_slot) else -1

            target_xyz = None
            if int(goal.target_block_id) > 0:
                target_xyz = find_nearest_voxel(obs.voxels, int(goal.target_block_id), pos)
            if target_xyz is None:
                rx, ry, rz = goal.target_rel_xyz
                if abs(rx) + abs(ry) + abs(rz) > 1e-3:
                    target_xyz = (pos[0] + rx, pos[1] + ry + 0.5, pos[2] + rz)

            if target_xyz is not None:
                dx = target_xyz[0] - pos[0]
                dz = target_xyz[2] - pos[2]
                dist = math.hypot(dx, dz)
                dyaw, dpitch = aim_delta(pos, yaw, pitch, target_xyz)
                aligned = abs(dyaw) <= 15.0 and abs(dpitch) <= 20.0
                return ActionPacket(
                    forward=True if mistake == "stuck" else (dist > 2.2),
                    jump=should_jump,
                    dyaw=dyaw,
                    dpitch=dpitch,
                    attack_mine=(dist <= 3.8 and aligned) or (has_tall and aligned),
                    hotbar_slot=hb_cmd,
                )
            return ActionPacket(forward=True, jump=should_jump, dyaw=15.0, hotbar_slot=hb_cmd)

        # 2. Combat: eat only if health < 0.55 and food present, else aggressively engage nearest hostile
        if gtype == int(GoalType.COMBAT):
            health = float(obs.self_state[0])
            food_slot = self._find_hotbar_slot(obs, self.food_ids)
            if health < 0.55 and food_slot >= 0:
                return ActionPacket(
                    back=True,
                    jump=in_water,
                    use_place=True,
                    hotbar_slot=food_slot if cur_slot != food_slot else -1,
                )

            sword_slot = self._find_hotbar_slot(obs, self.sword_ids)
            hb_cmd = sword_slot if (sword_slot >= 0 and cur_slot != sword_slot) else -1
            hostiles = [
                obs.entities[i]
                for i in range(MAX_ENTITIES)
                if obs.entity_mask[i] and float(obs.entities[i, 10]) > 0.5
            ]
            if hostiles:
                hostiles.sort(key=lambda e: float(e[11]))
                tgt = hostiles[0]
                edx, edy, edz = float(tgt[1]), float(tgt[2]), float(tgt[3])
                dist = math.hypot(edx, edz)
                aim_xyz = (pos[0] + edx, pos[1] + edy + 0.9, pos[2] + edz)
                dyaw, dpitch = aim_delta(pos, yaw, pitch, aim_xyz)
                aligned = abs(dyaw) <= 18.0
                blocked = should_jump or has_tall
                return ActionPacket(
                    forward=(dist > 2.0),
                    back=False,
                    sprint=(dist > 3.2),
                    jump=(blocked or (dist < 3.2 and aligned)),
                    dyaw=dyaw,
                    dpitch=dpitch,
                    attack_mine=(dist <= 3.6 and aligned),
                    hotbar_slot=hb_cmd,
                )

            rx, ry, rz = goal.target_rel_xyz
            if math.hypot(rx, rz) > 0.5:
                dyaw, dpitch = aim_delta(pos, yaw, pitch, (pos[0] + rx, pos[1] + ry + 1.0, pos[2] + rz))
                return ActionPacket(forward=True, jump=should_jump, dyaw=dyaw, dpitch=dpitch, hotbar_slot=hb_cmd)
            return ActionPacket(dyaw=30.0, jump=in_water, hotbar_slot=hb_cmd)

        # 3. Build / Redstone blueprint placement
        if gtype == int(GoalType.BUILD_BLUEPRINT):
            item_slot = self._find_hotbar_slot(obs, [int(goal.target_item_id)])
            hb_cmd = item_slot if (item_slot >= 0 and cur_slot != item_slot) else -1
            rx, ry, rz = goal.target_rel_xyz
            aim_xyz = (pos[0] + rx, pos[1] + ry + 0.15, pos[2] + rz)
            dist = math.hypot(rx, rz)
            dyaw, dpitch = aim_delta(pos, yaw, pitch, aim_xyz)
            aligned = abs(dyaw) <= 15.0 and abs(dpitch) <= 20.0
            return ActionPacket(
                forward=dist > 2.7,
                back=dist < 1.25,
                jump=should_jump,
                dyaw=dyaw,
                dpitch=dpitch,
                use_place=(1.2 <= dist <= 3.8 and aligned),
                hotbar_slot=hb_cmd,
            )

        # 4. Default navigation (GO_TO / EXPLORE / SURVIVE)
        rx, ry, rz = goal.target_rel_xyz
        aim_xyz = (pos[0] + rx, pos[1] + ry + 1.4, pos[2] + rz)
        dyaw, dpitch = aim_delta(pos, yaw, pitch, aim_xyz)
        return ActionPacket(
            forward=True,
            jump=should_jump,
            sprint=(abs(dyaw) <= 20.0 and not has_ledge and not in_water),
            dyaw=dyaw,
            dpitch=dpitch,
        )
