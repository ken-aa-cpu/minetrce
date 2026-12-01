"""Automated Veteran trajectory collector in Headless Fabric 1.21.1 (Anti-Xray + 8-Chunk Radar)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from mc_ai.env.collect_novice_data import (
    aim_delta,
    count_voxel_id,
    randomize_initial_heading,
    setup_flat_arena,
)
from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    GoalPacket,
    GoalType,
    ObservationPacket,
    SkillExpert,
    VOXEL_RADIUS,
    VOXEL_SIZE,
    encode_action,
    observation_to_tensors,
)

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"
OUT_VETERAN_PATH = MC_AI_ROOT / "data" / "trajectories" / "veteran_v1_dataset.npz"


class VeteranCollector:
    def __init__(self, env: HeadlessMCEnv, vocab: Dict[str, Any], seed: int = 77) -> None:
        self.env = env
        self.rng = random.Random(seed)
        self.blocks = vocab["blocks"]["token_to_id"]
        self.items = vocab["items"]["token_to_id"]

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

    def run_nether_hazard(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        """Navigate across a netherrack bridge surrounded by lava pools without falling in."""
        setup_flat_arena(self.env, cx, cy, cz)
        # Build netherrack platform with lava flanking a 3-wide bridge at x=cx-1..cx+1
        self.env.send_command(f"fill {cx - 6} {cy - 1} {cz - 6} {cx + 6} {cy - 1} {cz + 6} minecraft:netherrack")
        self.env.send_command(f"fill {cx - 5} {cy - 1} {cz - 2} {cx - 2} {cy - 1} {cz + 3} minecraft:lava")
        self.env.send_command(f"fill {cx + 2} {cy - 1} {cz - 2} {cx + 5} {cy - 1} {cz + 3} minecraft:lava")
        self.env.send_command(f"fill {cx - 1} {cy - 1} {cz - 2} {cx + 1} {cy - 1} {cz + 3} minecraft:cobblestone")
        self.env.reset(x=cx + self.rng.uniform(-2.0, 2.0), y=cy + 0.1, z=cz - 5.0)
        obs, info = randomize_initial_heading(self.env, self.rng)

        waypoints = [(cx + 0.5, cy + 1.62, cz - 2.5), (cx + 0.5, cy + 1.62, cz + 4.8)]
        wp_idx = 0
        steps = 0
        reached = False
        for tick_idx in range(90):
            if not info["alive"]:
                break
            pos = info["pos"]
            wx, wy, wz = waypoints[wp_idx]
            dx, dz = wx - pos[0], wz - pos[2]
            dist = math.sqrt(dx * dx + dz * dz)
            if dist < 1.3:
                if wp_idx + 1 < len(waypoints):
                    wp_idx += 1
                    wx, wy, wz = waypoints[wp_idx]
                    dx, dz = wx - pos[0], wz - pos[2]
                else:
                    reached = True
                    break
            goal = GoalPacket(
                goal_type=int(GoalType.SURVIVE),
                target_block_id=self.blocks["netherrack"],
                target_rel_xyz=(dx, 0.0, dz),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], (wx, wy, wz))
            act = ActionPacket(
                forward=True,
                sneak=abs(pos[0] - (cx + 0.5)) > 0.9,
                dyaw=dyaw,
                dpitch=dpitch,
            )
            self._record_step(ep_id, 0, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        return steps, f"reached={reached},alive={info['alive']}"

    def run_mob_farm_base(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        """Build an 8-block mob-farm cobblestone channel and place water source at the head."""
        setup_flat_arena(self.env, cx, cy, cz)
        self.env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 3.5)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.1 with minecraft:cobblestone 64")
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.2 with minecraft:water_bucket 1")
        obs, info = randomize_initial_heading(self.env, self.rng)

        cobble_id = self.blocks["cobblestone"]
        cobble_item_id = self.items["cobblestone"]
        water_id = self.blocks["water"]
        water_item_id = self.items["water_bucket"]
        air_id = self.blocks["air"]

        # Two parallel channel walls of length 6 at x = cx-1 and cx+1, z = cz-1..cz+4
        wall_targets: List[Tuple[int, int, int]] = []
        for z_off in range(-1, 5):
            wall_targets.append((cx - 1, cy, cz + z_off))
            wall_targets.append((cx + 1, cy, cz + z_off))
        wall_targets.append((cx, cy, cz + 4))  # backstop block

        steps = 0
        target_idx = 0
        placed_water = False
        for tick_idx in range(130):
            if not info["alive"]:
                break
            pos = info["pos"]
            bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])

            if target_idx < len(wall_targets):
                while target_idx < len(wall_targets):
                    tx, ty, tz = wall_targets[target_idx]
                    rx, ry, rz = tx - bx + VOXEL_RADIUS, ty - by + VOXEL_RADIUS, tz - bz + VOXEL_RADIUS
                    if 0 <= rx < VOXEL_SIZE and 0 <= ry < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                        if int(obs.voxels[ry, rz, rx]) != air_id:
                            target_idx += 1
                            continue
                    break

            if target_idx < len(wall_targets):
                tx, ty, tz = wall_targets[target_idx]
                aim_xyz = (tx + 0.5, ty - 0.02, tz + 0.5)
                dx, dy, dz = tx + 0.5 - pos[0], ty - pos[1], tz + 0.5 - pos[2]
                dist = math.sqrt(dx * dx + dz * dz)
                goal = GoalPacket(
                    goal_type=int(GoalType.BUILD_BLUEPRINT),
                    target_block_id=cobble_id,
                    target_item_id=cobble_item_id,
                    target_rel_xyz=(dx, dy, dz),
                    preferred_expert=int(SkillExpert.MECHANICS_FARM),
                )
                dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], aim_xyz)
                aligned = abs(dyaw) <= 10.0 and abs(dpitch) <= 10.0
                act = ActionPacket(
                    forward=dist > 2.8,
                    back=dist < 1.25,
                    dyaw=dyaw,
                    dpitch=dpitch,
                    use_place=(1.2 <= dist <= 3.6 and aligned and tick_idx % 2 == 0),
                    hotbar_slot=1 if int(obs.self_state[11] * 8 + 0.5) != 1 else -1,
                )
            else:
                # Place water source at channel head (cx, cy, cz + 3)
                wx, wy, wz = cx, cy, cz + 3
                rx, ry, rz = wx - bx + VOXEL_RADIUS, wy - by + VOXEL_RADIUS, wz - bz + VOXEL_RADIUS
                if 0 <= rx < VOXEL_SIZE and 0 <= ry < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                    if int(obs.voxels[ry, rz, rx]) == water_id:
                        placed_water = True
                        break
                aim_xyz = (wx + 0.5, wy - 0.02, wz + 0.5)
                dx, dy, dz = wx + 0.5 - pos[0], wy - pos[1], wz + 0.5 - pos[2]
                dist = math.sqrt(dx * dx + dz * dz)
                goal = GoalPacket(
                    goal_type=int(GoalType.BUILD_BLUEPRINT),
                    target_block_id=water_id,
                    target_item_id=water_item_id,
                    target_rel_xyz=(dx, dy, dz),
                    preferred_expert=int(SkillExpert.MECHANICS_FARM),
                )
                dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], aim_xyz)
                aligned = abs(dyaw) <= 10.0 and abs(dpitch) <= 10.0
                act = ActionPacket(
                    forward=dist > 2.8,
                    back=dist < 1.5,
                    dyaw=dyaw,
                    dpitch=dpitch,
                    use_place=(1.3 <= dist <= 3.6 and aligned and tick_idx % 3 == 0),
                    hotbar_slot=2 if int(obs.self_state[11] * 8 + 0.5) != 2 else -1,
                )
            self._record_step(ep_id, 1, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        cobble_cnt = count_voxel_id(obs.voxels, cobble_id)
        return steps, f"cobble={cobble_cnt},water={placed_water}"

    def run_house_wall_2layer(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        """Build 2-layer starter house walls (oak_planks) to test retention of building expert."""
        setup_flat_arena(self.env, cx, cy, cz)
        self.env.reset(x=cx + 0.5, y=cy + 0.1, z=cz + 0.5)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.1 with minecraft:oak_planks 64")
        obs, info = randomize_initial_heading(self.env, self.rng)

        planks_id = self.blocks["oak_planks"]
        planks_item_id = self.items["oak_planks"]
        air_id = self.blocks["air"]

        targets: List[Tuple[int, int, int]] = []
        for layer in (0, 1):
            ty = cy + layer
            for x_off in range(-2, 3):
                targets.append((cx + x_off, ty, cz + 2))
            for z_off in (1, 0, -1, -2):
                targets.append((cx + 2, ty, cz + z_off))
                targets.append((cx - 2, ty, cz + z_off))

        steps = 0
        target_idx = 0
        for tick_idx in range(140):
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
            aim_xyz = (tx + 0.5, ty - 0.02, tz + 0.5)
            dx, dy, dz = tx + 0.5 - pos[0], ty - pos[1], tz + 0.5 - pos[2]
            dist = math.sqrt(dx * dx + dz * dz)
            goal = GoalPacket(
                goal_type=int(GoalType.BUILD_BLUEPRINT),
                target_block_id=planks_id,
                target_item_id=planks_item_id,
                target_rel_xyz=(dx, dy, dz),
                preferred_expert=int(SkillExpert.BUILDING),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], aim_xyz)
            aligned = abs(dyaw) <= 10.0 and abs(dpitch) <= 10.0
            act = ActionPacket(
                forward=dist > 2.8,
                back=dist < 1.25,
                dyaw=dyaw,
                dpitch=dpitch,
                use_place=(1.2 <= dist <= 3.6 and aligned and tick_idx % 2 == 0),
                hotbar_slot=1 if int(obs.self_state[11] * 8 + 0.5) != 1 else -1,
            )
            self._record_step(ep_id, 2, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        placed = count_voxel_id(obs.voxels, planks_id)
        return steps, f"placed={placed}/{len(targets)}"

    def save(self, out_path: Path) -> Dict[str, Any]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stacked = {k: np.stack(v, axis=0) for k, v in self.buffers.items()}
        np.savez_compressed(out_path, **stacked)
        task_counts = {
            name: int((stacked["task_id"] == idx).sum())
            for idx, name in enumerate(["nether_hazard", "mob_farm_base", "house_wall_2layer"])
        }
        return {"total_steps": int(len(stacked["episode_id"])), "task_counts": task_counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Veteran MC trajectories in headless Fabric 1.21.1.")
    parser.add_argument("--episodes-per-task", type=int, default=12)
    parser.add_argument("--tick-rate", type=int, default=200)
    parser.add_argument("--out", type=Path, default=OUT_VETERAN_PATH)
    args = parser.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
        env.spawn()
        env.set_tick_rate(args.tick_rate)
        env.send_command("gamerule doDaylightCycle false")
        env.send_command("gamerule doWeatherCycle false")
        env.send_command("time set 6000")
        env.send_command("weather clear")
        _, info0 = env.observe()
        cx, cy, cz = int(math.floor(info0["pos"][0])), max(64, int(math.floor(info0["pos"][1]))), int(math.floor(info0["pos"][2]))

        collector = VeteranCollector(env, vocab)
        tasks = [
            ("nether_hazard", collector.run_nether_hazard),
            ("mob_farm_base", collector.run_mob_farm_base),
            ("house_wall_2layer", collector.run_house_wall_2layer),
        ]

        ep_id = 0
        for rep in range(args.episodes_per_task):
            for name, fn in tasks:
                n_steps, note = fn(ep_id, cx, cy, cz)
                if rep < 2 or rep == args.episodes_per_task - 1:
                    print(f"[Vet Ep {ep_id:02d}] {name} ({rep + 1}/{args.episodes_per_task}): {n_steps} steps | {note}")
                ep_id += 1

        summary = collector.save(args.out)
        print("Saved Veteran dataset:", args.out, summary)


if __name__ == "__main__":
    main()
