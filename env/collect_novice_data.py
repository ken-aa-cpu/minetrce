"""Automated Novice trajectory collector in Headless Fabric 1.21.1 with true 3D perception."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    DPITCH_BINS,
    DYAW_BINS,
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
OUT_DATASET_PATH = MC_AI_ROOT / "data" / "trajectories" / "novice_v2_dataset.npz"


def wrap_deg(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def aim_delta(
    cur_pos: Tuple[float, float, float],
    cur_yaw: float,
    cur_pitch: float,
    target_xyz: Tuple[float, float, float],
) -> Tuple[float, float]:
    dx = target_xyz[0] - cur_pos[0]
    dy = target_xyz[1] - (cur_pos[1] + 1.62)
    dz = target_xyz[2] - cur_pos[2]
    horiz = math.sqrt(dx * dx + dz * dz)
    target_yaw = math.degrees(math.atan2(-dx, dz))
    target_pitch = -math.degrees(math.atan2(dy, max(horiz, 1e-4)))
    dyaw = wrap_deg(target_yaw - cur_yaw)
    dpitch = target_pitch - cur_pitch
    q_dyaw = float(min(DYAW_BINS, key=lambda b: abs(b - dyaw)))
    q_dpitch = float(min(DPITCH_BINS, key=lambda b: abs(b - dpitch)))
    return q_dyaw, q_dpitch


def find_nearest_voxel(
    voxels: np.ndarray,
    target_id: int,
    bot_pos: Tuple[float, float, float],
) -> Tuple[float, float, float] | None:
    hits = np.argwhere(voxels == target_id)
    if len(hits) == 0:
        return None
    bx, by, bz = math.floor(bot_pos[0]), math.floor(bot_pos[1]), math.floor(bot_pos[2])
    best_dist = 1e9
    best_xyz = None
    for y_i, z_i, x_i in hits:
        dx = int(x_i) - VOXEL_RADIUS
        dy = int(y_i) - VOXEL_RADIUS
        dz = int(z_i) - VOXEL_RADIUS
        d2 = dx * dx + (dy - 1) * (dy - 1) + dz * dz
        if d2 < best_dist:
            best_dist = d2
            best_xyz = (bx + dx + 0.5, by + dy + 0.5, bz + dz + 0.5)
    return best_xyz


def count_voxel_id(voxels: np.ndarray, target_id: int) -> int:
    return int((voxels == target_id).sum())


def setup_flat_arena(env: HeadlessMCEnv, cx: int, cy: int, cz: int) -> None:
    """Clear a 19x10x19 test arena with a solid stone floor at y=cy-1."""
    env.send_command(f"fill {cx - 9} {cy - 2} {cz - 9} {cx + 9} {cy - 1} {cz + 9} minecraft:stone")
    env.send_command(f"fill {cx - 9} {cy} {cz - 9} {cx + 9} {cy + 9} {cz + 9} minecraft:air")
    env.send_command("kill @e[type=!player,distance=..40]")


def randomize_initial_heading(env: HeadlessMCEnv, rng: random.Random) -> Tuple[ObservationPacket, Dict[str, Any]]:
    """Turn the bot to a random yaw offset so trajectories cover multi-angle spatial aiming."""
    yaw_steps = rng.choice([-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0])
    return env.step(ActionPacket(dyaw=yaw_steps))


class NoviceCollector:
    def __init__(self, env: HeadlessMCEnv, vocab: Dict[str, Any], seed: int = 42) -> None:
        self.env = env
        self.rng = random.Random(seed)
        self.blocks = vocab["blocks"]["token_to_id"]
        self.items = vocab["items"]["token_to_id"]
        self.entities = vocab["entities"]["token_to_id"]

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

    def run_explore(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        setup_flat_arena(self.env, cx, cy, cz)
        self.env.send_command(f"fill {cx - 2} {cy} {cz + 2} {cx + 2} {cy} {cz + 2} minecraft:cobblestone")
        self.env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 6.0)
        obs, info = randomize_initial_heading(self.env, self.rng)
        tx = cx + self.rng.uniform(-6.0, 6.0)
        tz = cz + self.rng.uniform(4.0, 7.5)
        steps = 0
        reached = False
        for tick_idx in range(85):
            if not info["alive"]:
                break
            pos = info["pos"]
            dx, dz = tx - pos[0], tz - pos[2]
            dist = math.sqrt(dx * dx + dz * dz)
            if dist < 1.5:
                reached = True
                break
            goal = GoalPacket(
                goal_type=int(GoalType.EXPLORE),
                target_rel_xyz=(dx, 0.0, dz),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], (tx, pos[1] + 1.62, tz))
            act = ActionPacket(
                forward=True,
                sprint=dist > 4.0,
                jump=(tick_idx % 9 == 4),
                dyaw=dyaw,
                dpitch=dpitch,
            )
            self._record_step(ep_id, 0, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        return steps, f"reached={reached}"

    def run_chop_tree(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        setup_flat_arena(self.env, cx, cy, cz)
        tx, tz = cx + self.rng.randint(-3, 3), cz + self.rng.randint(3, 5)
        self.env.send_command(f"fill {tx} {cy} {tz} {tx} {cy + 3} {tz} minecraft:oak_log")
        self.env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 1.5)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.0 with minecraft:stone_axe 1")
        obs, info = randomize_initial_heading(self.env, self.rng)

        oak_id = self.blocks["oak_log"]
        axe_id = self.items["stone_axe"]
        initial_logs = count_voxel_id(obs.voxels, oak_id)
        steps = 0
        for _ in range(110):
            if not info["alive"]:
                break
            target_xyz = find_nearest_voxel(obs.voxels, oak_id, info["pos"])
            if target_xyz is None:
                break
            pos = info["pos"]
            dx = target_xyz[0] - pos[0]
            dy = target_xyz[1] - pos[1]
            dz = target_xyz[2] - pos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            # Zero target_rel_xyz: model must perceive oak_log from obs.voxels!
            goal = GoalPacket(
                goal_type=int(GoalType.CHOP_TREE),
                target_block_id=oak_id,
                target_item_id=axe_id,
                target_rel_xyz=(0.0, 0.0, 0.0),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], target_xyz)
            aligned = abs(dyaw) <= 5.0 and abs(dpitch) <= 5.0
            act = ActionPacket(
                forward=dist > 2.4,
                dyaw=dyaw,
                dpitch=dpitch,
                attack_mine=(dist <= 3.6 and aligned),
                hotbar_slot=0 if int(obs.self_state[11] * 8 + 0.5) != 0 else -1,
            )
            self._record_step(ep_id, 1, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        rem_logs = count_voxel_id(obs.voxels, oak_id)
        return steps, f"broken={max(0, initial_logs - rem_logs)}/{initial_logs}"

    def run_mine_ore(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        setup_flat_arena(self.env, cx, cy, cz)
        tx, tz = cx + self.rng.randint(-2, 2), cz + self.rng.randint(3, 5)
        self.env.send_command(f"fill {tx - 1} {cy} {tz} {tx + 1} {cy + 1} {tz} minecraft:coal_ore")
        self.env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 1.5)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.0 with minecraft:stone_pickaxe 1")
        obs, info = randomize_initial_heading(self.env, self.rng)

        coal_id = self.blocks["coal_ore"]
        pick_id = self.items["stone_pickaxe"]
        initial_ores = count_voxel_id(obs.voxels, coal_id)
        steps = 0
        for _ in range(110):
            if not info["alive"]:
                break
            target_xyz = find_nearest_voxel(obs.voxels, coal_id, info["pos"])
            if target_xyz is None:
                break
            pos = info["pos"]
            dx = target_xyz[0] - pos[0]
            dy = target_xyz[1] - pos[1]
            dz = target_xyz[2] - pos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            # Zero target_rel_xyz: model must perceive coal_ore from obs.voxels!
            goal = GoalPacket(
                goal_type=int(GoalType.MINE_ORE),
                target_block_id=coal_id,
                target_item_id=pick_id,
                target_rel_xyz=(0.0, 0.0, 0.0),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], target_xyz)
            aligned = abs(dyaw) <= 5.0 and abs(dpitch) <= 5.0
            act = ActionPacket(
                forward=dist > 2.4,
                dyaw=dyaw,
                dpitch=dpitch,
                attack_mine=(dist <= 3.6 and aligned),
                hotbar_slot=0 if int(obs.self_state[11] * 8 + 0.5) != 0 else -1,
            )
            self._record_step(ep_id, 2, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        rem_ores = count_voxel_id(obs.voxels, coal_id)
        return steps, f"mined={max(0, initial_ores - rem_ores)}/{initial_ores}"

    def run_combat(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        setup_flat_arena(self.env, cx, cy, cz)
        self.env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 3.0)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.0 with minecraft:iron_sword 1")
        self.env.send_command(f"item replace entity {self.env.bot_name} armor.chest with minecraft:iron_chestplate 1")
        self.env.send_command(f"item replace entity {self.env.bot_name} armor.head with minecraft:iron_helmet 1")
        zx = cx + self.rng.uniform(-2.5, 2.5)
        zz = cz + self.rng.uniform(2.5, 4.5)
        self.env.send_command(f"summon minecraft:zombie {zx:.1f} {cy} {zz:.1f}")
        obs, info = randomize_initial_heading(self.env, self.rng)

        zombie_id = self.entities["zombie"]
        sword_id = self.items["iron_sword"]
        steps = 0
        killed = False
        for tick_idx in range(110):
            if not info["alive"]:
                break
            found = None
            for i in range(MAX_ENTITIES):
                if obs.entity_mask[i] and int(obs.entities[i, 0]) == zombie_id:
                    found = obs.entities[i]
                    break
            if found is None:
                killed = True
                break
            pos = info["pos"]
            dx, dy, dz = float(found[1]), float(found[2]), float(found[3])
            dist = float(found[11])
            target_xyz = (pos[0] + dx, pos[1] + dy + 1.1, pos[2] + dz)
            # Zero target_rel_xyz: model must perceive zombie from obs.entities!
            goal = GoalPacket(
                goal_type=int(GoalType.COMBAT),
                target_entity_id=zombie_id,
                target_item_id=sword_id,
                target_rel_xyz=(0.0, 0.0, 0.0),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], target_xyz)
            aligned = abs(dyaw) <= 5.0 and abs(dpitch) <= 5.0
            act = ActionPacket(
                forward=dist > 2.4,
                back=dist < 1.4,
                left=(tick_idx % 20 < 10 and dist < 3.2),
                right=(tick_idx % 20 >= 10 and dist < 3.2),
                jump=(tick_idx % 12 == 0 and dist <= 3.0),
                dyaw=dyaw,
                dpitch=dpitch,
                attack_mine=(dist <= 3.5 and aligned and (tick_idx % 6 == 0)),
                hotbar_slot=0 if int(obs.self_state[11] * 8 + 0.5) != 0 else -1,
            )
            self._record_step(ep_id, 3, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        return steps, f"killed={killed},alive={info['alive']}"

    def run_build_tofu_house(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        setup_flat_arena(self.env, cx, cy, cz)
        self.env.reset(x=cx + 0.5, y=cy + 0.1, z=cz + 0.5)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.1 with minecraft:oak_planks 64")
        obs, info = randomize_initial_heading(self.env, self.rng)

        planks_id = self.blocks["oak_planks"]
        planks_item_id = self.items["oak_planks"]
        air_id = self.blocks["air"]

        wall_targets: List[Tuple[int, int, int]] = []
        for x_off in range(-2, 3):
            wall_targets.append((cx + x_off, cy, cz + 2))
        for z_off in (1, 0, -1, -2):
            wall_targets.append((cx + 2, cy, cz + z_off))
            wall_targets.append((cx - 2, cy, cz + z_off))
        for x_off in (-1, 1):
            wall_targets.append((cx + x_off, cy, cz - 2))

        steps = 0
        target_idx = 0
        for tick_idx in range(130):
            if not info["alive"] or target_idx >= len(wall_targets):
                break
            tx, ty, tz = wall_targets[target_idx]
            pos = info["pos"]
            bx, by, bz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])
            rx, ry, rz = tx - bx + VOXEL_RADIUS, ty - by + VOXEL_RADIUS, tz - bz + VOXEL_RADIUS
            if 0 <= rx < VOXEL_SIZE and 0 <= ry < VOXEL_SIZE and 0 <= rz < VOXEL_SIZE:
                if int(obs.voxels[ry, rz, rx]) != air_id:
                    target_idx += 1
                    continue

            aim_xyz = (tx + 0.5, ty - 0.02, tz + 0.5)
            dx = tx + 0.5 - pos[0]
            dy = ty - pos[1]
            dz = tz + 0.5 - pos[2]
            dist = math.sqrt(dx * dx + dz * dz)

            goal = GoalPacket(
                goal_type=int(GoalType.BUILD_BLUEPRINT),
                target_block_id=planks_id,
                target_item_id=planks_item_id,
                target_rel_xyz=(dx, dy, dz),
                preferred_expert=int(SkillExpert.BUILDING),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], aim_xyz)
            aligned = abs(dyaw) <= 15.0 and abs(dpitch) <= 15.0
            too_close = dist < 1.25
            act = ActionPacket(
                forward=(dist > 2.8),
                back=too_close,
                dyaw=dyaw,
                dpitch=dpitch,
                use_place=(1.2 <= dist <= 3.6 and aligned and tick_idx % 2 == 0),
                hotbar_slot=1 if int(obs.self_state[11] * 8 + 0.5) != 1 else -1,
            )
            self._record_step(ep_id, 4, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        placed = count_voxel_id(obs.voxels, planks_id)
        return steps, f"placed={placed}/{len(wall_targets)}"

    def save(self, out_path: Path) -> Dict[str, Any]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stacked = {k: np.stack(v, axis=0) for k, v in self.buffers.items()}
        np.savez_compressed(out_path, **stacked)
        task_counts = {
            name: int((stacked["task_id"] == idx).sum())
            for idx, name in enumerate(["explore", "chop_tree", "mine_ore", "combat", "build_tofu_house"])
        }
        return {"total_steps": int(len(stacked["episode_id"])), "task_counts": task_counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Novice MC trajectories in headless Fabric 1.21.1.")
    parser.add_argument("--episodes-per-task", type=int, default=20)
    parser.add_argument("--tick-rate", type=int, default=200)
    parser.add_argument("--out", type=Path, default=OUT_DATASET_PATH)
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

        collector = NoviceCollector(env, vocab)
        tasks = [
            ("explore", collector.run_explore),
            ("chop_tree", collector.run_chop_tree),
            ("mine_ore", collector.run_mine_ore),
            ("combat", collector.run_combat),
            ("build_tofu_house", collector.run_build_tofu_house),
        ]

        ep_id = 0
        for rep in range(args.episodes_per_task):
            for name, fn in tasks:
                n_steps, note = fn(ep_id, cx, cy, cz)
                if rep < 2 or rep == args.episodes_per_task - 1:
                    print(f"[Ep {ep_id:03d}] {name} ({rep + 1}/{args.episodes_per_task}): {n_steps} steps | {note}")
                ep_id += 1

        summary = collector.save(args.out)
        print("Saved dataset:", args.out, summary)


if __name__ == "__main__":
    main()
