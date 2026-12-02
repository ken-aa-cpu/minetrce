"""Automated Master trajectory collector in Headless Fabric 1.21.1 (Redstone + End Crystal Combat)."""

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
OUT_MASTER_PATH = MC_AI_ROOT / "data" / "trajectories" / "master_v1_dataset.npz"


class MasterCollector:
    def __init__(self, env: HeadlessMCEnv, vocab: Dict[str, Any], seed: int = 99) -> None:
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

    def _place_sequence(
        self,
        ep_id: int,
        task_id: int,
        obs: ObservationPacket,
        info: Dict[str, Any],
        plan: List[Tuple[int, int, int, int, int, int]],
        max_ticks: int = 120,
    ) -> Tuple[int, ObservationPacket, Dict[str, Any]]:
        """Place a sequence of (tx, ty, tz, block_id, item_id, hotbar_slot) targets."""
        air_id = self.blocks["air"]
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
                    if int(obs.voxels[ry, rz, rx]) != air_id:
                        target_idx += 1
                        continue
                break

            if target_idx >= len(plan):
                break

            tx, ty, tz, blk_id, itm_id, slot_idx = plan[target_idx]
            aim_xyz = (tx + 0.5, ty - 0.02, tz + 0.5)
            dx, dy, dz = tx + 0.5 - pos[0], ty - pos[1], tz + 0.5 - pos[2]
            dist = math.sqrt(dx * dx + dz * dz)
            goal = GoalPacket(
                goal_type=int(GoalType.BUILD_BLUEPRINT),
                target_block_id=blk_id,
                target_item_id=itm_id,
                target_rel_xyz=(dx, dy, dz),
                preferred_expert=int(SkillExpert.REDSTONE),
            )
            dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], aim_xyz)
            aligned = abs(dyaw) <= 10.0 and abs(dpitch) <= 10.0
            cur_slot = int(obs.self_state[11] * 8 + 0.5)
            act = ActionPacket(
                forward=dist > 2.8,
                back=dist < 1.25,
                dyaw=dyaw,
                dpitch=dpitch,
                use_place=(1.2 <= dist <= 3.6 and aligned and tick_idx % 2 == 0),
                hotbar_slot=slot_idx if cur_slot != slot_idx else -1,
            )
            self._record_step(ep_id, task_id, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        return steps, obs, info

    def run_redstone_circuit(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        """Lay redstone dust line and power a redstone lamp with a redstone torch."""
        setup_flat_arena(self.env, cx, cy, cz)
        self.env.send_command(f"setblock {cx} {cy} {cz + 4} minecraft:redstone_lamp")
        self.env.reset(x=cx + self.rng.uniform(-1.2, 1.2), y=cy + 0.1, z=cz - 3.5)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.1 with minecraft:redstone 64")
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.2 with minecraft:redstone_torch 16")
        obs, info = randomize_initial_heading(self.env, self.rng)

        wire_id = self.blocks["redstone_wire"]
        wire_item = self.items["redstone"]
        torch_id = self.blocks["redstone_torch"]
        torch_item = self.items["redstone_torch"]

        plan = [
            (cx, cy, cz + 3, wire_id, wire_item, 1),
            (cx, cy, cz + 2, wire_id, wire_item, 1),
            (cx, cy, cz + 1, wire_id, wire_item, 1),
            (cx, cy, cz, wire_id, wire_item, 1),
            (cx, cy, cz - 1, torch_id, torch_item, 2),
        ]
        steps, obs, _ = self._place_sequence(ep_id, 0, obs, info, plan, max_ticks=120)
        wires = count_voxel_id(obs.voxels, wire_id)
        torches = count_voxel_id(obs.voxels, torch_id)
        return steps, f"wires={wires},torches={torches}"

    def run_redstone_piston_gate(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        """Wire redstone dust + repeater + redstone torch to trigger an upward piston."""
        setup_flat_arena(self.env, cx, cy, cz)
        self.env.send_command(f"setblock {cx + 1} {cy} {cz + 3} minecraft:piston[facing=up]")
        self.env.reset(x=cx + self.rng.uniform(-1.5, 1.5), y=cy + 0.1, z=cz - 3.5)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.1 with minecraft:redstone 64")
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.2 with minecraft:repeater 16")
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.3 with minecraft:redstone_torch 16")
        obs, info = randomize_initial_heading(self.env, self.rng)

        wire_id = self.blocks["redstone_wire"]
        wire_item = self.items["redstone"]
        rep_id = self.blocks["repeater"]
        rep_item = self.items["repeater"]
        torch_id = self.blocks["redstone_torch"]
        torch_item = self.items["redstone_torch"]

        plan = [
            (cx, cy, cz + 3, wire_id, wire_item, 1),
            (cx, cy, cz + 2, rep_id, rep_item, 2),
            (cx, cy, cz + 1, wire_id, wire_item, 1),
            (cx, cy, cz, torch_id, torch_item, 3),
        ]
        steps, obs, _ = self._place_sequence(ep_id, 1, obs, info, plan, max_ticks=120)
        wires = count_voxel_id(obs.voxels, wire_id)
        reps = count_voxel_id(obs.voxels, rep_id)
        torches = count_voxel_id(obs.voxels, torch_id)
        return steps, f"wires={wires},rep={reps},torch={torches}"

    def run_end_crystal_combat(self, ep_id: int, cx: int, cy: int, cz: int) -> Tuple[int, str]:
        """Destroy an End Crystal on obsidian and eliminate a nearby hostile mob using pure entity perception."""
        setup_flat_arena(self.env, cx, cy, cz)
        self.env.send_command(f"fill {cx - 6} {cy - 1} {cz - 6} {cx + 6} {cy - 1} {cz + 6} minecraft:end_stone")
        self.env.send_command(f"setblock {cx} {cy} {cz + 3} minecraft:obsidian")
        self.env.reset(x=cx + 0.5, y=cy + 0.1, z=cz - 2.5)
        self.env.send_command(f"item replace entity {self.env.bot_name} hotbar.0 with minecraft:diamond_sword 1")
        self.env.send_command(f"effect give {self.env.bot_name} minecraft:resistance 30 3 true")
        self.env.send_command(f"summon minecraft:end_crystal {cx + 0.5} {cy + 1} {cz + 3.5}")
        angle = self.rng.uniform(0, 2 * math.pi)
        dist_m = self.rng.uniform(3.8, 5.0)
        mx = cx + 0.5 + math.cos(angle) * dist_m
        mz = cz + 0.5 + math.sin(angle) * dist_m
        self.env.send_command(f"summon minecraft:zombie {mx:.2f} {cy} {mz:.2f}")
        obs, info = randomize_initial_heading(self.env, self.rng)

        crystal_id = self.entities["end_crystal"]
        zombie_id = self.entities["zombie"]

        steps = 0
        crystal_destroyed = False
        mob_killed = False
        for tick_idx in range(110):
            if not info["alive"]:
                break
            pos = info["pos"]
            crystals = [
                obs.entities[i]
                for i in range(MAX_ENTITIES)
                if obs.entity_mask[i] and int(obs.entities[i, 0]) == crystal_id
            ]
            hostiles = [
                obs.entities[i]
                for i in range(MAX_ENTITIES)
                if obs.entity_mask[i]
                and (int(obs.entities[i, 0]) == zombie_id or float(obs.entities[i, 10]) > 0.5)
            ]

            if not crystals:
                crystal_destroyed = True
            if crystal_destroyed and not hostiles:
                mob_killed = True
                break

            target_ent = crystals[0] if crystals else (hostiles[0] if hostiles else None)
            goal = GoalPacket(
                goal_type=int(GoalType.COMBAT),
                target_entity_id=crystal_id if crystals else zombie_id,
                target_rel_xyz=(0.0, 0.0, 0.0),  # Pure entity perception
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            cur_slot = int(obs.self_state[11] * 8 + 0.5)
            if target_ent is not None:
                ent_type = int(target_ent[0])
                edx, edy, edz = float(target_ent[1]), float(target_ent[2]), float(target_ent[3])
                aim_xyz = (
                    pos[0] + edx,
                    pos[1] + edy + (0.6 if ent_type == crystal_id else 0.9),
                    pos[2] + edz,
                )
                dyaw, dpitch = aim_delta(pos, info["yaw"], info["pitch"], aim_xyz)
                dist = math.sqrt(edx ** 2 + edz ** 2)
                aligned = abs(dyaw) <= 14.0
                act = ActionPacket(
                    forward=dist > 2.2,
                    sprint=dist > 3.5,
                    dyaw=dyaw,
                    dpitch=dpitch,
                    attack_mine=(dist <= 3.6 and aligned and tick_idx % 2 == 0),
                    hotbar_slot=0 if cur_slot != 0 else -1,
                )
            else:
                act = ActionPacket(dyaw=30.0, hotbar_slot=0 if cur_slot != 0 else -1)
            self._record_step(ep_id, 2, obs, goal, act)
            obs, info = self.env.step(act)
            steps += 1
        return steps, f"crystal_destroyed={crystal_destroyed},mob_killed={mob_killed},alive={info['alive']}"

    def save(self, out_path: Path) -> Dict[str, Any]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stacked = {k: np.stack(v, axis=0) for k, v in self.buffers.items()}
        np.savez_compressed(out_path, **stacked)
        task_counts = {
            name: int((stacked["task_id"] == idx).sum())
            for idx, name in enumerate(["redstone_circuit", "redstone_piston_gate", "end_crystal_combat"])
        }
        return {"total_steps": int(len(stacked["episode_id"])), "task_counts": task_counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Master MC trajectories in headless Fabric 1.21.1.")
    parser.add_argument("--episodes-per-task", type=int, default=12)
    parser.add_argument("--tick-rate", type=int, default=200)
    parser.add_argument("--out", type=Path, default=OUT_MASTER_PATH)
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
        cx, cy, cz = (
            int(math.floor(info0["pos"][0])),
            max(64, int(math.floor(info0["pos"][1]))),
            int(math.floor(info0["pos"][2])),
        )

        collector = MasterCollector(env, vocab)
        tasks = [
            ("redstone_circuit", collector.run_redstone_circuit),
            ("redstone_piston_gate", collector.run_redstone_piston_gate),
            ("end_crystal_combat", collector.run_end_crystal_combat),
        ]

        ep_id = 0
        for rep in range(args.episodes_per_task):
            for name, fn in tasks:
                n_steps, note = fn(ep_id, cx, cy, cz)
                if rep < 2 or rep == args.episodes_per_task - 1:
                    print(f"[Master Ep {ep_id:02d}] {name} ({rep + 1}/{args.episodes_per_task}): {n_steps} steps | {note}")
                ep_id += 1

        summary = collector.save(args.out)
        print("Saved Master dataset:", args.out, summary)


if __name__ == "__main__":
    main()
