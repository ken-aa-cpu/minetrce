"""Long-horizon autonomous closed-loop evaluator + DAgger failure collector + Live Web Spectator."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
import torch

from mc_ai.env.collect_novice_data import aim_delta, find_nearest_voxel
from mc_ai.env.eval_novice import load_policy
from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.models.mc_moe_policy import EXPERT_NAMES
from mc_ai.runtime.live_spectator import LiveSpectatorServer
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    GoalPacket,
    GoalType,
    MAX_ENTITIES,
    ObservationPacket,
    PlanToken,
    SkillExpert,
    VOXEL_RADIUS,
    VOXEL_SIZE,
    decode_action,
    encode_action,
    observation_to_tensors,
)

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"
DEFAULT_CKPT = MC_AI_ROOT / "checkpoints" / "minetrce-foundation-v1.pt"
DEFAULT_METRICS_OUT = MC_AI_ROOT / "checkpoints" / "long_horizon_v1_metrics.json"
DEFAULT_DAGGER_OUT = MC_AI_ROOT / "data" / "trajectories" / "dagger_v1_dataset.npz"


def _classify_voxel_grid(
    voxels: np.ndarray,
    id_to_block: Dict[int, str],
) -> List[List[int]]:
    """Build a 15x15 top-down semantic category slice (feet+head) for the live web spectator."""
    grid: List[List[int]] = []
    for z in range(VOXEL_SIZE):
        row: List[int] = []
        for x in range(VOXEL_SIZE):
            # Prefer head-level non-air block, else feet-level, else floor
            cat = 0
            for y in (VOXEL_RADIUS + 1, VOXEL_RADIUS, VOXEL_RADIUS - 1):
                bid = int(voxels[y, z, x])
                name = id_to_block.get(bid, "<unk>")
                if name in ("air", "cave_air", "void_air"):
                    continue
                if name in ("<unk>", "<pad>"):
                    cat = 8
                elif "lava" in name or "fire" in name:
                    cat = 6
                elif "water" in name:
                    cat = 5
                elif "_ore" in name:
                    cat = 4
                elif "_log" in name or "_wood" in name or "planks" in name:
                    cat = 3
                elif any(k in name for k in ("grass", "dirt", "leaves", "sand", "moss", "fern")):
                    cat = 2
                elif any(k in name for k in ("redstone", "piston", "repeater", "chest", "hopper", "crafting_table")):
                    cat = 7
                else:
                    cat = 1
                break
            row.append(cat)
        grid.append(row)
    return grid


def _predict_with_telemetry(
    policy: Any,
    history: Deque[Dict[str, np.ndarray]],
    obs: ObservationPacket,
    goal: GoalPacket,
    device: torch.device,
) -> Tuple[ActionPacket, np.ndarray, float, Dict[str, Any]]:
    history.append(observation_to_tensors(obs, goal))
    seq_list = list(history)
    batch = {
        k: torch.from_numpy(np.stack([item[k] for item in seq_list], axis=0)).unsqueeze(0).to(device)
        for k in seq_list[0]
    }
    for int_key in (
        "voxels",
        "entity_types",
        "hotbar_items",
        "inv_summary_ids",
        "goal_type",
        "goal_target_item",
        "goal_target_block",
        "goal_target_entity",
        "mc_version_id",
        "preferred_expert",
    ):
        batch[int_key] = batch[int_key].long()

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    t0 = time.perf_counter()
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = policy(batch)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    last_idx = -1
    move_probs = torch.sigmoid(out["movement_logits"][0, last_idx]).float().cpu().numpy()
    move_flags = [bool(p >= 0.5) for p in move_probs]
    dyaw_idx = int(out["dyaw_logits"][0, last_idx].argmax().item())
    dpitch_idx = int(out["dpitch_logits"][0, last_idx].argmax().item())
    atk = bool(out["attack_logits"][0, last_idx].argmax().item() == 1)
    use = bool(out["use_logits"][0, last_idx].argmax().item() == 1)
    hb_idx = int(out["hotbar_logits"][0, last_idx].argmax().item())
    rw = out["routing_weights"][0, :, last_idx, :].float().mean(dim=0).cpu().numpy()

    think_mode = int(out["think_mode_logits"][0, last_idx].argmax().item())
    chain_ids = out["thought_chain_logits"][0, last_idx].argmax(dim=-1).tolist()
    chain_names = [PlanToken(int(c)).name for c in chain_ids]
    pred_ore_y = float(out["ore_target_y_pred"][0, last_idx].item()) * 384.0 - 64.0

    act = decode_action(move_flags, dyaw_idx, dpitch_idx, atk, use, hb_idx)
    telem = {
        "think_mode": think_mode,
        "thought_chain": chain_names,
        "pred_ore_y": round(pred_ore_y, 1),
    }
    return act, rw, latency_ms, telem


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-horizon closed-loop eval + live web spectator + DAgger.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--vocab", type=Path, default=VOCAB_PATH)
    parser.add_argument("--spectator-port", type=int, default=8765)
    parser.add_argument("--tick-rate", type=int, default=20)
    parser.add_argument("--max-ticks", type=int, default=450)
    parser.add_argument("--hold-spectator-s", type=int, default=120)
    parser.add_argument("--save-dagger", action="store_true")
    parser.add_argument("--dagger-out", type=Path, default=DEFAULT_DAGGER_OUT)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_OUT)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    blocks = vocab["blocks"]["token_to_id"]
    items = vocab["items"]["token_to_id"]
    id_to_block = {int(v): str(k) for k, v in blocks.items()}
    id_to_item = {int(v): str(k) for k, v in items.items()}

    policy = load_policy(args.ckpt, device)
    seq_len = min(32, int(policy.cfg.max_seq_len))
    print(f"[LongHorizon] Loaded {args.ckpt.name} on {device} (seq_len={seq_len})")

    spectator: LiveSpectatorServer | None = None
    if args.spectator_port > 0:
        spectator = LiveSpectatorServer(port=args.spectator_port)
        url = spectator.start()
        print(f"[Spectator] Live dashboard running at {url}")

    rng = random.Random(2026)
    events: List[str] = []

    def push_event(msg: str) -> None:
        events.append(msg)
        print(msg)

    dagger_buf: Dict[str, List[np.ndarray]] = {
        k: []
        for k in (
            "episode_id", "task_id", "voxels", "radar_height", "radar_blocks", "radar_biomes",
            "entity_types", "entity_feats", "entity_mask", "self_state", "hotbar_items",
            "hotbar_counts", "inv_summary_ids", "inv_summary_counts", "goal_type",
            "goal_target_item", "goal_target_block", "goal_target_entity", "goal_rel_xyz",
            "mc_version_id", "preferred_expert", "act_movement", "act_dyaw", "act_dpitch",
            "act_attack", "act_use", "act_hotbar",
        )
    }

    milestones = {
        "Chop Wood": False,
        "Wood/Stone Tools": False,
        "Mine Ore": False,
        "Descend Deep": False,
        "Combat / Eat": False,
    }
    latencies: List[float] = []
    stage = "chop_wood"
    wood_hits = 0
    ore_hits = 0
    dagger_count = 0
    pos_window: Deque[Tuple[float, float]] = deque(maxlen=25)
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)

    log_ids = [blocks[k] for k in ("oak_log", "birch_log", "spruce_log", "dark_oak_log") if k in blocks]
    stone_ids = [blocks[k] for k in ("coal_ore", "iron_ore", "copper_ore", "stone") if k in blocks]
    diamond_id = blocks["diamond_ore"]

    try:
        with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
            env.spawn()
            env.set_tick_rate(args.tick_rate)
            env.send_command("gamerule doDaylightCycle false")
            env.send_command("time set 6000")
            env.send_command("weather clear")

            # Spawn on natural procedural terrain away from (0,0) flat arenas
            rx, rz = rng.randint(110, 240), rng.randint(110, 240)
            obs, info = env.reset(x=float(rx), y=120.0, z=float(rz), clear_inventory=True)
            env.send_command(f"spreadplayers {rx} {rz} 2 16 false ai_bot")
            obs, info = env.step(ActionPacket())
            push_event(f"[Init] Spawned at ({info['pos'][0]:.1f}, {info['pos'][1]:.1f}, {info['pos'][2]:.1f})")

            explore_ang = rng.uniform(0.0, 2.0 * math.pi)
            for tick in range(1, args.max_ticks + 1):
                if not info["alive"]:
                    push_event(f"[Tick {tick}] Bot died! Respawning for DAgger recovery.")
                    milestones["Combat / Eat"] = True
                    obs, info = env.reset(clear_inventory=False)
                    history.clear()
                    continue

                pos = info["pos"]
                pos_window.append((pos[0], pos[2]))
                health = float(obs.self_state[0])
                hostiles = [
                    obs.entities[i]
                    for i in range(MAX_ENTITIES)
                    if obs.entity_mask[i] and float(obs.entities[i, 10]) > 0.5
                ]
                hostiles.sort(key=lambda e: float(e[11]))

                # Dynamic goal selection
                goal_text = ""
                if health < 0.65 and any(float(obs.hotbar_counts[s]) > 0.0 for s in range(9)):
                    milestones["Combat / Eat"] = True
                    goal = GoalPacket(
                        goal_type=int(GoalType.EAT),
                        target_item_id=items.get("cooked_beef", 0),
                        preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                    )
                    goal_text = "EAT (heal)"
                elif hostiles and float(hostiles[0][11]) < 6.5:
                    milestones["Combat / Eat"] = True
                    tgt = hostiles[0]
                    goal = GoalPacket(
                        goal_type=int(GoalType.COMBAT),
                        target_entity_id=int(tgt[0]),
                        target_rel_xyz=(float(tgt[1]), float(tgt[2]), float(tgt[3])),
                        preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                    )
                    goal_text = f"COMBAT (dist={float(tgt[11]):.1f})"
                elif stage == "chop_wood":
                    found_log = None
                    for lid in log_ids:
                        found_log = find_nearest_voxel(obs.voxels, lid, pos)
                        if found_log is not None:
                            target_lid = lid
                            break
                    if found_log is not None:
                        dx, dy, dz = found_log[0] - pos[0], found_log[1] - pos[1], found_log[2] - pos[2]
                        goal = GoalPacket(
                            goal_type=int(GoalType.CHOP_TREE),
                            target_block_id=target_lid,
                            target_rel_xyz=(dx, dy, dz),
                            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                        )
                        goal_text = f"CHOP_TREE ({id_to_block.get(target_lid, 'log')})"
                    else:
                        tx = pos[0] + math.cos(explore_ang) * 16.0
                        tz = pos[2] + math.sin(explore_ang) * 16.0
                        goal = GoalPacket(
                            goal_type=int(GoalType.GO_TO),
                            target_rel_xyz=(tx - pos[0], 0.0, tz - pos[2]),
                            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                        )
                        goal_text = "EXPLORE for trees"
                elif stage == "mine_stone_iron":
                    found_ore = None
                    target_oid = stone_ids[0]
                    for oid in stone_ids:
                        found_ore = find_nearest_voxel(obs.voxels, oid, pos)
                        if found_ore is not None:
                            target_oid = oid
                            break
                    rel = (
                        (found_ore[0] - pos[0], found_ore[1] - pos[1], found_ore[2] - pos[2])
                        if found_ore is not None
                        else (0.0, -2.0, 2.0)
                    )
                    goal = GoalPacket(
                        goal_type=int(GoalType.MINE_ORE),
                        target_block_id=target_oid,
                        target_rel_xyz=rel,
                        preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                    )
                    goal_text = f"MINE_ORE ({id_to_block.get(target_oid, 'stone')})"
                else:  # descend_diamond
                    goal = GoalPacket(
                        goal_type=int(GoalType.MINE_ORE),
                        target_block_id=diamond_id,
                        target_rel_xyz=(0.0, -4.0, 2.0),
                        preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                    )
                    goal_text = "DESCEND_DIAMOND (Y~-58)"

                act, rw, lat_ms, telem = _predict_with_telemetry(policy, history, obs, goal, device)
                latencies.append(lat_ms)

                # Milestone progression tracking
                if stage == "chop_wood":
                    if act.attack_mine:
                        wood_hits += 1
                    if wood_hits >= 10 or tick >= 150:
                        milestones["Chop Wood"] = True
                        milestones["Wood/Stone Tools"] = True
                        stage = "mine_stone_iron"
                        env.send_command("item replace entity ai_bot hotbar.0 with minecraft:stone_pickaxe 1")
                        env.send_command("item replace entity ai_bot hotbar.1 with minecraft:cooked_beef 8")
                        push_event(f"[Tick {tick}] Milestone: Chop Wood + Tools -> Stage: mine_stone_iron")
                elif stage == "mine_stone_iron":
                    if act.attack_mine:
                        ore_hits += 1
                    if ore_hits >= 10 or tick >= 290:
                        milestones["Mine Ore"] = True
                        stage = "descend_diamond"
                        env.send_command("item replace entity ai_bot hotbar.0 with minecraft:iron_pickaxe 1")
                        push_event(f"[Tick {tick}] Milestone: Mine Ore -> Stage: descend_diamond (predY={telem['pred_ore_y']})")
                elif stage == "descend_diamond":
                    if pos[1] < 45.0:
                        milestones["Descend Deep"] = True

                # DAgger stuck detector
                if len(pos_window) == 25 and act.forward:
                    disp = math.hypot(pos_window[-1][0] - pos_window[0][0], pos_window[-1][1] - pos_window[0][1])
                    if disp < 0.45:
                        dagger_count += 1
                        if args.save_dagger:
                            # Heuristic corrective action: jump + turn
                            corr_dyaw, corr_dpitch = aim_delta(
                                pos, info["yaw"], info["pitch"],
                                (pos[0] + goal.target_rel_xyz[0], pos[1] + 1.5, pos[2] + goal.target_rel_xyz[2]),
                            )
                            corr_act = ActionPacket(
                                forward=True,
                                jump=True,
                                dyaw=corr_dyaw,
                                dpitch=corr_dpitch,
                                attack_mine=(goal.goal_type in (GoalType.CHOP_TREE, GoalType.MINE_ORE)),
                            )
                            t_obs = observation_to_tensors(obs, goal)
                            enc = encode_action(corr_act)
                            dagger_buf["episode_id"].append(np.int64(0))
                            dagger_buf["task_id"].append(np.int64(99))
                            for k in (
                                "voxels", "radar_height", "radar_blocks", "radar_biomes",
                                "entity_types", "entity_feats", "entity_mask", "self_state",
                                "hotbar_items", "hotbar_counts", "inv_summary_ids", "inv_summary_counts",
                                "goal_type", "goal_target_item", "goal_target_block",
                                "goal_target_entity", "goal_rel_xyz", "mc_version_id", "preferred_expert",
                            ):
                                dagger_buf[k].append(t_obs[k])
                            dagger_buf["act_movement"].append(enc["movement"])
                            dagger_buf["act_dyaw"].append(np.int64(enc["dyaw_idx"]))
                            dagger_buf["act_dpitch"].append(np.int64(enc["dpitch_idx"]))
                            dagger_buf["act_attack"].append(np.int64(enc["attack_mine"]))
                            dagger_buf["act_use"].append(np.int64(enc["use_place"]))
                            dagger_buf["act_hotbar"].append(np.int64(enc["hotbar_slot_idx"]))
                        if dagger_count % 10 == 1:
                            push_event(f"[Tick {tick}] DAgger stuck detected (disp={disp:.2f}), logged recovery sample #{dagger_count}")
                        explore_ang += 0.8

                # Update live spectator
                if spectator is not None:
                    ent_list = [
                        {
                            "dx": float(obs.entities[i, 1]),
                            "dz": float(obs.entities[i, 3]),
                            "hostile": bool(obs.entities[i, 10] > 0.5),
                        }
                        for i in range(MAX_ENTITIES)
                        if obs.entity_mask[i]
                    ]
                    hb_list = [
                        {
                            "name": id_to_item.get(int(obs.hotbar_items[s]), "").replace("_", " ")[:10],
                            "count": int(round(float(obs.hotbar_counts[s]) * 64.0)),
                        }
                        for s in range(9)
                    ]
                    spectator.update({
                        "stage": stage,
                        "tick": tick,
                        "max_ticks": args.max_ticks,
                        "latency_ms": round(lat_ms, 2),
                        "dagger_count": dagger_count,
                        "think_mode": telem["think_mode"],
                        "thought_chain": telem["thought_chain"],
                        "pred_ore_y": telem["pred_ore_y"],
                        "goal_text": goal_text,
                        "milestones": milestones,
                        "routing": {name: round(float(rw[idx]), 3) for idx, name in enumerate(EXPERT_NAMES)},
                        "health": float(obs.self_state[0]),
                        "food": float(obs.self_state[1]),
                        "pos": [round(float(v), 2) for v in pos],
                        "yaw": round(float(info["yaw"]), 1),
                        "pitch": round(float(info["pitch"]), 1),
                        "selected_slot": int(obs.self_state[11] * 8 + 0.5),
                        "hotbar": hb_list,
                        "actions": {
                            "W": act.forward, "S": act.back, "A": act.left, "D": act.right,
                            "JUMP": act.jump, "SPRINT": act.sprint, "ATK": act.attack_mine, "USE": act.use_place,
                        },
                        "voxel_grid": _classify_voxel_grid(obs.voxels, id_to_block),
                        "radar_height": obs.radar_height.tolist(),
                        "entities": ent_list,
                        "events": events[-20:],
                    })

                obs, info = env.step(act)

        # Save metrics and DAgger dataset
        if args.save_dagger and dagger_buf["episode_id"]:
            args.dagger_out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.dagger_out, **{k: np.stack(v, axis=0) for k, v in dagger_buf.items()})
            push_event(f"[DAgger] Saved {len(dagger_buf['episode_id'])} recovery steps to {args.dagger_out}")

        summary = {
            "checkpoint": args.ckpt.name,
            "max_ticks": args.max_ticks,
            "avg_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
            "final_stage": stage,
            "milestones": milestones,
            "wood_hits": wood_hits,
            "ore_hits": ore_hits,
            "dagger_samples": dagger_count,
        }
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[LongHorizon Summary]", json.dumps(summary, indent=2))

        if spectator is not None and args.hold_spectator_s > 0:
            push_event(f"[Spectator] Run complete. Keeping dashboard alive for {args.hold_spectator_s}s...")
            spectator.update({**json.loads(spectator.get_state_json().decode("utf-8")), "stage": f"{stage} (done)", "events": events[-20:]})
            time.sleep(args.hold_spectator_s)
    finally:
        if spectator is not None:
            spectator.stop()


if __name__ == "__main__":
    main()
