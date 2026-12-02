"""Human-AI Multiplayer Companion & Social Reaction System for minetrce."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from mc_ai.env.collect_novice_data import aim_delta, find_nearest_voxel, wrap_deg
from mc_ai.env.eval_long_horizon import _classify_voxel_grid, _predict_with_telemetry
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
    SkillExpert,
)

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"
DEFAULT_CKPT = MC_AI_ROOT / "checkpoints" / "minetrce-foundation-v1.pt"


@dataclass
class SocialDecision:
    social_state: str
    goal: GoalPacket
    goal_text: str
    override_action: Optional[ActionPacket] = None
    chat_commands: List[str] = field(default_factory=list)


class SocialReactionController:
    """Controls how minetrce reacts to human players (Creative observer filtering, greetings, gifts, protection)."""

    def __init__(self, vocab: Dict[str, Any]) -> None:
        self.blocks = vocab["blocks"]["token_to_id"]
        self.items = vocab["items"]["token_to_id"]
        self.entities = vocab["entities"]["token_to_id"]
        self.id_to_block = {int(v): str(k) for k, v in self.blocks.items()}

        self.player_id = int(self.entities.get("player", 130))
        self.item_ent_id = int(self.entities.get("item", 60))
        self.log_ids = [self.blocks[k] for k in ("oak_log", "birch_log", "spruce_log", "dark_oak_log") if k in self.blocks]
        self.ore_ids = [self.blocks[k] for k in ("diamond_ore", "iron_ore", "coal_ore", "stone") if k in self.blocks]

        self.mode: str = "auto"
        self._greeting_until_tick: int = -1
        self._last_greet_tick: int = -10_000
        self._last_gift_tick: int = -10_000
        self._explore_ang: float = 0.7

    def set_mode(self, mode: str, text: str = "") -> str:
        m = mode.strip().lower()
        t = text.strip().lower()
        if not m and t:
            if any(k in t for k in ("follow", "跟", "來")):
                m = "follow"
            elif any(k in t for k in ("chop", "tree", "wood", "砍")):
                m = "chop"
            elif any(k in t for k in ("mine", "ore", "dig", "挖")):
                m = "mine"
            elif any(k in t for k in ("build", "house", "蓋")):
                m = "build"
            elif any(k in t for k in ("stay", "stop", "wait", "停")):
                m = "stay"
            elif any(k in t for k in ("auto", "free", "自由")):
                m = "auto"
        if m in ("auto", "follow", "chop", "mine", "build", "stay"):
            self.mode = m
        return self.mode

    def _find_players_and_items(
        self, obs: ObservationPacket
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        players: List[np.ndarray] = []
        items: List[np.ndarray] = []
        hostiles: List[np.ndarray] = []
        for i in range(MAX_ENTITIES):
            if not obs.entity_mask[i]:
                continue
            row = obs.entities[i]
            eid = int(row[0])
            if eid == self.player_id:
                players.append(row)
            elif eid == self.item_ent_id:
                items.append(row)
            elif float(row[10]) > 0.5:
                hostiles.append(row)
        players.sort(key=lambda e: float(e[11]))
        items.sort(key=lambda e: float(e[11]))
        hostiles.sort(key=lambda e: float(e[11]))
        return players, items, hostiles

    def apply_safety_guard(
        self,
        action: ActionPacket,
        obs: ObservationPacket,
        info: Dict[str, Any],
    ) -> ActionPacket:
        """Prevent accidental melee/mining hits when a human player is directly in front of the bot."""
        if not action.attack_mine:
            return action
        yaw = float(info.get("yaw", 0.0))
        for i in range(MAX_ENTITIES):
            if not obs.entity_mask[i]:
                continue
            row = obs.entities[i]
            if int(row[0]) != self.player_id:
                continue
            dist = float(row[11])
            if dist <= 3.8:
                dx, dz = float(row[1]), float(row[3])
                target_yaw = math.degrees(math.atan2(-dx, dz))
                if abs(wrap_deg(target_yaw - yaw)) <= 25.0:
                    return ActionPacket(
                        forward=action.forward,
                        back=action.back,
                        left=action.left,
                        right=action.right,
                        jump=action.jump,
                        sneak=action.sneak,
                        sprint=action.sprint,
                        dyaw=action.dyaw,
                        dpitch=action.dpitch,
                        attack_mine=False,
                        use_place=action.use_place,
                        hotbar_slot=action.hotbar_slot,
                    )
        return action

    def step(self, obs: ObservationPacket, info: Dict[str, Any], tick: int) -> SocialDecision:
        pos = info["pos"]
        yaw = float(info.get("yaw", 0.0))
        pitch = float(info.get("pitch", 0.0))
        players, dropped_items, hostiles = self._find_players_and_items(obs)

        nearest_player = players[0] if players else None
        grounded_player = None
        observer_present = False
        if nearest_player is not None:
            p_dy = float(nearest_player[2])
            p_dist = float(nearest_player[11])
            if p_dy > 2.8 or p_dist > 10.0:
                observer_present = True
            elif p_dist <= 8.0 and abs(p_dy) <= 2.5:
                grounded_player = nearest_player

        # 1. Hostile protection takes priority over social idle
        if hostiles and float(hostiles[0][11]) <= 8.0:
            tgt = hostiles[0]
            goal = GoalPacket(
                goal_type=int(GoalType.COMBAT),
                target_entity_id=int(tgt[0]),
                target_rel_xyz=(float(tgt[1]), float(tgt[2]), float(tgt[3])),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            return SocialDecision("protecting", goal, f"PROTECT (dist={float(tgt[11]):.1f})")

        # 2. Grounded player encounter -> friendly eye contact + crouch greeting (throttled)
        chat_cmds: List[str] = []
        if grounded_player is not None:
            if tick <= self._greeting_until_tick:
                aim_xyz = (
                    pos[0] + float(grounded_player[1]),
                    pos[1] + float(grounded_player[2]) + 1.62,
                    pos[2] + float(grounded_player[3]),
                )
                dyaw, dpitch = aim_delta(pos, yaw, pitch, aim_xyz)
                goal = GoalPacket(
                    goal_type=int(GoalType.GO_TO),
                    target_entity_id=self.player_id,
                    target_rel_xyz=(float(grounded_player[1]), float(grounded_player[2]), float(grounded_player[3])),
                    preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                )
                return SocialDecision(
                    "greeting",
                    goal,
                    "GREETING PLAYER",
                    override_action=ActionPacket(sneak=(tick % 4) < 2, dyaw=dyaw, dpitch=dpitch),
                )
            if (tick - self._last_greet_tick) >= 300:
                self._last_greet_tick = tick
                self._greeting_until_tick = tick + 25
                chat_cmds.append("say Hi! I'm minetrce. Need help chopping, mining, or exploring?")
                aim_xyz = (
                    pos[0] + float(grounded_player[1]),
                    pos[1] + float(grounded_player[2]) + 1.62,
                    pos[2] + float(grounded_player[3]),
                )
                dyaw, dpitch = aim_delta(pos, yaw, pitch, aim_xyz)
                goal = GoalPacket(
                    goal_type=int(GoalType.GO_TO),
                    target_entity_id=self.player_id,
                    target_rel_xyz=(float(grounded_player[1]), float(grounded_player[2]), float(grounded_player[3])),
                    preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                )
                return SocialDecision(
                    "greeting",
                    goal,
                    "GREETING PLAYER",
                    override_action=ActionPacket(sneak=True, dyaw=dyaw, dpitch=dpitch),
                    chat_commands=chat_cmds,
                )

            # 3. Dropped item gift near grounded player
            if dropped_items and float(dropped_items[0][11]) <= 5.0:
                itm = dropped_items[0]
                if (tick - self._last_gift_tick) >= 200:
                    self._last_gift_tick = tick
                    chat_cmds.append("say Thanks for the item!")
                aim_xyz = (pos[0] + float(itm[1]), pos[1] + float(itm[2]) + 0.2, pos[2] + float(itm[3]))
                dyaw, dpitch = aim_delta(pos, yaw, pitch, aim_xyz)
                goal = GoalPacket(
                    goal_type=int(GoalType.GO_TO),
                    target_rel_xyz=(float(itm[1]), float(itm[2]), float(itm[3])),
                    preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                )
                return SocialDecision(
                    "picking_gift",
                    goal,
                    "PICKING GIFT ITEM",
                    override_action=ActionPacket(forward=float(itm[11]) > 0.8, dyaw=dyaw, dpitch=dpitch),
                    chat_commands=chat_cmds,
                )

        # 4. Explicit Companion Modes
        if self.mode == "stay":
            goal = GoalPacket(goal_type=int(GoalType.SURVIVE), preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL))
            return SocialDecision("staying", goal, "STAYING", override_action=ActionPacket())

        if self.mode == "follow" and nearest_player is not None:
            dx, dy, dz = float(nearest_player[1]), float(nearest_player[2]), float(nearest_player[3])
            dist = float(nearest_player[11])
            goal = GoalPacket(
                goal_type=int(GoalType.GO_TO),
                target_entity_id=self.player_id,
                target_rel_xyz=(dx, dy, dz),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            if dist <= 3.0:
                dyaw, dpitch = aim_delta(pos, yaw, pitch, (pos[0] + dx, pos[1] + dy + 1.5, pos[2] + dz))
                return SocialDecision("following", goal, f"FOLLOW (close {dist:.1f}m)", override_action=ActionPacket(dyaw=dyaw, dpitch=dpitch))
            return SocialDecision("following", goal, f"FOLLOW (dist={dist:.1f}m)")

        if self.mode == "chop":
            for lid in self.log_ids:
                hit = find_nearest_voxel(obs.voxels, lid, pos)
                if hit is not None:
                    goal = GoalPacket(
                        goal_type=int(GoalType.CHOP_TREE),
                        target_block_id=lid,
                        target_rel_xyz=(hit[0] - pos[0], hit[1] - pos[1], hit[2] - pos[2]),
                        preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                    )
                    return SocialDecision("commanded", goal, f"CHOP ({self.id_to_block.get(lid, 'log')})")
            goal = GoalPacket(
                goal_type=int(GoalType.GO_TO),
                target_rel_xyz=(math.cos(self._explore_ang) * 14.0, 0.0, math.sin(self._explore_ang) * 14.0),
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            return SocialDecision("commanded", goal, "CHOP (searching trees)")

        if self.mode == "mine":
            oid = self.ore_ids[-1]
            rel = (0.0, -2.0, 2.0)
            for candidate in self.ore_ids:
                hit = find_nearest_voxel(obs.voxels, candidate, pos)
                if hit is not None:
                    oid = candidate
                    rel = (hit[0] - pos[0], hit[1] - pos[1], hit[2] - pos[2])
                    break
            goal = GoalPacket(
                goal_type=int(GoalType.MINE_ORE),
                target_block_id=oid,
                target_rel_xyz=rel,
                preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
            )
            return SocialDecision("commanded", goal, f"MINE ({self.id_to_block.get(oid, 'stone')})")

        if self.mode == "build":
            cobble_id = self.blocks.get("cobblestone", 1)
            goal = GoalPacket(
                goal_type=int(GoalType.BUILD_BLUEPRINT),
                target_block_id=cobble_id,
                target_item_id=self.items.get("cobblestone", 1),
                target_rel_xyz=(0.0, 0.0, 2.0),
                preferred_expert=int(SkillExpert.BUILDING),
            )
            return SocialDecision("commanded", goal, "BUILD (blueprint)")

        # 5. Autonomous default (creative/distant observers are cleanly ignored!)
        social_state = "observer_ignored" if observer_present else "autonomous"
        for lid in self.log_ids:
            hit = find_nearest_voxel(obs.voxels, lid, pos)
            if hit is not None:
                goal = GoalPacket(
                    goal_type=int(GoalType.CHOP_TREE),
                    target_block_id=lid,
                    target_rel_xyz=(hit[0] - pos[0], hit[1] - pos[1], hit[2] - pos[2]),
                    preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
                )
                return SocialDecision(social_state, goal, f"AUTO: CHOP ({self.id_to_block.get(lid, 'log')})")

        goal = GoalPacket(
            goal_type=int(GoalType.GO_TO),
            target_rel_xyz=(math.cos(self._explore_ang) * 16.0, 0.0, math.sin(self._explore_ang) * 16.0),
            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
        )
        return SocialDecision(social_state, goal, "AUTO: EXPLORE")


def run_companion_session(
    ckpt_path: Path,
    vocab_path: Path,
    spectator_port: int = 8765,
    tick_rate: int = 20,
    max_ticks: int = 0,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    id_to_block = {int(v): str(k) for k, v in vocab["blocks"]["token_to_id"].items()}
    id_to_item = {int(v): str(k) for k, v in vocab["items"]["token_to_id"].items()}

    policy = load_policy(ckpt_path, device)
    seq_len = min(32, int(policy.cfg.max_seq_len))
    social = SocialReactionController(vocab)

    spectator: LiveSpectatorServer | None = None
    if spectator_port > 0:
        spectator = LiveSpectatorServer(port=spectator_port)
        url = spectator.start()
        print(f"[Companion] Live Web Spectator: {url}")

    events: List[str] = []

    def log_event(msg: str) -> None:
        events.append(msg)
        print(msg)

    rng = random.Random(2026)
    history: Deque[Dict[str, np.ndarray]] = deque(maxlen=seq_len)

    try:
        with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
            env.spawn()
            env.set_tick_rate(tick_rate)
            env.send_command("gamerule doDaylightCycle false")
            env.send_command("time set 6000")
            env.send_command("weather clear")

            rx, rz = rng.randint(110, 220), rng.randint(110, 220)
            obs, info = env.reset(x=float(rx), y=120.0, z=float(rz), clear_inventory=True)
            env.send_command(f"spreadplayers {rx} {rz} 2 16 false ai_bot")
            obs, info = env.step(ActionPacket())

            log_event(
                f"[Companion] Ready! Join MC 1.21.1 -> 127.0.0.1:25565 "
                f"(bot at {info['pos'][0]:.1f}, {info['pos'][1]:.1f}, {info['pos'][2]:.1f})"
            )

            tick = 0
            while max_ticks <= 0 or tick < max_ticks:
                tick += 1
                if not info["alive"]:
                    log_event(f"[Tick {tick}] Bot died, respawning...")
                    obs, info = env.reset(clear_inventory=False)
                    history.clear()
                    continue

                if spectator is not None:
                    for cmd in spectator.pop_commands():
                        new_mode = social.set_mode(str(cmd.get("mode", "")), str(cmd.get("text", "")))
                        log_event(f"[Tick {tick}] Command -> mode={new_mode}")

                decision = social.step(obs, info, tick)
                for c in decision.chat_commands:
                    env.send_command(c)
                    log_event(f"[Tick {tick}] Chat: {c}")

                if decision.override_action is not None:
                    act = decision.override_action
                    rw = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                    lat_ms = 0.0
                    telem = {"think_mode": 0, "thought_chain": ["NO_THINK"] * 4, "pred_ore_y": 0.0}
                else:
                    act, rw, lat_ms, telem = _predict_with_telemetry(policy, history, obs, decision.goal, device)

                act = social.apply_safety_guard(act, obs, info)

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
                        "stage": f"companion:{social.mode}",
                        "social_state": decision.social_state,
                        "tick": tick,
                        "max_ticks": max_ticks if max_ticks > 0 else "LIVE",
                        "latency_ms": round(lat_ms, 2),
                        "dagger_count": 0,
                        "think_mode": telem["think_mode"],
                        "thought_chain": telem["thought_chain"],
                        "pred_ore_y": telem["pred_ore_y"],
                        "goal_text": decision.goal_text,
                        "milestones": {"Mode": True, f"Social: {decision.social_state}": True},
                        "routing": {name: round(float(rw[idx]), 3) for idx, name in enumerate(EXPERT_NAMES)},
                        "health": float(obs.self_state[0]),
                        "food": float(obs.self_state[1]),
                        "pos": [round(float(v), 2) for v in info["pos"]],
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
    finally:
        if spectator is not None:
            spectator.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Human-AI Multiplayer Companion session.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--vocab", type=Path, default=VOCAB_PATH)
    parser.add_argument("--spectator-port", type=int, default=8765)
    parser.add_argument("--tick-rate", type=int, default=20)
    parser.add_argument("--max-ticks", type=int, default=0, help="0 = run continuously until Ctrl+C")
    args = parser.parse_args()
    run_companion_session(
        ckpt_path=args.ckpt,
        vocab_path=args.vocab,
        spectator_port=args.spectator_port,
        tick_rate=args.tick_rate,
        max_ticks=args.max_ticks,
    )


if __name__ == "__main__":
    main()
