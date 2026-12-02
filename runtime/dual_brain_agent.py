"""Model-Sovereign Dual-Brain Runtime: passive throttled background alerts + System 1/2 orchestration."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from mc_ai.models.mc_moe_policy import MCSkillMoEPolicy
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    GoalPacket,
    GoalType,
    MAX_ENTITIES,
    ObservationPacket,
    SkillExpert,
    VOXEL_RADIUS,
    VOXEL_SIZE,
    decode_action,
    observation_to_tensors,
)


@dataclass
class AlertConfig:
    hostile_radius: float = 10.0
    cooldown_ticks: int = 40  # Never spam alerts every tick
    low_food_threshold: float = 0.35  # <= 7/20 hunger


class BackgroundAlertThrottler:
    """Passively monitors observations and emits non-spamming background alerts without forcing interrupts."""

    def __init__(self, air_id: int, entity_id_to_name: Dict[int, str], cfg: Optional[AlertConfig] = None) -> None:
        self.air_id = int(air_id)
        self.entity_id_to_name = entity_id_to_name
        self.cfg = cfg or AlertConfig()
        self._last_sent_tick: Dict[str, int] = {}
        self._prev_health: Optional[float] = None

    def _is_line_blocked(self, voxels: np.ndarray, dx: float, dy: float, dz: float) -> bool:
        """Simple voxel ray march from player eye to entity to tell if it's behind a wall."""
        steps = max(2, int(max(abs(dx), abs(dy), abs(dz)) * 2))
        for s in range(1, steps):
            frac = s / float(steps)
            vx = int(round(dx * frac)) + VOXEL_RADIUS
            vy = int(round((dy + 0.8) * frac)) + VOXEL_RADIUS + 1
            vz = int(round(dz * frac)) + VOXEL_RADIUS
            if 0 <= vx < VOXEL_SIZE and 0 <= vy < VOXEL_SIZE and 0 <= vz < VOXEL_SIZE:
                blk = int(voxels[vy, vz, vx])
                if blk not in (0, self.air_id):
                    return True
        return False

    def poll(self, obs: ObservationPacket) -> List[str]:
        """Return throttled alert strings for this tick (empty if nothing new or in cooldown)."""
        tick = int(obs.tick)
        raw_alerts: List[Tuple[str, str]] = []

        health = float(obs.self_state[0])
        food = float(obs.self_state[1])
        in_lava = float(obs.self_state[6]) > 0.5

        if in_lava:
            raw_alerts.append(("lava", "接觸岩漿/火焰"))
        if self._prev_health is not None and (self._prev_health - health) >= 0.08:
            raw_alerts.append(("hp_drop", f"血量下降 {(self._prev_health - health) * 20:.1f} 點"))
        self._prev_health = health

        if food <= self.cfg.low_food_threshold:
            raw_alerts.append(("low_food", f"飢餓值偏低 ({int(round(food * 20))}/20)"))

        for i in range(MAX_ENTITIES):
            if not obs.entity_mask[i]:
                continue
            is_hostile = float(obs.entities[i, 10]) > 0.5
            dist = float(obs.entities[i, 11])
            if is_hostile and dist <= self.cfg.hostile_radius:
                etype = int(obs.entities[i, 0])
                ename = self.entity_id_to_name.get(etype, f"hostile_{etype}")
                blocked = self._is_line_blocked(
                    obs.voxels,
                    float(obs.entities[i, 1]),
                    float(obs.entities[i, 2]),
                    float(obs.entities[i, 3]),
                )
                status = "視線已被方塊阻擋/牆後" if blocked else "無遮擋威脅！"
                key = f"mob_{ename}_{'blk' if blocked else 'open'}"
                raw_alerts.append((key, f"{ename} 距離 {dist:.1f} 格 ({status})"))

        emitted: List[str] = []
        for key, text in raw_alerts:
            last_t = self._last_sent_tick.get(key, -10_000)
            if (tick - last_t) >= self.cfg.cooldown_ticks:
                self._last_sent_tick[key] = tick
                emitted.append(text)
        return emitted


def parse_commander_response(
    raw_text: str,
    block_vocab: Dict[str, int],
    item_vocab: Dict[str, int],
    entity_vocab: Dict[str, int],
    fallback_goal: Optional[GoalPacket] = None,
) -> Tuple[str, str, GoalPacket]:
    """Parse System 2 LLM output (`<think>...</think>` + JSON) into (mode, thought, GoalPacket)."""
    thought = ""
    think_match = re.search(r"<think>(.*?)</think>", raw_text, flags=re.DOTALL)
    if think_match:
        thought = think_match.group(1).strip()

    json_match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not json_match:
        return "reflex", thought, fallback_goal or GoalPacket()

    try:
        payload = json.loads(json_match.group(0))
    except json.JSONDecodeError:
        return "reflex", thought, fallback_goal or GoalPacket()

    mode = str(payload.get("mode", "think" if thought else "reflex"))
    g_raw = payload.get("goal", payload)
    g = GoalPacket(
        goal_type=int(g_raw.get("goal_type", int(GoalType.SURVIVE))),
        target_block_id=int(g_raw.get("target_block_id", block_vocab.get(str(g_raw.get("target_block", "")), 0))),
        target_item_id=int(g_raw.get("target_item_id", item_vocab.get(str(g_raw.get("target_item", "")), 0))),
        target_entity_id=int(g_raw.get("target_entity_id", entity_vocab.get(str(g_raw.get("target_entity", "")), 0))),
        target_rel_xyz=tuple(float(v) for v in g_raw.get("target_rel_xyz", (0.0, 0.0, 0.0)))[:3],  # type: ignore[arg-type]
        mc_version_id=int(g_raw.get("mc_version_id", 0)),
        preferred_expert=int(g_raw.get("preferred_expert", -1)),
    )
    return mode, thought, g


class DualBrainOrchestrator:
    """Connects System 1 (Native Skill-MoE) and System 2 (Commander LLM) with model-sovereign switching."""

    def __init__(
        self,
        policy: MCSkillMoEPolicy,
        vocab: Dict[str, Any],
        device: torch.device,
        commander_fn: Optional[Callable[[str], str]] = None,
        seq_len: int = 16,
    ) -> None:
        self.policy = policy.eval()
        self.device = device
        self.commander_fn = commander_fn
        self.seq_len = seq_len

        self.block_vocab = vocab["blocks"]["token_to_id"]
        self.item_vocab = vocab["items"]["token_to_id"]
        self.entity_vocab = vocab["entities"]["token_to_id"]
        ent_id_to_tok = {i: tok for i, tok in enumerate(vocab["entities"]["id_to_token"])}
        self.throttler = BackgroundAlertThrottler(self.block_vocab.get("air", 0), ent_id_to_tok)

        self.current_goal = GoalPacket(
            goal_type=int(GoalType.SURVIVE),
            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
        )
        self.current_mode = "reflex"
        self.last_thought = ""
        self._history: List[Dict[str, np.ndarray]] = []

    def handle_user_or_alerts(self, player_request: str, obs: ObservationPacket) -> Tuple[str, str, GoalPacket]:
        """Consult System 2 Commander only when player gives a command or throttled alerts appear."""
        alerts = self.throttler.poll(obs)
        if not player_request and not alerts:
            return self.current_mode, self.last_thought, self.current_goal
        if self.commander_fn is None:
            return self.current_mode, self.last_thought, self.current_goal

        hp_pct = int(round(float(obs.self_state[0]) * 100))
        prompt = f"目標：{player_request or '維持當前任務'}。背景提醒(alerts)：{alerts}，自身血量={hp_pct}%。"
        raw_reply = self.commander_fn(prompt)
        mode, thought, new_goal = parse_commander_response(
            raw_reply, self.block_vocab, self.item_vocab, self.entity_vocab, fallback_goal=self.current_goal
        )
        self.current_mode = mode
        self.last_thought = thought
        self.current_goal = new_goal
        return mode, thought, new_goal

    def act(self, obs: ObservationPacket, player_request: str = "") -> ActionPacket:
        """Run one tick: passively check throttled alerts, then run System 1 native Skill-MoE policy."""
        self.handle_user_or_alerts(player_request, obs)
        self._history.append(observation_to_tensors(obs, self.current_goal))
        if len(self._history) > self.seq_len:
            self._history = self._history[-self.seq_len :]

        batch = {
            k: torch.from_numpy(np.stack([item[k] for item in self._history], axis=0)).unsqueeze(0).to(self.device)
            for k in self._history[0]
        }
        for int_key in (
            "voxels", "radar_blocks", "radar_biomes", "entity_types",
            "hotbar_items", "inv_summary_ids", "goal_type",
            "goal_target_item", "goal_target_block", "goal_target_entity",
            "mc_version_id", "preferred_expert",
        ):
            if int_key in batch:
                batch[int_key] = batch[int_key].long()

        with torch.no_grad():
            out = self.policy(batch)

        move_probs = torch.sigmoid(out["movement_logits"][0, -1]).cpu().numpy()
        return decode_action(
            movement_flags=[bool(p >= 0.5) for p in move_probs],
            dyaw_idx=int(out["dyaw_logits"][0, -1].argmax().item()),
            dpitch_idx=int(out["dpitch_logits"][0, -1].argmax().item()),
            attack_mine=bool(out["attack_logits"][0, -1].argmax().item() == 1),
            use_place=bool(out["use_logits"][0, -1].argmax().item() == 1),
            hotbar_slot_idx=int(out["hotbar_logits"][0, -1].argmax().item()),
        )
