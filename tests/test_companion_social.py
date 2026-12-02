"""Unit tests for Human-AI Companion pure-autonomous mode, safety guard, and command channel."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from mc_ai.runtime.companion_agent import SocialReactionController
from mc_ai.runtime.live_spectator import LiveSpectatorServer
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    ENTITY_FEAT_DIM,
    GoalType,
    HOTBAR_SIZE,
    MAX_ENTITIES,
    MAX_INV_SUMMARY,
    ObservationPacket,
    RADAR_SIZE,
    SELF_STATE_DIM,
    VOXEL_SIZE,
)

VOCAB_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "vocab_1_21_1.json"


def _make_obs(entities: list[tuple[int, float, float, float, float, float]] | None = None) -> ObservationPacket:
    ent_arr = np.zeros((MAX_ENTITIES, ENTITY_FEAT_DIM), dtype=np.float32)
    ent_mask = np.zeros((MAX_ENTITIES,), dtype=bool)
    if entities:
        for idx, (eid, dx, dy, dz, hostile, dist) in enumerate(entities[:MAX_ENTITIES]):
            ent_arr[idx, 0] = float(eid)
            ent_arr[idx, 1] = float(dx)
            ent_arr[idx, 2] = float(dy)
            ent_arr[idx, 3] = float(dz)
            ent_arr[idx, 10] = float(hostile)
            ent_arr[idx, 11] = float(dist)
            ent_mask[idx] = True

    return ObservationPacket(
        tick=1,
        voxels=np.zeros((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), dtype=np.int32),
        radar_height=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.float32),
        radar_blocks=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
        radar_biomes=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
        entities=ent_arr,
        entity_mask=ent_mask,
        self_state=np.ones((SELF_STATE_DIM,), dtype=np.float32),
        hotbar_items=np.zeros((HOTBAR_SIZE,), dtype=np.int32),
        hotbar_counts=np.zeros((HOTBAR_SIZE,), dtype=np.float32),
        inv_summary_ids=np.zeros((MAX_INV_SUMMARY,), dtype=np.int32),
        inv_summary_counts=np.zeros((MAX_INV_SUMMARY,), dtype=np.float32),
    )


class TestCompanionSocial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        cls.player_id = int(cls.vocab["entities"]["token_to_id"]["player"])
        cls.zombie_id = int(cls.vocab["entities"]["token_to_id"]["zombie"])

    def test_autonomous_mode_has_no_social_interruption(self) -> None:
        ctrl = SocialReactionController(self.vocab)
        # Even when a Survival player is nearby, auto mode does not interrupt decisions or spam chat
        obs = _make_obs([(self.player_id, 0.0, 0.0, 4.0, 0.0, 4.0)])
        info = {"pos": (0.0, 64.0, 0.0), "yaw": 0.0, "pitch": 0.0}
        dec = ctrl.step(obs, info, tick=50)
        self.assertEqual(dec.social_state, "survival_player_near")
        self.assertEqual(dec.chat_commands, [])
        self.assertIsNone(dec.override_action)

    def test_hostile_triggers_protecting(self) -> None:
        ctrl = SocialReactionController(self.vocab)
        obs = _make_obs([(self.zombie_id, 2.0, 0.0, 3.0, 1.0, 3.6)])
        info = {"pos": (0.0, 64.0, 0.0), "yaw": 0.0, "pitch": 0.0}
        dec = ctrl.step(obs, info, tick=10)
        self.assertEqual(dec.social_state, "protecting")
        self.assertEqual(dec.goal.goal_type, int(GoalType.COMBAT))

    def test_anti_friendly_fire_guard(self) -> None:
        ctrl = SocialReactionController(self.vocab)
        obs = _make_obs([(self.player_id, 0.0, 0.0, 2.5, 0.0, 2.5)])
        raw_atk = ActionPacket(forward=True, attack_mine=True)

        safe_act = ctrl.apply_safety_guard(raw_atk, obs, {"yaw": 0.0})
        self.assertFalse(safe_act.attack_mine)
        self.assertTrue(safe_act.forward)

        away_act = ctrl.apply_safety_guard(raw_atk, obs, {"yaw": 120.0})
        self.assertTrue(away_act.attack_mine)

    def test_command_modes_and_spectator_queue(self) -> None:
        ctrl = SocialReactionController(self.vocab)
        obs = _make_obs([])
        info = {"pos": (0.0, 64.0, 0.0), "yaw": 0.0, "pitch": 0.0}

        self.assertEqual(ctrl.set_mode("", "please mine some iron"), "mine")
        dec_mine = ctrl.step(obs, info, tick=1)
        self.assertEqual(dec_mine.goal.goal_type, int(GoalType.MINE_ORE))

        self.assertEqual(ctrl.set_mode("stay"), "stay")
        dec_stay = ctrl.step(obs, info, tick=2)
        self.assertEqual(dec_stay.social_state, "staying")
        self.assertIsNotNone(dec_stay.override_action)

        srv = LiveSpectatorServer(port=0)
        srv.push_command({"mode": "follow", "text": ""})
        cmds = srv.pop_commands()
        self.assertEqual(len(cmds), 1)
        self.assertEqual(cmds[0]["mode"], "follow")
        self.assertEqual(srv.pop_commands(), [])


if __name__ == "__main__":
    unittest.main()
