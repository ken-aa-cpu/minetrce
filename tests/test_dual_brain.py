"""Unit tests for Model-Sovereign Dual-Brain Runtime and Adaptive CoT dataset."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import torch

from mc_ai.models.mc_moe_policy import MCPolicyConfig, MCSkillMoEPolicy
from mc_ai.runtime.dual_brain_agent import (
    AlertConfig,
    BackgroundAlertThrottler,
    DualBrainOrchestrator,
    parse_commander_response,
)
from mc_ai.spec.observation_action_spec import (
    ENTITY_FEAT_DIM,
    GoalType,
    HOTBAR_SIZE,
    MAX_ENTITIES,
    ObservationPacket,
    SELF_STATE_DIM,
    SkillExpert,
    VOXEL_RADIUS,
    VOXEL_SIZE,
)

MC_AI_ROOT = Path(__file__).resolve().parents[1]
VOCAB_PATH = MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json"


def _make_obs(tick: int, voxels: np.ndarray, has_zombie: bool = True, zombie_dist: float = 5.0) -> ObservationPacket:
    entities = np.zeros((MAX_ENTITIES, ENTITY_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((MAX_ENTITIES,), dtype=bool)
    if has_zombie:
        entities[0] = [10, 0.0, 0.0, zombie_dist, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, zombie_dist]
        mask[0] = True
    self_state = np.zeros((SELF_STATE_DIM,), dtype=np.float32)
    self_state[0] = 1.0  # full HP
    self_state[1] = 1.0  # full food
    return ObservationPacket(
        tick=tick,
        voxels=voxels,
        entities=entities,
        entity_mask=mask,
        self_state=self_state,
        hotbar_items=np.zeros((HOTBAR_SIZE,), dtype=np.int32),
        hotbar_counts=np.zeros((HOTBAR_SIZE,), dtype=np.float32),
    )


class TestDualBrainRuntime(unittest.TestCase):
    def test_background_alert_throttling_and_occlusion_awareness(self) -> None:
        vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        air_id = vocab["blocks"]["token_to_id"]["air"]
        cobble_id = vocab["blocks"]["token_to_id"]["cobblestone"]

        # Put a cobblestone wall between player and zombie at dz=+2
        voxels = np.full((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), air_id, dtype=np.int32)
        voxels[VOXEL_RADIUS + 1, VOXEL_RADIUS + 2, VOXEL_RADIUS] = cobble_id

        throttler = BackgroundAlertThrottler(air_id, {10: "zombie"}, AlertConfig(cooldown_ticks=40))
        alerts_t0 = throttler.poll(_make_obs(0, voxels, has_zombie=True, zombie_dist=5.0))
        self.assertEqual(len(alerts_t0), 1)
        self.assertIn("阻擋", alerts_t0[0])

        # Within cooldown: should NOT spam!
        alerts_t10 = throttler.poll(_make_obs(10, voxels, has_zombie=True, zombie_dist=5.0))
        self.assertEqual(alerts_t10, [])

        # After cooldown: allowed again
        alerts_t45 = throttler.poll(_make_obs(45, voxels, has_zombie=True, zombie_dist=5.0))
        self.assertEqual(len(alerts_t45), 1)

    def test_model_sovereign_ignores_walled_mob_during_mob_farm_build(self) -> None:
        vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        air_id = vocab["blocks"]["token_to_id"]["air"]
        cobble_id = vocab["blocks"]["token_to_id"]["cobblestone"]
        voxels = np.full((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), air_id, dtype=np.int32)
        voxels[VOXEL_RADIUS + 1, VOXEL_RADIUS + 2, VOXEL_RADIUS] = cobble_id

        cfg = MCPolicyConfig.novice_small(
            block_vocab_size=vocab["sizes"]["blocks"],
            item_vocab_size=vocab["sizes"]["items"],
            entity_vocab_size=vocab["sizes"]["entities"],
            biome_vocab_size=vocab["sizes"]["biomes"],
        )
        policy = MCSkillMoEPolicy(cfg)

        def mock_commander(prompt: str) -> str:
            # Model chooses to keep building mob farm despite walled-off zombie alert
            return (
                "<think>殭屍被牆壁阻擋，不需要中斷生怪塔施工。</think>\n"
                + json.dumps(
                    {
                        "mode": "think",
                        "goal": {
                            "goal_type": int(GoalType.BUILD_BLUEPRINT),
                            "target_block": "cobblestone",
                            "preferred_expert": int(SkillExpert.MECHANICS_FARM),
                        },
                    }
                )
            )

        orch = DualBrainOrchestrator(policy, vocab, torch.device("cpu"), commander_fn=mock_commander)
        act = orch.act(_make_obs(0, voxels), player_request="繼續蓋生怪塔")
        self.assertEqual(orch.current_mode, "think")
        self.assertEqual(orch.current_goal.preferred_expert, int(SkillExpert.MECHANICS_FARM))
        self.assertEqual(orch.current_goal.target_block_id, cobble_id)
        self.assertIsNotNone(act)

    def test_reflex_response_parsing(self) -> None:
        vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        mode, thought, goal = parse_commander_response(
            '{"mode":"reflex","goal":{"goal_type":3,"target_entity":"creeper","preferred_expert":0}}',
            vocab["blocks"]["token_to_id"],
            vocab["items"]["token_to_id"],
            vocab["entities"]["token_to_id"],
        )
        self.assertEqual(mode, "reflex")
        self.assertEqual(thought, "")
        self.assertEqual(goal.goal_type, int(GoalType.COMBAT))


if __name__ == "__main__":
    unittest.main()
