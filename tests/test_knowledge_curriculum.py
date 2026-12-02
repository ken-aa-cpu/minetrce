"""Unit tests for Player-Journey Knowledge Curriculum & Intrinsic Curiosity Rewarder."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from mc_ai.spec.knowledge_curriculum import IntrinsicCuriosityRewarder, KNOWLEDGE_ERAS, get_knowledge_era
from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    ENTITY_FEAT_DIM,
    HOTBAR_SIZE,
    MAX_ENTITIES,
    MAX_INV_SUMMARY,
    ObservationPacket,
    RADAR_SIZE,
    SELF_STATE_DIM,
    VOXEL_SIZE,
)

VOCAB_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "vocab_1_21_1.json"


def _obs(health: float = 1.0, hotbar_item: int = 0) -> ObservationPacket:
    ss = np.ones((SELF_STATE_DIM,), dtype=np.float32)
    ss[0] = health
    ss[6] = 0.0  # not in lava
    hb = np.zeros((HOTBAR_SIZE,), dtype=np.int32)
    hb[0] = hotbar_item
    return ObservationPacket(
        tick=1,
        voxels=np.zeros((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), dtype=np.int32),
        radar_height=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.float32),
        radar_blocks=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
        radar_biomes=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
        entities=np.zeros((MAX_ENTITIES, ENTITY_FEAT_DIM), dtype=np.float32),
        entity_mask=np.zeros((MAX_ENTITIES,), dtype=bool),
        self_state=ss,
        hotbar_items=hb,
        hotbar_counts=np.zeros((HOTBAR_SIZE,), dtype=np.float32),
        inv_summary_ids=np.zeros((MAX_INV_SUMMARY,), dtype=np.int32),
        inv_summary_counts=np.zeros((MAX_INV_SUMMARY,), dtype=np.float32),
    )


class TestKnowledgeCurriculum(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))

    def test_five_eras_defined(self) -> None:
        self.assertEqual(sorted(KNOWLEDGE_ERAS.keys()), [1, 2, 3, 4, 5])
        self.assertEqual(get_knowledge_era(1).name, "first_day_survival")
        self.assertEqual(get_knowledge_era(5).name, "technical_mechanics")

    def test_curiosity_explore_and_discovery_rewards(self) -> None:
        rewarder = IntrinsicCuriosityRewarder(self.vocab, era_id=1)
        rewarder.reset_episode((0.0, 64.0, 0.0), _obs())

        # Move to new 4x4x4 cell + discover oak_log (Era 1 target item -> +3.0)
        oak_id = int(self.vocab["items"]["token_to_id"]["oak_log"])
        r, bd = rewarder.step(_obs(hotbar_item=oak_id), {"pos": (5.0, 64.0, 0.0), "alive": True}, ActionPacket(forward=True))
        self.assertAlmostEqual(bd["r_explore"], 0.18, places=4)
        self.assertAlmostEqual(bd["r_discovery"], 3.0, places=4)
        self.assertGreater(r, 3.0)

    def test_idle_and_death_penalties(self) -> None:
        rewarder = IntrinsicCuriosityRewarder(self.vocab, era_id=1)
        rewarder.reset_episode((0.0, 64.0, 0.0), _obs())
        for _ in range(10):
            _, bd = rewarder.step(_obs(), {"pos": (0.0, 64.0, 0.0), "alive": True}, ActionPacket())
        self.assertLess(bd["r_idle"], 0.0)

        _, bd_dead = rewarder.step(_obs(health=0.0), {"pos": (0.0, 64.0, 0.0), "alive": False}, ActionPacket())
        self.assertLessEqual(bd_dead["r_vital"], -3.0)


if __name__ == "__main__":
    unittest.main()
