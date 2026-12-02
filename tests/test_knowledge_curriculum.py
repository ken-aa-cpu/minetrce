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


def _obs(health: float = 1.0, hotbar_item: int = 0, non_air_blocks: int = 0, block_id: int = 10) -> ObservationPacket:
    ss = np.ones((SELF_STATE_DIM,), dtype=np.float32)
    ss[0] = health
    ss[6] = 0.0  # not in lava
    hb = np.zeros((HOTBAR_SIZE,), dtype=np.int32)
    hb[0] = hotbar_item
    voxels = np.full((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), 2, dtype=np.int32)  # 2 = air
    if non_air_blocks > 0:
        flat = voxels.reshape(-1)
        flat[:non_air_blocks] = block_id
    return ObservationPacket(
        tick=1,
        voxels=voxels,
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

    def test_era2_depth_and_era4_placement_bonuses(self) -> None:
        r2 = IntrinsicCuriosityRewarder(self.vocab, era_id=2)
        r2.reset_episode((0.0, 64.0, 0.0), _obs())
        _, bd_surf = r2.step(_obs(), {"pos": (0.0, 58.0, 0.0), "alive": True}, ActionPacket(forward=True))
        self.assertAlmostEqual(bd_surf["r_depth"], 0.0, places=4)
        _, bd_deep1 = r2.step(_obs(), {"pos": (0.0, 55.0, 0.0), "alive": True}, ActionPacket(forward=True))
        self.assertAlmostEqual(bd_deep1["r_depth"], 0.3, places=4)
        _, bd_deep2 = r2.step(_obs(), {"pos": (0.0, 47.0, 0.0), "alive": True}, ActionPacket(forward=True))
        self.assertAlmostEqual(bd_deep2["r_depth"], 0.3, places=4)
        _, bd_revisit = r2.step(_obs(), {"pos": (0.0, 55.0, 0.0), "alive": True}, ActionPacket(forward=True))
        self.assertAlmostEqual(bd_revisit["r_depth"], 0.0, places=4)

        r4 = IntrinsicCuriosityRewarder(self.vocab, era_id=4)
        r4.reset_episode((0.0, 64.0, 0.0), _obs(non_air_blocks=10))
        _, bd_place = r4.step(_obs(non_air_blocks=11), {"pos": (0.0, 64.0, 0.0), "alive": True}, ActionPacket(use_place=True))
        self.assertGreater(bd_place["r_place"], 0.25)

    def test_era3_combat_bonus(self) -> None:
        r3 = IntrinsicCuriosityRewarder(self.vocab, era_id=3)
        obs0 = _obs()
        obs0.entity_mask[0] = True
        obs0.entities[0, 9] = 1.0  # health_norm
        obs0.entities[0, 10] = 1.0  # is_hostile
        obs0.entities[0, 11] = 3.0  # distance
        r3.reset_episode((0.0, 64.0, 0.0), obs0)

        obs1 = _obs()
        obs1.entity_mask[0] = True
        obs1.entities[0, 9] = 0.6  # damaged
        obs1.entities[0, 10] = 1.0
        obs1.entities[0, 11] = 3.0
        _, bd_hit = r3.step(obs1, {"pos": (0.0, 64.0, 0.0), "alive": True}, ActionPacket(attack_mine=True))
        self.assertGreater(bd_hit["r_combat"], 0.4)


if __name__ == "__main__":
    unittest.main()
