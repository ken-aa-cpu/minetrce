"""Unit tests for Veteran Outcome-Based RL Verifiers."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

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
from mc_ai.spec.outcome_verifiers import OUTCOME_TRACKS, OutcomeVerifier

VOCAB_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "vocab_1_21_1.json"


def _make_obs(
    blocks_at: dict[tuple[int, int, int], int] | None = None,
    hotbar: dict[int, tuple[int, float]] | None = None,
    in_lava: bool = False,
) -> ObservationPacket:
    ss = np.ones((SELF_STATE_DIM,), dtype=np.float32)
    ss[6] = 1.0 if in_lava else 0.0
    voxels = np.full((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), 2, dtype=np.int32)
    if blocks_at:
        for (y, z, x), bid in blocks_at.items():
            voxels[y, z, x] = bid

    hb_items = np.zeros((HOTBAR_SIZE,), dtype=np.int32)
    hb_counts = np.zeros((HOTBAR_SIZE,), dtype=np.float32)
    if hotbar:
        for slot, (iid, cnt) in hotbar.items():
            hb_items[slot] = iid
            hb_counts[slot] = cnt / 64.0

    return ObservationPacket(
        tick=1,
        voxels=voxels,
        entities=np.zeros((MAX_ENTITIES, ENTITY_FEAT_DIM), dtype=np.float32),
        entity_mask=np.zeros((MAX_ENTITIES,), dtype=bool),
        self_state=ss,
        hotbar_items=hb_items,
        hotbar_counts=hb_counts,
        inv_summary_ids=np.zeros((MAX_INV_SUMMARY,), dtype=np.int32),
        inv_summary_counts=np.zeros((MAX_INV_SUMMARY,), dtype=np.float32),
        radar_height=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.float32),
        radar_blocks=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
        radar_biomes=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
    )


class TestOutcomeVerifiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        cls.b = cls.vocab["blocks"]["token_to_id"]
        cls.it = cls.vocab["items"]["token_to_id"]

    def test_outcome_tracks_ordering(self) -> None:
        self.assertEqual(
            OUTCOME_TRACKS["mechanics_farm"],
            ("cobble_gen", "sugarcane_farm", "mob_farm_loot", "iron_golem_farm"),
        )
        self.assertEqual(
            OUTCOME_TRACKS["redstone"],
            ("redstone_power_door", "hopper_sorter", "auto_smelter"),
        )
        with self.assertRaises(ValueError):
            OutcomeVerifier(self.vocab, "nonexistent_task")

    def test_cobble_gen_water_lava_and_new_cobble(self) -> None:
        v = OutcomeVerifier(self.vocab, "cobble_gen")
        cob_item = int(self.it["cobblestone"])
        v.reset(_make_obs(hotbar={2: (cob_item, 16.0)}))

        # Water + lava placed + 1 newly generated cobblestone block in voxels
        obs1 = _make_obs(
            blocks_at={
                (7, 7, 6): int(self.b["water"]),
                (7, 7, 8): int(self.b["lava"]),
                (7, 7, 7): int(self.b["cobblestone"]),
            },
            hotbar={2: (cob_item, 16.0)},
        )
        r1, bd1 = v.step(obs1, {"pos": (0.0, 64.0, 0.0), "alive": True}, ActionPacket(use_place=True))
        self.assertAlmostEqual(bd1["r_outcome"], 7.0, places=4)  # +2.0 water/lava + 5.0 new cobble
        self.assertGreater(r1, 7.0)

        # Mined cobblestone entering inventory (+5.0) + lava safety penalty (-0.3)
        obs2 = _make_obs(
            blocks_at={
                (7, 7, 6): int(self.b["water"]),
                (7, 7, 8): int(self.b["lava"]),
            },
            hotbar={2: (cob_item, 17.0)},
            in_lava=True,
        )
        _, bd2 = v.step(obs2, {"pos": (1.0, 64.0, 0.0), "alive": True}, ActionPacket(attack_mine=True))
        self.assertAlmostEqual(bd2["r_outcome"], 5.0, places=4)
        self.assertAlmostEqual(bd2["r_safety"], -0.3, places=4)

    def test_redstone_power_door_piston_and_lamp_adjacency(self) -> None:
        # Case 1: piston_head in voxels
        v1 = OutcomeVerifier(self.vocab, "redstone_power_door")
        v1.reset(_make_obs())
        obs_piston = _make_obs(blocks_at={(7, 7, 7): int(self.b["piston_head"])})
        _, bd_piston = v1.step(obs_piston, {"pos": (0.0, 64.0, 0.0), "alive": True}, ActionPacket(use_place=True))
        self.assertAlmostEqual(bd_piston["r_outcome"], 6.0, places=4)

        # Case 2: redstone_lamp adjacent to redstone_torch
        v2 = OutcomeVerifier(self.vocab, "redstone_power_door")
        v2.reset(_make_obs())
        obs_lamp = _make_obs(
            blocks_at={
                (7, 7, 7): int(self.b["redstone_lamp"]),
                (7, 7, 8): int(self.b["redstone_torch"]),
            }
        )
        _, bd_lamp = v2.step(obs_lamp, {"pos": (0.0, 64.0, 0.0), "alive": True}, ActionPacket(use_place=True))
        self.assertAlmostEqual(bd_lamp["r_outcome"], 6.0, places=4)

    def test_hopper_sorter_comparator_adjacency(self) -> None:
        v = OutcomeVerifier(self.vocab, "hopper_sorter")
        v.reset(_make_obs())

        # Non-adjacent comparator and hopper -> no adjacency outcome bonus yet
        obs_far = _make_obs(
            blocks_at={
                (7, 7, 5): int(self.b["comparator"]),
                (7, 7, 9): int(self.b["hopper"]),
            }
        )
        _, bd_far = v.step(obs_far, {"pos": (0.0, 64.0, 0.0), "alive": True}, ActionPacket(use_place=True))
        self.assertAlmostEqual(bd_far["r_outcome"], 0.0, places=4)

        # Adjacent comparator and hopper -> +5.0 outcome bonus
        obs_adj = _make_obs(
            blocks_at={
                (7, 7, 5): int(self.b["comparator"]),
                (7, 7, 6): int(self.b["hopper"]),
            }
        )
        _, bd_adj = v.step(obs_adj, {"pos": (0.0, 64.0, 0.0), "alive": True}, ActionPacket(use_place=True))
        self.assertAlmostEqual(bd_adj["r_outcome"], 5.0, places=4)

    def test_idle_and_death_penalties(self) -> None:
        v = OutcomeVerifier(self.vocab, "auto_smelter")
        v.reset(_make_obs())
        for _ in range(10):
            _, bd = v.step(_make_obs(), {"pos": (0.0, 64.0, 0.0), "alive": True}, ActionPacket())
        self.assertAlmostEqual(bd["r_idle"], -0.03, places=4)

        _, bd_dead = v.step(_make_obs(), {"pos": (0.0, 64.0, 0.0), "alive": False}, ActionPacket())
        self.assertAlmostEqual(bd_dead["r_vital"], -3.0, places=4)


if __name__ == "__main__":
    unittest.main()
