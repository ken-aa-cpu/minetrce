"""Verification tests for MC AI Milestone 1."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from mc_ai.spec.observation_action_spec import (
    ActionPacket,
    ENTITY_FEAT_DIM,
    GoalPacket,
    GoalType,
    HOTBAR_SIZE,
    MAX_ENTITIES,
    SELF_STATE_DIM,
    SkillExpert,
    VOXEL_SIZE,
    decode_action,
    encode_action,
    observation_to_tensors,
    pack_observation_dict,
)

MC_AI_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = MC_AI_ROOT / "data" / "processed"


class TestObservationActionSpec(unittest.TestCase):
    def test_pack_and_tensor_shapes(self) -> None:
        raw = {
            "tick": 42,
            "voxels": np.zeros((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), dtype=np.int32).tolist(),
            "entities": [
                [12, 1.5, 0.0, -3.0, 0.0, 0.0, 0.1, 90.0, 0.0, 1.0, 1.0, 3.35],
            ],
            "self_state": [20.0, 18.0, 5.0, 300.0, 1.0, 0.0, 0.0, 45.0, -10.0, 0.5, 0.0, 2.0, 0.25, 0.0],
            "hotbar_items": [10, 20, 30],
            "hotbar_counts": [1.0, 0.5, 0.25],
        }
        obs = pack_observation_dict(raw)
        self.assertEqual(obs.tick, 42)
        self.assertEqual(obs.voxels.shape, (VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE))
        self.assertEqual(obs.entities.shape, (MAX_ENTITIES, ENTITY_FEAT_DIM))
        self.assertTrue(obs.entity_mask[0])
        self.assertFalse(obs.entity_mask[1])

        goal = GoalPacket(
            goal_type=int(GoalType.MINE_ORE),
            target_block_id=55,
            preferred_expert=int(SkillExpert.ACTIVITY_SURVIVAL),
        )
        tensors = observation_to_tensors(obs, goal)
        self.assertEqual(tensors["voxels"].shape, (VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE))
        self.assertEqual(tensors["entity_types"].shape, (MAX_ENTITIES,))
        self.assertEqual(tensors["entity_feats"].shape, (MAX_ENTITIES, ENTITY_FEAT_DIM - 1))
        self.assertEqual(tensors["self_state"].shape, (SELF_STATE_DIM,))
        self.assertEqual(tensors["hotbar_items"].shape, (HOTBAR_SIZE,))
        self.assertEqual(int(tensors["goal_type"]), int(GoalType.MINE_ORE))

    def test_action_roundtrip(self) -> None:
        act = ActionPacket(
            forward=True,
            jump=True,
            sprint=True,
            dyaw=15.0,
            dpitch=-5.0,
            attack_mine=True,
            hotbar_slot=3,
        )
        enc = encode_action(act)
        dec = decode_action(
            movement_flags=enc["movement"],
            dyaw_idx=enc["dyaw_idx"],
            dpitch_idx=enc["dpitch_idx"],
            attack_mine=enc["attack_mine"],
            use_place=enc["use_place"],
            hotbar_slot_idx=enc["hotbar_slot_idx"],
        )
        self.assertTrue(dec.forward)
        self.assertTrue(dec.jump)
        self.assertTrue(dec.sprint)
        self.assertEqual(dec.dyaw, 15.0)
        self.assertEqual(dec.dpitch, -5.0)
        self.assertTrue(dec.attack_mine)
        self.assertFalse(dec.use_place)
        self.assertEqual(dec.hotbar_slot, 3)


class TestKnowledgePipelineOutputs(unittest.TestCase):
    def test_vocab_exists_and_contains_core_tokens(self) -> None:
        vocab_path = PROCESSED_DIR / "vocab_1_21_1.json"
        self.assertTrue(vocab_path.exists(), f"Missing {vocab_path}")
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))

        blocks = vocab["blocks"]["token_to_id"]
        entities = vocab["entities"]["token_to_id"]
        self.assertIn("air", blocks)
        self.assertIn("coal_ore", blocks)
        self.assertIn("oak_log", blocks)
        self.assertIn("creeper", entities)
        self.assertIn("zombie", entities)

    def test_sft_dataset_exists_and_covers_versions(self) -> None:
        sft_path = PROCESSED_DIR / "mc_knowledge_sft.jsonl"
        self.assertTrue(sft_path.exists(), f"Missing {sft_path}")
        lines = sft_path.read_text(encoding="utf-8").splitlines()
        self.assertGreater(len(lines), 400)

        has_1_16_5 = False
        has_1_21_1 = False
        for line in lines:
            rec = json.loads(line)
            self.assertIn("messages", rec)
            self.assertEqual(len(rec["messages"]), 3)
            joined = " ".join(m["content"] for m in rec["messages"])
            if "1.16.5" in joined:
                has_1_16_5 = True
            if "1.21.1" in joined:
                has_1_21_1 = True
        self.assertTrue(has_1_16_5, "SFT dataset should cover 1.16.5")
        self.assertTrue(has_1_21_1, "SFT dataset should cover 1.21.1")


class TestSkillMoEPolicy(unittest.TestCase):
    def test_policy_forward_and_expert_freeze(self) -> None:
        import torch
        from mc_ai.models.mc_moe_policy import MCPolicyConfig, MCSkillMoEPolicy, _make_dummy_batch

        vocab = json.loads((PROCESSED_DIR / "vocab_1_21_1.json").read_text(encoding="utf-8"))
        cfg = MCPolicyConfig.novice_small(
            block_vocab_size=vocab["sizes"]["blocks"],
            item_vocab_size=vocab["sizes"]["items"],
            entity_vocab_size=vocab["sizes"]["entities"],
        )
        policy = MCSkillMoEPolicy(cfg)
        policy.set_stage("veteran")

        # Check building expert (idx 1) is frozen while mechanics_farm (idx 2) is trainable
        for p in policy.moe_layers[0].experts[int(SkillExpert.BUILDING)].parameters():
            self.assertFalse(p.requires_grad)
        for p in policy.moe_layers[0].experts[int(SkillExpert.MECHANICS_FARM)].parameters():
            self.assertTrue(p.requires_grad)

        batch = _make_dummy_batch(bsz=2, seq_len=6, device="cpu")
        out = policy(batch)
        self.assertEqual(out["movement_logits"].shape, (2, 6, 7))
        self.assertEqual(out["dyaw_logits"].shape, (2, 6, 11))
        self.assertEqual(out["dpitch_logits"].shape, (2, 6, 11))
        self.assertEqual(out["hotbar_logits"].shape, (2, 6, 10))
        self.assertEqual(out["routing_weights"].shape, (2, cfg.n_moe_layers, 6, cfg.num_experts))

        # Verify redstone (idx 3) gets 0 weight during veteran stage
        redstone_weights = out["routing_weights"][..., int(SkillExpert.REDSTONE)]
        self.assertTrue(torch.allclose(redstone_weights, torch.zeros_like(redstone_weights)))


if __name__ == "__main__":
    unittest.main()
