"""Tests for cross-version semantic compatibility (1.16.5 / 1.21.1 / 26.1) and foundation_a100."""

import unittest

import numpy as np
import torch

from mc_ai.data.version_registry import (
    BLOCK_SEMANTIC_DIM,
    ITEM_SEMANTIC_DIM,
    SEMANTIC_TABLES_PATH,
    VersionRuleLookup,
)
from mc_ai.models.mc_moe_policy import MCPolicyConfig, MCSkillMoEPolicy, _make_dummy_batch
from mc_ai.spec.observation_action_spec import UNK_TOKEN_ID


class TestVersionCompatibility(unittest.TestCase):
    def test_version_rule_lookup_across_eras(self) -> None:
        lookup = VersionRuleLookup()
        r16 = lookup.world_rules("1.16.5")
        r21 = lookup.world_rules("1.21.1")
        r26 = lookup.world_rules("26.1")

        self.assertEqual(r16["min_y"], 0)
        self.assertEqual(r16["mob_spawn_max_light"], 7)
        self.assertFalse(r16["needs_smithing_template"])
        self.assertEqual(r16["ore_optimal_y"]["diamond_ore"], 11)

        self.assertEqual(r21["min_y"], -64)
        self.assertEqual(r21["mob_spawn_max_light"], 0)
        self.assertTrue(r21["needs_smithing_template"])
        self.assertEqual(r21["ore_optimal_y"]["diamond_ore"], -59)

        self.assertEqual(r26["min_y"], -64)
        self.assertEqual(r26["mob_spawn_max_light"], 0)
        self.assertTrue(r26["needs_smithing_template"])

        ing_26 = lookup.lookup_recipe("26.1", "crafting_table")
        self.assertIsNotNone(ing_26)
        self.assertGreaterEqual(len(ing_26), 4)

    def test_unseen_26_1_block_produces_semantic_vector(self) -> None:
        lookup = VersionRuleLookup()
        tid, vec = lookup.describe_unknown_block("26.1", "chiseled_resin_bricks")
        self.assertEqual(tid, UNK_TOKEN_ID)
        self.assertEqual(vec.shape, (BLOCK_SEMANTIC_DIM,))
        self.assertGreater(float(vec.sum()), 0.0)

    def test_foundation_a100_policy_and_backward_compatibility(self) -> None:
        sem_npz = np.load(SEMANTIC_TABLES_PATH)
        block_sem = sem_npz["block_semantics"]
        item_sem = sem_npz["item_semantics"]
        self.assertEqual(block_sem.shape[1], BLOCK_SEMANTIC_DIM)
        self.assertEqual(item_sem.shape[1], ITEM_SEMANTIC_DIM)

        # Foundation A100 config (~60M-80M params) with semantic tags + ID dropout
        f_cfg = MCPolicyConfig.foundation_a100(
            block_vocab_size=block_sem.shape[0],
            item_vocab_size=item_sem.shape[0],
        )
        f_policy = MCSkillMoEPolicy(f_cfg)
        f_policy.load_semantic_tables(block_sem, item_sem)
        counts = f_policy.count_parameters()
        self.assertGreater(counts["total_params"], 50_000_000)
        self.assertLess(counts["total_params"], 90_000_000)

        batch = _make_dummy_batch(bsz=2, seq_len=4)
        f_policy.train()
        out_train = f_policy(batch)
        self.assertEqual(out_train["movement_logits"].shape, (2, 4, 7))

        f_policy.eval()
        with torch.no_grad():
            out_eval = f_policy(batch)
        self.assertEqual(out_eval["thought_chain_logits"].shape, (2, 4, 4, 24))

        # Backward compatibility: novice_small remains default without semantic tags
        s_policy = MCSkillMoEPolicy(MCPolicyConfig.novice_small())
        self.assertFalse(s_policy.cfg.use_semantic_tags)
        with torch.no_grad():
            s_out = s_policy(batch)
        self.assertEqual(s_out["movement_logits"].shape, (2, 4, 7))


if __name__ == "__main__":
    unittest.main()
