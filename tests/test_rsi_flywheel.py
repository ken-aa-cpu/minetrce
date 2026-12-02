"""Unit tests for 100% local RSI Data Flywheel (MistakeDetector, LocalRescueTeacher, physics win-filter)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from mc_ai.env.local_teacher import LocalRescueTeacher, MistakeDetector
from mc_ai.spec.observation_action_spec import (
    ENTITY_FEAT_DIM,
    GoalPacket,
    GoalType,
    HOTBAR_SIZE,
    MAX_ENTITIES,
    MAX_INV_SUMMARY,
    ObservationPacket,
    RADAR_SIZE,
    SELF_STATE_DIM,
    VOXEL_RADIUS,
    VOXEL_SIZE,
)
from mc_ai.train.rsi_flywheel import filter_episode_steps

VOCAB_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "vocab_1_21_1.json"


def _make_obs(
    air_id: int,
    blocks_at: dict[tuple[int, int, int], int] | None = None,
    hotbar: dict[int, tuple[int, float]] | None = None,
    entities: list[tuple[int, float, float, float, float, float]] | None = None,
    selected_slot: int = 0,
) -> ObservationPacket:
    voxels = np.full((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), air_id, dtype=np.int32)
    if blocks_at:
        for (y, z, x), bid in blocks_at.items():
            voxels[y, z, x] = bid

    ss = np.ones((SELF_STATE_DIM,), dtype=np.float32)
    ss[5] = 0.0  # not in water
    ss[6] = 0.0  # not in lava
    ss[11] = float(selected_slot) / 8.0

    hb_items = np.zeros((HOTBAR_SIZE,), dtype=np.int32)
    hb_counts = np.zeros((HOTBAR_SIZE,), dtype=np.float32)
    if hotbar:
        for slot, (iid, cnt) in hotbar.items():
            hb_items[slot] = iid
            hb_counts[slot] = cnt / 64.0

    ent_arr = np.zeros((MAX_ENTITIES, ENTITY_FEAT_DIM), dtype=np.float32)
    ent_mask = np.zeros((MAX_ENTITIES,), dtype=bool)
    if entities:
        for idx, (tid, dx, dy, dz, is_hostile, dist) in enumerate(entities[:MAX_ENTITIES]):
            ent_arr[idx, 0] = float(tid)
            ent_arr[idx, 1] = float(dx)
            ent_arr[idx, 2] = float(dy)
            ent_arr[idx, 3] = float(dz)
            ent_arr[idx, 10] = float(is_hostile)
            ent_arr[idx, 11] = float(dist)
            ent_mask[idx] = True

    return ObservationPacket(
        tick=1,
        voxels=voxels,
        entities=ent_arr,
        entity_mask=ent_mask,
        self_state=ss,
        hotbar_items=hb_items,
        hotbar_counts=hb_counts,
        inv_summary_ids=np.zeros((MAX_INV_SUMMARY,), dtype=np.int32),
        inv_summary_counts=np.zeros((MAX_INV_SUMMARY,), dtype=np.float32),
        radar_height=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.float32),
        radar_blocks=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
        radar_biomes=np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32),
    )


class TestRSIFlywheel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        cls.b = cls.vocab["blocks"]["token_to_id"]
        cls.it = cls.vocab["items"]["token_to_id"]
        cls.en = cls.vocab["entities"]["token_to_id"]
        cls.air_id = int(cls.b["air"])

    def test_mistake_detector_spinning(self) -> None:
        det = MistakeDetector(window_size=15)
        res = None
        for t in range(15):
            # Rotate +20 deg/tick (14 * 20 = 280 deg > 180) with < 0.2 block displacement
            res = det.update(x=0.1 * (t % 2), z=0.0, yaw=(t * 20.0) % 360.0, attack_mine=False, target_count=4)
        self.assertEqual(res, "spinning")

    def test_mistake_detector_stuck(self) -> None:
        det = MistakeDetector(window_size=15)
        res = None
        for t in range(15):
            res = det.update(x=10.0 + 0.01 * t, z=5.0, yaw=0.0, attack_mine=False, target_count=4, items_count=0)
        self.assertEqual(res, "stuck")

    def test_mistake_detector_whiffing(self) -> None:
        det = MistakeDetector(window_size=15)
        res = None
        for t in range(15):
            # Moving enough not to be stuck (> 0.35), not spinning, but attacking >= 12 ticks with no target drop
            res = det.update(x=float(t) * 0.05, z=0.0, yaw=0.0, attack_mine=(t >= 2), target_count=4, items_count=0)
        self.assertEqual(res, "whiffing")

    def test_mistake_detector_progress_clears_stuck_and_whiff(self) -> None:
        det = MistakeDetector(window_size=15)
        res = None
        for t in range(15):
            tgt = 4 if t < 14 else 3
            res = det.update(x=0.0, z=0.0, yaw=0.0, attack_mine=True, target_count=tgt, items_count=1 if t == 14 else 0)
        self.assertIsNone(res)

    def test_local_rescue_teacher_ledge_jump_and_chop_aim(self) -> None:
        teacher = LocalRescueTeacher(self.vocab)
        stone_id = int(self.b["stone"])
        log_id = int(self.b["oak_log"])
        axe_id = int(self.it["iron_axe"])

        # Yaw=0 faces +Z. Place a 1-block stone ledge at (y=feet, z=+1, x=0) and oak_log at (y=feet+1, z=+4, x=+2)
        obs = _make_obs(
            self.air_id,
            blocks_at={
                (VOXEL_RADIUS, VOXEL_RADIUS + 1, VOXEL_RADIUS): stone_id,
                (VOXEL_RADIUS + 1, VOXEL_RADIUS + 4, VOXEL_RADIUS + 2): log_id,
            },
            hotbar={3: (axe_id, 1.0)},
            selected_slot=0,
        )
        info = {"pos": (0.5, 64.0, 0.5), "yaw": 0.0, "pitch": 0.0, "alive": True}
        goal = GoalPacket(goal_type=int(GoalType.CHOP_TREE), target_block_id=log_id, target_item_id=int(self.it["oak_log"]))

        act = teacher.act(obs, info, goal, self.vocab)
        self.assertTrue(act.forward)
        self.assertTrue(act.jump)
        self.assertFalse(act.right)  # Must NOT strafe-circle with D
        self.assertEqual(act.hotbar_slot, 3)  # Switches to iron_axe slot
        self.assertLess(act.dyaw, 0.0)  # +X relative to yaw=0 (+Z) requires negative dyaw

    def test_local_rescue_teacher_combat_aim(self) -> None:
        teacher = LocalRescueTeacher(self.vocab)
        sword_id = int(self.it["iron_sword"])
        zombie_id = int(self.en["zombie"])
        obs = _make_obs(
            self.air_id,
            hotbar={5: (sword_id, 1.0)},
            entities=[(zombie_id, 0.0, 0.0, 2.5, 1.0, 2.5)],
            selected_slot=0,
        )
        info = {"pos": (0.5, 64.0, 0.5), "yaw": 0.0, "pitch": 0.0, "alive": True}
        goal = GoalPacket(goal_type=int(GoalType.COMBAT), target_entity_id=zombie_id, target_item_id=sword_id)

        act = teacher.act(obs, info, goal, self.vocab)
        self.assertTrue(act.attack_mine)
        self.assertTrue(act.forward)
        self.assertFalse(act.sprint)
        self.assertEqual(act.hotbar_slot, 5)
        self.assertFalse(act.right)

    def test_local_rescue_teacher_stuck_obstacle_avoidance(self) -> None:
        teacher = LocalRescueTeacher(self.vocab)
        stone_id = int(self.b["stone"])
        # Yaw=0 (+Z). Place 2-block wall ahead at z=+1 (feet & head) and block right-front (x=-1, z=+1)
        # so left-front (+X) is clearer.
        obs = _make_obs(
            self.air_id,
            blocks_at={
                (VOXEL_RADIUS, VOXEL_RADIUS + 1, VOXEL_RADIUS): stone_id,
                (VOXEL_RADIUS + 1, VOXEL_RADIUS + 1, VOXEL_RADIUS): stone_id,
                (VOXEL_RADIUS, VOXEL_RADIUS + 1, VOXEL_RADIUS - 1): stone_id,
                (VOXEL_RADIUS + 1, VOXEL_RADIUS + 1, VOXEL_RADIUS - 1): stone_id,
            },
        )
        info = {"pos": (0.5, 64.0, 0.5), "yaw": 0.0, "pitch": 0.0, "alive": True}
        goal = GoalPacket(goal_type=int(GoalType.GO_TO), target_rel_xyz=(0.0, 0.0, 8.0))

        act = teacher.act(obs, info, goal, self.vocab, mistake="stuck")
        self.assertTrue(act.forward)
        self.assertTrue(act.jump)
        self.assertTrue(act.left)
        self.assertFalse(act.right)
        self.assertLess(act.dyaw, 0.0)

    def test_local_rescue_teacher_combat_sprint_and_heal(self) -> None:
        teacher = LocalRescueTeacher(self.vocab)
        sword_id = int(self.it["iron_sword"])
        beef_id = int(self.it["cooked_beef"])
        zombie_id = int(self.en["zombie"])

        # Distant zombie (> 3.5) with full health -> forward + sprint, no swing
        obs_far = _make_obs(
            self.air_id,
            hotbar={2: (sword_id, 1.0), 4: (beef_id, 8.0)},
            entities=[(zombie_id, 0.0, 0.0, 5.0, 1.0, 5.0)],
            selected_slot=0,
        )
        info = {"pos": (0.5, 64.0, 0.5), "yaw": 0.0, "pitch": 0.0, "alive": True}
        goal = GoalPacket(goal_type=int(GoalType.COMBAT), target_entity_id=zombie_id, target_item_id=sword_id)
        act_far = teacher.act(obs_far, info, goal, self.vocab)
        self.assertTrue(act_far.forward)
        self.assertTrue(act_far.sprint)
        self.assertFalse(act_far.attack_mine)

        # Low health (< 0.60) with food present -> switch to food and use_place=True
        obs_low = _make_obs(
            self.air_id,
            hotbar={2: (sword_id, 1.0), 4: (beef_id, 8.0)},
            entities=[(zombie_id, 0.0, 0.0, 2.5, 1.0, 2.5)],
            selected_slot=2,
        )
        obs_low.self_state[0] = 0.50
        act_heal = teacher.act(obs_low, info, goal, self.vocab)
        self.assertTrue(act_heal.use_place)
        self.assertEqual(act_heal.hotbar_slot, 4)

    def test_physics_win_filter(self) -> None:
        steps = [
            {"id": 1, "is_teacher": False},
            {"id": 2, "is_teacher": True},
            {"id": 3, "is_teacher": False},
            {"id": 4, "is_teacher": True},
        ]
        kept_win = filter_episode_steps(steps, episode_won=True)
        self.assertEqual([s["id"] for s in kept_win], [1, 2, 3, 4])

        kept_loss = filter_episode_steps(steps, episode_won=False)
        self.assertEqual([s["id"] for s in kept_loss], [2, 4])


if __name__ == "__main__":
    unittest.main()
