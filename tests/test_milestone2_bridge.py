"""End-to-end integration test for Headless Fabric 1.21.1 + Carpet + mc_ai_bridge."""

from __future__ import annotations

import math
import time
import unittest

import numpy as np

from mc_ai.env.mc_env import HeadlessMCEnv
from mc_ai.spec.observation_action_spec import ActionPacket, VOXEL_SIZE


class TestMilestone2HeadlessBridge(unittest.TestCase):
    def test_headless_server_perception_action_and_tick_accel(self) -> None:
        with HeadlessMCEnv(port=25599, bot_name="ai_bot", startup_timeout_s=150.0) as env:
            obs0, info0 = env.spawn()
            self.assertEqual(obs0.voxels.shape, (VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE))
            self.assertEqual(obs0.radar_height.shape, (32, 32))
            self.assertEqual(obs0.radar_blocks.shape, (32, 32))
            self.assertEqual(obs0.radar_biomes.shape, (32, 32))
            self.assertGreater(len(np.unique(obs0.radar_blocks)), 1)
            unique_blocks = np.unique(obs0.voxels)
            self.assertGreater(
                len(unique_blocks),
                1,
                f"Expected multiple distinct block IDs in 15x15x15 grid, got {unique_blocks}",
            )

            x0, y0, z0 = info0["pos"]
            yaw0 = info0["yaw"]

            # Accelerate server simulation using Minecraft 1.21.1 /tick rate 200
            env.set_tick_rate(200)

            steps = 40
            t_start = time.perf_counter()
            last_obs = obs0
            last_info = info0
            for i in range(steps):
                act = ActionPacket(
                    forward=True,
                    jump=(i % 10 == 0),
                    dyaw=15.0 if i < 6 else 0.0,
                )
                last_obs, last_info = env.step(act)
            elapsed = time.perf_counter() - t_start
            eff_tps = steps / max(elapsed, 1e-6)

            x1, y1, z1 = last_info["pos"]
            yaw1 = last_info["yaw"]
            dist = math.sqrt((x1 - x0) ** 2 + (z1 - z0) ** 2)

            print(
                f"\n[Milestone 2 Integration] steps={steps}, elapsed={elapsed:.3f}s, "
                f"eff_tps={eff_tps:.1f}, moved_xz={dist:.2f} blocks, "
                f"yaw={yaw0:.1f}->{yaw1:.1f}, unique_block_ids={len(unique_blocks)}"
            )

            self.assertEqual(last_obs.voxels.shape, (VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE))
            self.assertGreater(dist, 0.5, f"Bot failed to move horizontally: moved {dist:.3f}")
            self.assertNotAlmostEqual(yaw0, yaw1, places=1, msg="Bot yaw did not change")
            self.assertTrue(last_info["alive"])

        exit_code = env.close()
        self.assertIn(exit_code, (None, 0))


if __name__ == "__main__":
    unittest.main()
