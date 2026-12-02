"""Remote runner executed on Colab Pro A100 via `colab exec -f` for minetrce-foundation-v1."""

import os
import subprocess
import sys
import tarfile

print("[Colab] Extracting /content/mc_foundation_v1_bundle.tar.gz...")
with tarfile.open("/content/mc_foundation_v1_bundle.tar.gz", "r:gz") as tar:
    tar.extractall("/content", filter="data")

env = os.environ.copy()
env["PYTHONPATH"] = "/content"
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable,
    "/content/mc_ai/train/train_foundation_a100.py",
    "--traj-data",
    "/content/mc_ai/data/trajectories/open_world_v1_dataset.npz",
    "/content/mc_ai/data/trajectories/novice_v3_dataset.npz",
    "/content/mc_ai/data/trajectories/veteran_v1_dataset.npz",
    "/content/mc_ai/data/trajectories/master_v1_dataset.npz",
    "--knowledge-data",
    "/content/mc_ai/data/processed/native_mc_knowledge.npz",
    "--semantic-tables",
    "/content/mc_ai/data/processed/semantic_tables_1_21_1.npz",
    "--vocab",
    "/content/mc_ai/data/processed/vocab_1_21_1.json",
    "--epochs",
    "25",
    "--batch-size",
    "16",
    "--grad-accum-steps",
    "2",
    "--seq-len",
    "32",
    "--lr",
    "3e-4",
    "--out",
    "/content/minetrce-foundation-v1.pt",
    "--metrics-out",
    "/content/foundation_v1_train_metrics.json",
]

print("[Colab] Launching A100 Foundation training:", " ".join(cmd))
subprocess.check_call(cmd, env=env)
