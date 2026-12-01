"""Remote runner executed on Colab Pro GPU via `colab exec -f` for minetrce-veteran-v1."""

import os
import subprocess
import sys
import tarfile

print("[Colab] Extracting /content/mc_veteran_v1_bundle.tar.gz...")
with tarfile.open("/content/mc_veteran_v1_bundle.tar.gz", "r:gz") as tar:
    tar.extractall("/content", filter="data")

env = os.environ.copy()
env["PYTHONPATH"] = "/content"
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable,
    "/content/mc_ai/train/train_veteran.py",
    "--novice-ckpt",
    "/content/mc_ai/checkpoints/minetrce-novice-v3.pt",
    "--veteran-data",
    "/content/mc_ai/data/trajectories/veteran_v1_dataset.npz",
    "--novice-replay-data",
    "/content/mc_ai/data/trajectories/novice_v3_dataset.npz",
    "--vocab",
    "/content/mc_ai/data/processed/vocab_1_21_1.json",
    "--epochs",
    "25",
    "--batch-size",
    "32",
    "--out",
    "/content/minetrce-veteran-v1.pt",
    "--metrics-out",
    "/content/veteran_v1_train_metrics.json",
]

print("[Colab] Launching progressive Veteran training:", " ".join(cmd))
subprocess.check_call(cmd, env=env)
