"""Remote runner executed on Colab Pro GPU via `colab exec -f` for minetrce-novice-v3-bc."""

import os
import subprocess
import sys
import tarfile

print("[Colab] Extracting /content/mc_novice_v3_bundle.tar.gz...")
with tarfile.open("/content/mc_novice_v3_bundle.tar.gz", "r:gz") as tar:
    tar.extractall("/content", filter="data")

env = os.environ.copy()
env["PYTHONPATH"] = "/content"
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable,
    "/content/mc_ai/train/train_novice_from_scratch.py",
    "--data",
    "/content/mc_ai/data/trajectories/novice_v3_dataset.npz",
    "--vocab",
    "/content/mc_ai/data/processed/vocab_1_21_1.json",
    "--epochs",
    "35",
    "--batch-size",
    "32",
    "--out",
    "/content/minetrce-novice-v3-bc.pt",
    "--metrics-out",
    "/content/novice_v3_train_metrics.json",
]

print("[Colab] Launching from-scratch training:", " ".join(cmd))
subprocess.check_call(cmd, env=env)
