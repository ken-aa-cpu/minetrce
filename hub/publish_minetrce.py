"""Stage and publish minetrce models and datasets to Hugging Face Hub via `hf` CLI 2.5+."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import torch

MC_AI_ROOT = Path(__file__).resolve().parents[1]
HUB_DIR = Path(__file__).resolve().parent
STAGING_ROOT = HUB_DIR / "staging"


def _run_hf(args: List[str], dry_run: bool = False) -> None:
    cmd = ["hf", *args]
    print("[HF]", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def _format_benchmark_table(eval_metrics: Dict[str, Any]) -> str:
    if "redstone_circuit" in eval_metrics:
        rc = eval_metrics["redstone_circuit"]
        rp = eval_metrics["redstone_piston_gate"]
        ec = eval_metrics["end_crystal_combat"]
        mf = eval_metrics["mob_farm_retention"]
        hw = eval_metrics["house_wall_retention"]
        return f"""## Headless Minecraft 1.21.1 Master Benchmark Suite (`{eval_metrics.get("trials_per_task", 3)}` trials/task)

| Task | Objective Metric | Primary Expert Routing |
| :--- | :--- | :--- |
| `redstone_circuit` | `avg_redstone_placed`: **{rc["avg_redstone_placed"]}** (max {rc["max_redstone_placed"]}/5) | `redstone` ({rc["avg_routing"]["redstone"]}) |
| `redstone_piston_gate` | `avg_components_placed`: **{rp["avg_components_placed"]}** (max {rp["max_components_placed"]}/4) | `redstone` ({rp["avg_routing"]["redstone"]}) |
| `end_crystal_combat` | `alive_rate`: **{ec["alive_rate"]}**, `avg_attack_ticks`: {ec["avg_attack_ticks"]} | `activity_survival` ({ec["avg_routing"]["activity_survival"]}) |
| `mob_farm_retention` (frozen `mechanics_farm`) | `avg_cobble_placed`: **{mf["avg_cobble_placed"]}** (max {mf["max_cobble_placed"]}) | `mechanics_farm` ({mf["avg_routing"]["mechanics_farm"]}) |
| `house_wall_retention` (frozen `building`) | `avg_planks_placed`: **{hw["avg_planks_placed"]}** (max {hw["max_planks_placed"]}) | `building` ({hw["avg_routing"]["building"]}) |
"""
    if "nether_hazard" in eval_metrics:
        nh = eval_metrics["nether_hazard"]
        mf = eval_metrics["mob_farm_base"]
        hw = eval_metrics["house_wall_2layer"]
        mr = eval_metrics["novice_mine_retention"]
        return f"""## Headless Minecraft 1.21.1 Veteran Benchmark Suite (`{eval_metrics.get("trials_per_task", 3)}` trials/task)

| Task | Objective Metric | Primary Expert Routing |
| :--- | :--- | :--- |
| `nether_hazard` | `reached_rate`: **{nh["reached_rate"]}**, `alive_rate`: **{nh["alive_rate"]}** | `activity_survival` ({nh["avg_routing"]["activity_survival"]}) |
| `mob_farm_base` | `avg_cobble_placed`: **{mf["avg_cobble_placed"]}** (max {mf["max_cobble_placed"]}) | `mechanics_farm` ({mf["avg_routing"]["mechanics_farm"]}) |
| `house_wall_2layer` (frozen `building`) | `avg_planks_placed`: **{hw["avg_planks_placed"]}** (max {hw["max_planks_placed"]}) | `building` ({hw["avg_routing"]["building"]}) |
| `novice_mine_retention` | `avg_ores_mined`: **{mr["avg_ores_mined"]}** | `activity_survival` ({mr["avg_routing"]["activity_survival"]}) |
"""
    if "explore" in eval_metrics and "reached_rate" in eval_metrics["explore"]:
        ex = eval_metrics["explore"]
        ch = eval_metrics["chop_tree"]
        mi = eval_metrics["mine_ore"]
        co = eval_metrics["combat"]
        bu = eval_metrics["build_tofu_house"]
        return f"""## Headless Minecraft 1.21.1 Benchmark Suite (`{eval_metrics.get("trials_per_task", 3)}` trials/task)

| Task | Objective Metric | Action Activity | Primary Expert Routing |
| :--- | :--- | :--- | :--- |
| `explore` | `reached_rate`: **{ex["reached_rate"]}**, `avg_moved_xz`: **{ex["avg_moved_xz"]}** | — | `activity_survival` ({ex["avg_routing"]["activity_survival"]}) |
| `chop_tree` | `avg_logs_broken`: **{ch["avg_logs_broken"]}** (max {ch["max_logs_broken"]}/4) | `avg_attack_ticks`: {ch["avg_attack_ticks"]} | `activity_survival` ({ch["avg_routing"]["activity_survival"]}) |
| `mine_ore` | `avg_ores_mined`: **{mi["avg_ores_mined"]}** (max {mi["max_ores_mined"]}/6) | `avg_attack_ticks`: {mi["avg_attack_ticks"]} | `activity_survival` ({mi["avg_routing"]["activity_survival"]}) |
| `combat` | `zombie_killed_rate`: **{co["zombie_killed_rate"]}**, `alive_rate`: **{co["alive_rate"]}** | `avg_attack_ticks`: {co["avg_attack_ticks"]} | `activity_survival` ({co["avg_routing"]["activity_survival"]}) |
| `build_tofu_house` | `avg_planks_placed`: **{bu["avg_planks_placed"]}** (max {bu["max_planks_placed"]}/13) | `avg_use_ticks`: {bu["avg_use_ticks"]} | `building` ({bu["avg_routing"]["building"]}) |
"""
    return f"""## Headless Minecraft 1.21.1 Closed-Loop Evaluation

| Task | Steps | Horizontal Move | Yaw Delta | Primary Expert Routing |
| :--- | ---: | ---: | ---: | :--- |
| `explore` | {eval_metrics["explore"]["steps"]} | {eval_metrics["explore"]["moved_xz"]} | {eval_metrics["explore"]["yaw_change"]}° | `activity_survival` ({eval_metrics["explore"]["avg_routing"]["activity_survival"]}) |
| `chop_tree` | {eval_metrics["chop_tree"]["steps"]} | {eval_metrics["chop_tree"]["moved_xz"]} | {eval_metrics["chop_tree"]["yaw_change"]}° | `activity_survival` ({eval_metrics["chop_tree"]["avg_routing"]["activity_survival"]}) |
| `mine_ore` | {eval_metrics["mine_ore"]["steps"]} | {eval_metrics["mine_ore"]["moved_xz"]} | {eval_metrics["mine_ore"]["yaw_change"]}° | `activity_survival` ({eval_metrics["mine_ore"]["avg_routing"]["activity_survival"]}) |
| `combat` | {eval_metrics["combat"]["steps"]} | {eval_metrics["combat"]["moved_xz"]} | {eval_metrics["combat"]["yaw_change"]}° | `activity_survival` ({eval_metrics["combat"]["avg_routing"]["activity_survival"]}) |
| `build_tofu_house` | {eval_metrics["build_tofu_house"]["steps"]} | {eval_metrics["build_tofu_house"]["moved_xz"]} | {eval_metrics["build_tofu_house"]["yaw_change"]}° | `building` ({eval_metrics["build_tofu_house"]["avg_routing"]["building"]}) |
"""


def stage_model_release(
    model_name: str,
    version: str,
    ckpt_path: Path,
    vocab_path: Path,
    train_metrics_path: Path,
    eval_metrics_path: Path,
) -> Path:
    stage_dir = STAGING_ROOT / model_name
    stage_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_metrics = json.loads(train_metrics_path.read_text(encoding="utf-8"))
    eval_metrics = json.loads(eval_metrics_path.read_text(encoding="utf-8"))

    config_payload: Dict[str, Any] = {
        "project": "minetrce",
        "model_name": model_name,
        "architecture": "MCSkillMoEPolicy",
        "stage": ckpt.get("stage", "novice"),
        "minecraft_version": "1.21.1",
        "experts": ["activity_survival", "building", "mechanics_farm", "redstone"],
        "config": ckpt["config"],
        "vocab_sizes": ckpt["vocab_sizes"],
        "param_info": train_metrics.get("param_info", {}),
    }
    (stage_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    shutil.copy2(ckpt_path, stage_dir / f"{model_name}.pt")
    shutil.copy2(vocab_path, stage_dir / vocab_path.name)
    shutil.copy2(train_metrics_path, stage_dir / "train_metrics.json")
    shutil.copy2(eval_metrics_path, stage_dir / "eval_metrics.json")

    best_val = train_metrics.get("best_val_loss", "N/A")
    yaw_acc = train_metrics.get("final_val_yaw_acc", "N/A")
    total_params = train_metrics.get("param_info", {}).get("total_params", 22654164)
    total_steps = train_metrics.get("total_steps", 0)
    bench_section = _format_benchmark_table(eval_metrics)

    knowledge_section = ""
    if "knowledge_eval" in train_metrics:
        ke = train_metrics["knowledge_eval"]
        vp = train_metrics.get("version_ore_probes", {})
        knowledge_section = f"""## Native Zero-LLM Minecraft Knowledge & Adaptive Thought Chain

- **Knowledge Samples:** {train_metrics.get("knowledge_samples", "N/A"):,} native tensor probes (`ore_y`, `tech_tree`, `block_tier`, `adaptive_cot`)
- **Adaptive Reflex/Think Mode Accuracy:** `{ke.get("think_mode_acc", "N/A")}`
- **4-Step Symbolic Thought Chain (`PlanToken`) Accuracy:** `{ke.get("thought_chain_acc", "N/A")}`
- **Cross-Version Ore Direction Accuracy:** `{ke.get("ore_dir_acc", "N/A")}` (`ore_y_mae_blocks`: `{ke.get("ore_y_mae_blocks", "N/A")}`)
- **Tool Tier / Tech-Tree Prerequisite Accuracy:** `{ke.get("tool_tier_acc", "N/A")}` / `{ke.get("prereq_item_acc", "N/A")}`
- **Zero-LLM Version Ore Probes (Diamond / Coal Y):**
  - `1.21.1`: Diamond `{vp.get("1.21.1_diamond_ore_y", "N/A")}`, Coal `{vp.get("1.21.1_coal_ore_y", "N/A")}`
  - `1.16.5`: Diamond `{vp.get("1.16.5_diamond_ore_y", "N/A")}`, Coal `{vp.get("1.16.5_coal_ore_y", "N/A")}`
"""

    model_card = f"""---
license: mit
library_name: pytorch
tags:
  - minecraft
  - minetrce
  - moe
  - embodied-ai
  - reinforcement-learning
  - voxel
---

# {model_name}

**minetrce** is a native Minecraft embodied Skill-MoE policy trained **from scratch** on structured 3D voxel observations (`15x15x15` egocentric block grid), nearby entity vectors, player state, and structured GoalPackets via a headless Minecraft `1.21.1` Fabric + Carpet Mod bridge.

## Architecture (`MCSkillMoEPolicy`)

- **Total parameters:** {total_params:,} (~{total_params / 1e6:.2f}M)
- **Active stage:** `{ckpt.get("stage", "novice")}` (active experts: `activity_survival`, `building`; frozen/inactive future slots: `mechanics_farm`, `redstone`)
- **Inputs:** `15x15x15` block IDs (`Voxel3DEncoder`), up to 32 nearby entities (`EntitySetEncoder`), 14-dim self-state + hotbar + `GoalPacket` (`StateGoalEncoder`), 16-tick causal history (`TemporalBackbone` + 2 `SkillMoEBlock` layers)
- **Outputs:** 7 movement flags, discretized `dyaw` (11 bins) & `dpitch` (11 bins), `attack_mine`, `use_place`, `hotbar_slot`, and value head.

## Training Summary

- **Dataset:** `kenaa/minetrce-datasets` (`novice_{version}`, {total_steps:,} survival ticks across 5 novice tasks)
- **Training time:** {train_metrics.get("elapsed_s", "N/A")}s (`bf16`)
- **Best validation loss:** `{best_val}`
- **Validation yaw bin accuracy:** `{yaw_acc}`

{knowledge_section}
{bench_section}
"""
    (stage_dir / "README.md").write_text(model_card, encoding="utf-8")
    return stage_dir


def stage_dataset_release(
    dataset_repo_name: str,
    stage: str,
    version: str,
    sft_path: Path,
    ore_rules_path: Path,
    vocab_path: Path,
    trajectories_path: Path,
) -> Path:
    stage_dir = STAGING_ROOT / dataset_repo_name
    knowledge_dir = stage_dir / "knowledge"
    vocab_dir = stage_dir / "vocab"
    traj_dir = stage_dir / "trajectories" / f"{stage}_{version}"

    knowledge_dir.mkdir(parents=True, exist_ok=True)
    vocab_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(sft_path, knowledge_dir / sft_path.name)
    shutil.copy2(ore_rules_path, knowledge_dir / ore_rules_path.name)
    shutil.copy2(vocab_path, vocab_dir / vocab_path.name)
    shutil.copy2(trajectories_path, traj_dir / f"{stage}_dataset.npz")

    for extra_sub, extra_path in (
        ("novice_v1", MC_AI_ROOT / "data" / "trajectories" / "novice_dataset.npz"),
        ("novice_v2", MC_AI_ROOT / "data" / "trajectories" / "novice_v2_dataset.npz"),
        ("novice_v3", MC_AI_ROOT / "data" / "trajectories" / "novice_v3_dataset.npz"),
        ("veteran_v1", MC_AI_ROOT / "data" / "trajectories" / "veteran_v1_dataset.npz"),
        ("master_v1", MC_AI_ROOT / "data" / "trajectories" / "master_v1_dataset.npz"),
    ):
        if extra_path.is_file() and extra_sub != f"{stage}_{version}":
            d = stage_dir / "trajectories" / extra_sub
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(extra_path, d / extra_path.name)

    dataset_card = f"""---
license: mit
tags:
  - minecraft
  - minetrce
  - trajectories
  - sft
  - voxel
---

# {dataset_repo_name}

Official training datasets for the **minetrce** Minecraft AI project.

## Contents

- `knowledge/mc_knowledge_sft.jsonl`: 625 deterministic, non-hallucinated SFT records generated from `PrismarineJS/minecraft-data` (`1.16.5`, `1.18.2`, `1.20.4`, `1.21.1`) and vanilla ore distribution rules, plus Commander `GoalPacket` routing examples.
- `knowledge/ore_rules_by_version.json`: Cross-version vanilla ore height/distribution rules (`1.16.5` vs `1.18+..1.21.1`).
- `vocab/vocab_1_21_1.json`: Canonical integer token tables for Minecraft `1.21.1` blocks (1,062), items (1,335), entities (132), and biomes (66).
- `trajectories/novice_v1/`: 40 headless Minecraft `1.21.1` survival trajectories (3,818 ticks).
- `trajectories/novice_v2/`: 100 multi-angle headless Minecraft `1.21.1` survival trajectories with true 3D voxel/entity grounding (no target coordinate cheat on `chop_tree`, `mine_ore`, `combat`).
- `trajectories/novice_v3/`: 60 trajectories with 6-neighbor Anti-Xray surface occlusion + 8-chunk surface radar (`32x32`).
- `trajectories/veteran_v1/`: 36 Veteran trajectories (`nether_hazard`, `mob_farm_base`, `house_wall_2layer`) with Anti-Xray + 8-chunk surface radar.
- `trajectories/master_v1/`: 36 Master trajectories (`redstone_circuit`, `redstone_piston_gate`, `end_crystal_combat`) with Anti-Xray + 8-chunk surface radar.
"""
    (stage_dir / "README.md").write_text(dataset_card, encoding="utf-8")
    return stage_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and publish minetrce assets to Hugging Face Hub.")
    parser.add_argument("--owner", type=str, default="kenaa")
    parser.add_argument("--stage", type=str, default="novice")
    parser.add_argument("--version", type=str, default="v2")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--train-metrics", type=Path, default=None)
    parser.add_argument("--eval-metrics", type=Path, default=None)
    parser.add_argument("--trajectories", type=Path, default=None)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ver = args.version
    is_novice_v1 = (args.stage == "novice" and ver == "v1")
    ckpt_path = args.ckpt or (
        MC_AI_ROOT / "checkpoints" / ("mc_novice_v1.pt" if is_novice_v1 else f"minetrce-{args.stage}-{ver}.pt")
    )
    train_metrics_path = args.train_metrics or (
        MC_AI_ROOT / "checkpoints" / ("novice_train_metrics.json" if is_novice_v1 else f"{args.stage}_{ver}_train_metrics.json")
    )
    eval_metrics_path = args.eval_metrics or (
        MC_AI_ROOT / "checkpoints" / ("novice_eval_metrics.json" if is_novice_v1 else f"{args.stage}_{ver}_eval_metrics.json")
    )
    trajectories_path = args.trajectories or (
        MC_AI_ROOT / "data" / "trajectories" / ("novice_dataset.npz" if is_novice_v1 else f"{args.stage}_{ver}_dataset.npz")
    )

    model_name = f"minetrce-{args.stage}-{ver}"
    model_repo = f"{args.owner}/{model_name}"
    dataset_name = "minetrce-datasets"
    dataset_repo = f"{args.owner}/{dataset_name}"

    model_stage = stage_model_release(
        model_name=model_name,
        version=ver,
        ckpt_path=ckpt_path,
        vocab_path=MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json",
        train_metrics_path=train_metrics_path,
        eval_metrics_path=eval_metrics_path,
    )
    dataset_stage = stage_dataset_release(
        dataset_repo_name=dataset_name,
        stage=args.stage,
        version=ver,
        sft_path=MC_AI_ROOT / "data" / "processed" / "mc_knowledge_sft.jsonl",
        ore_rules_path=MC_AI_ROOT / "data" / "processed" / "ore_rules_by_version.json",
        vocab_path=MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json",
        trajectories_path=trajectories_path,
    )

    vis_flag = ["--private"] if args.private else ["--public"]

    _run_hf(["repos", "create", model_repo, "--type", "model", "--exist-ok", *vis_flag], dry_run=args.dry_run)
    _run_hf(
        [
            "upload",
            model_repo,
            str(model_stage),
            ".",
            "--type",
            "model",
            "--commit-message",
            f"Release {model_name} (from-scratch 22.65M Skill-MoE)",
        ],
        dry_run=args.dry_run,
    )

    _run_hf(["repos", "create", dataset_repo, "--type", "dataset", "--exist-ok", *vis_flag], dry_run=args.dry_run)
    _run_hf(
        [
            "upload",
            dataset_repo,
            str(dataset_stage),
            ".",
            "--type",
            "dataset",
            "--commit-message",
            f"Upload minetrce {ver} knowledge SFT and {args.stage} trajectories",
        ],
        dry_run=args.dry_run,
    )

    print(f"[Done] Model:   https://huggingface.co/{model_repo}")
    print(f"[Done] Dataset: https://huggingface.co/datasets/{dataset_repo}")


if __name__ == "__main__":
    main()
