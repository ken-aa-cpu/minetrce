"""Jointly train minetrce-novice-v4 on Native MC Knowledge + Internal Thought Chain + Embodied Skills."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from mc_ai.models.mc_moe_policy import MCPolicyConfig, MCSkillMoEPolicy
from mc_ai.spec.observation_action_spec import GoalType, PlanToken, SkillExpert
from mc_ai.train.train_novice_from_scratch import NoviceSequenceDataset, compute_losses

MC_AI_ROOT = Path(__file__).resolve().parents[1]


class NativeKnowledgeDataset(Dataset):
    """Single-step (T=1) native MC knowledge & Thought Chain tensor dataset."""

    def __init__(self, arrays: Dict[str, np.ndarray], indices: np.ndarray) -> None:
        self.arrays = arrays
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        i = int(self.indices[idx])
        return {
            "voxels": torch.from_numpy(self.arrays["voxels"][i]).unsqueeze(0).long(),
            "radar_height": torch.from_numpy(self.arrays["radar_height"][i]).unsqueeze(0).float(),
            "radar_blocks": torch.from_numpy(self.arrays["radar_blocks"][i]).unsqueeze(0).long(),
            "radar_biomes": torch.from_numpy(self.arrays["radar_biomes"][i]).unsqueeze(0).long(),
            "entity_types": torch.from_numpy(self.arrays["entity_types"][i]).unsqueeze(0).long(),
            "entity_feats": torch.from_numpy(self.arrays["entity_feats"][i]).unsqueeze(0).float(),
            "entity_mask": torch.from_numpy(self.arrays["entity_mask"][i]).unsqueeze(0).bool(),
            "self_state": torch.from_numpy(self.arrays["self_state"][i]).unsqueeze(0).float(),
            "hotbar_items": torch.from_numpy(self.arrays["hotbar_items"][i]).unsqueeze(0).long(),
            "hotbar_counts": torch.from_numpy(self.arrays["hotbar_counts"][i]).unsqueeze(0).float(),
            "goal_type": torch.tensor([int(self.arrays["goal_type"][i])], dtype=torch.long),
            "goal_target_item": torch.tensor([int(self.arrays["goal_target_item"][i])], dtype=torch.long),
            "goal_target_block": torch.tensor([int(self.arrays["goal_target_block"][i])], dtype=torch.long),
            "goal_target_entity": torch.tensor([int(self.arrays["goal_target_entity"][i])], dtype=torch.long),
            "goal_rel_xyz": torch.from_numpy(self.arrays["goal_rel_xyz"][i]).unsqueeze(0).float(),
            "mc_version_id": torch.tensor([int(self.arrays["mc_version_id"][i])], dtype=torch.long),
            "preferred_expert": torch.tensor([int(self.arrays["preferred_expert"][i])], dtype=torch.long),
            "k_think_mode": torch.tensor(int(self.arrays["k_think_mode"][i]), dtype=torch.long),
            "k_thought_chain": torch.from_numpy(self.arrays["k_thought_chain"][i]).long(),
            "k_ore_target_y": torch.tensor(float(self.arrays["k_ore_target_y"][i]), dtype=torch.float32),
            "k_ore_dir": torch.tensor(int(self.arrays["k_ore_dir"][i]), dtype=torch.long),
            "k_tool_tier": torch.tensor(int(self.arrays["k_tool_tier"][i]), dtype=torch.long),
            "k_prereq_item": torch.tensor(int(self.arrays["k_prereq_item"][i]), dtype=torch.long),
        }


def compute_knowledge_loss(out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    loss = torch.tensor(0.0, device=out["think_mode_logits"].device)

    tm_tgt = batch["k_think_mode"]
    tm_mask = tm_tgt >= 0
    if tm_mask.any():
        loss = loss + 1.0 * F.cross_entropy(out["think_mode_logits"][tm_mask, 0], tm_tgt[tm_mask])

    tc_tgt = batch["k_thought_chain"]  # (B, 4)
    tc_mask = tc_tgt >= 0
    if tc_mask.any():
        logits_tc = out["thought_chain_logits"][:, 0]  # (B, 4, 24)
        loss = loss + 1.2 * F.cross_entropy(logits_tc[tc_mask], tc_tgt[tc_mask])

    oy_tgt = batch["k_ore_target_y"]
    oy_mask = oy_tgt >= 0.0
    if oy_mask.any():
        loss = loss + 12.0 * F.smooth_l1_loss(out["ore_target_y_pred"][oy_mask, 0], oy_tgt[oy_mask])

    od_tgt = batch["k_ore_dir"]
    od_mask = od_tgt >= 0
    if od_mask.any():
        loss = loss + 1.2 * F.cross_entropy(out["ore_dir_logits"][od_mask, 0], od_tgt[od_mask])

    tt_tgt = batch["k_tool_tier"]
    tt_mask = tt_tgt >= 0
    if tt_mask.any():
        loss = loss + 1.0 * F.cross_entropy(out["tool_tier_logits"][tt_mask, 0], tt_tgt[tt_mask])

    pr_tgt = batch["k_prereq_item"]
    pr_mask = pr_tgt >= 0
    if pr_mask.any():
        loss = loss + 1.5 * F.cross_entropy(out["prereq_item_logits"][pr_mask, 0], pr_tgt[pr_mask])

    return loss


@torch.no_grad()
def evaluate_knowledge(
    policy: MCSkillMoEPolicy,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Dict[str, float]:
    policy.eval()
    stats = {
        "tm_ok": 0, "tm_n": 0,
        "tc_ok": 0, "tc_n": 0,
        "od_ok": 0, "od_n": 0,
        "tt_ok": 0, "tt_n": 0,
        "pr_ok": 0, "pr_n": 0,
        "oy_err_sum": 0.0, "oy_n": 0,
    }
    for batch in val_loader:
        b = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = policy(b)

        m = b["k_think_mode"] >= 0
        if m.any():
            stats["tm_ok"] += int((out["think_mode_logits"][m, 0].argmax(-1) == b["k_think_mode"][m]).sum().item())
            stats["tm_n"] += int(m.sum().item())

        m = b["k_thought_chain"] >= 0
        if m.any():
            stats["tc_ok"] += int((out["thought_chain_logits"][:, 0][m].argmax(-1) == b["k_thought_chain"][m]).sum().item())
            stats["tc_n"] += int(m.sum().item())

        m = b["k_ore_dir"] >= 0
        if m.any():
            stats["od_ok"] += int((out["ore_dir_logits"][m, 0].argmax(-1) == b["k_ore_dir"][m]).sum().item())
            stats["od_n"] += int(m.sum().item())

        m = b["k_tool_tier"] >= 0
        if m.any():
            stats["tt_ok"] += int((out["tool_tier_logits"][m, 0].argmax(-1) == b["k_tool_tier"][m]).sum().item())
            stats["tt_n"] += int(m.sum().item())

        m = b["k_prereq_item"] >= 0
        if m.any():
            stats["pr_ok"] += int((out["prereq_item_logits"][m, 0].argmax(-1) == b["k_prereq_item"][m]).sum().item())
            stats["pr_n"] += int(m.sum().item())

        m = b["k_ore_target_y"] >= 0.0
        if m.any():
            pred_y = out["ore_target_y_pred"][m, 0] * 384.0 - 64.0
            true_y = b["k_ore_target_y"][m] * 384.0 - 64.0
            stats["oy_err_sum"] += float((pred_y - true_y).abs().sum().item())
            stats["oy_n"] += int(m.sum().item())

    return {
        "think_mode_acc": round(stats["tm_ok"] / max(1, stats["tm_n"]), 4),
        "thought_chain_acc": round(stats["tc_ok"] / max(1, stats["tc_n"]), 4),
        "ore_dir_acc": round(stats["od_ok"] / max(1, stats["od_n"]), 4),
        "tool_tier_acc": round(stats["tt_ok"] / max(1, stats["tt_n"]), 4),
        "prereq_item_acc": round(stats["pr_ok"] / max(1, stats["pr_n"]), 4),
        "ore_y_mae_blocks": round(stats["oy_err_sum"] / max(1, stats["oy_n"]), 2),
    }


@torch.no_grad()
def probe_version_ore_levels(policy: MCSkillMoEPolicy, vocab: Dict[str, dict], device: torch.device) -> Dict[str, float]:
    policy.eval()
    b_vocab = vocab["blocks"]["token_to_id"]
    air_id = b_vocab["air"]
    results: Dict[str, float] = {}
    for ver_name, ver_id in (("1.21.1", 0), ("1.16.5", 3)):
        for ore_name in ("coal_ore", "diamond_ore"):
            batch = {
                "voxels": torch.full((1, 1, 15, 15, 15), air_id, dtype=torch.long, device=device),
                "radar_height": torch.zeros((1, 1, 32, 32), dtype=torch.float32, device=device),
                "radar_blocks": torch.zeros((1, 1, 32, 32), dtype=torch.long, device=device),
                "radar_biomes": torch.zeros((1, 1, 32, 32), dtype=torch.long, device=device),
                "entity_types": torch.zeros((1, 1, 32), dtype=torch.long, device=device),
                "entity_feats": torch.zeros((1, 1, 32, 11), dtype=torch.float32, device=device),
                "entity_mask": torch.zeros((1, 1, 32), dtype=torch.bool, device=device),
                "self_state": torch.zeros((1, 1, 14), dtype=torch.float32, device=device),
                "hotbar_items": torch.zeros((1, 1, 9), dtype=torch.long, device=device),
                "hotbar_counts": torch.zeros((1, 1, 9), dtype=torch.float32, device=device),
                "goal_type": torch.tensor([[int(GoalType.MINE_ORE)]], dtype=torch.long, device=device),
                "goal_target_item": torch.zeros((1, 1), dtype=torch.long, device=device),
                "goal_target_block": torch.tensor([[b_vocab[ore_name]]], dtype=torch.long, device=device),
                "goal_target_entity": torch.zeros((1, 1), dtype=torch.long, device=device),
                "goal_rel_xyz": torch.zeros((1, 1, 3), dtype=torch.float32, device=device),
                "mc_version_id": torch.tensor([[ver_id]], dtype=torch.long, device=device),
                "preferred_expert": torch.tensor([[int(SkillExpert.ACTIVITY_SURVIVAL)]], dtype=torch.long, device=device),
            }
            out = policy(batch)
            pred_y = float(out["ore_target_y_pred"][0, 0].item()) * 384.0 - 64.0
            results[f"{ver_name}_{ore_name}_y"] = round(pred_y, 1)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Jointly train minetrce-novice-v4 with native knowledge + CoT.")
    parser.add_argument("--base-ckpt", type=Path, default=MC_AI_ROOT / "checkpoints" / "minetrce-novice-v3.pt")
    parser.add_argument("--knowledge-data", type=Path, default=MC_AI_ROOT / "data" / "processed" / "native_mc_knowledge.npz")
    parser.add_argument("--traj-data", type=Path, default=MC_AI_ROOT / "data" / "trajectories" / "novice_v3_dataset.npz")
    parser.add_argument("--vocab", type=Path, default=MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--out", type=Path, default=MC_AI_ROOT / "checkpoints" / "minetrce-novice-v4.pt")
    parser.add_argument("--metrics-out", type=Path, default=MC_AI_ROOT / "checkpoints" / "novice_v4_train_metrics.json")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    use_amp = use_bf16 or use_fp16
    print(f"[v4 Init] Device={device}, bf16={use_bf16}, fp16={use_fp16}")

    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    base_ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg = MCPolicyConfig(**base_ckpt["config"])
    policy = MCSkillMoEPolicy(cfg).to(device)
    missing, unexpected = policy.load_state_dict(base_ckpt["model_state_dict"], strict=False)
    policy.set_stage("novice")
    print(f"[v4 Load] Loaded {args.base_ckpt.name} (new_heads={len(missing)}, unexpected={len(unexpected)})")

    # Knowledge dataset (90/10)
    k_npz = np.load(args.knowledge_data)
    k_arrays = {k: k_npz[k] for k in k_npz.files}
    n_k = len(k_arrays["goal_type"])
    perm = np.random.default_rng(42).permutation(n_k)
    n_k_val = max(100, int(n_k * 0.1))
    k_val_ds = NativeKnowledgeDataset(k_arrays, perm[:n_k_val])
    k_train_ds = NativeKnowledgeDataset(k_arrays, perm[n_k_val:])

    # Embodied trajectory dataset (90/10 by episode)
    t_npz = np.load(args.traj_data)
    t_arrays = {k: t_npz[k] for k in t_npz.files}
    eps = sorted({int(x) for x in np.unique(t_arrays["episode_id"])})
    np.random.default_rng(42).shuffle(eps)
    v_cnt = max(1, int(len(eps) * 0.1))
    t_val_ds = NoviceSequenceDataset(t_arrays, set(eps[:v_cnt]), seq_len=16, stride=4)
    t_train_ds = NoviceSequenceDataset(t_arrays, set(eps[v_cnt:]), seq_len=16, stride=2)

    k_train_loader = DataLoader(k_train_ds, batch_size=64, shuffle=True)
    k_val_loader = DataLoader(k_val_ds, batch_size=64, shuffle=False)
    t_train_loader = DataLoader(t_train_ds, batch_size=args.batch_size, shuffle=True)
    t_val_loader = DataLoader(t_val_ds, batch_size=args.batch_size, shuffle=False)

    atk_pos = max(1.0, float((t_arrays["act_attack"] == 1).sum()))
    atk_neg = max(1.0, float((t_arrays["act_attack"] == 0).sum()))
    attack_weights = torch.tensor([1.0, min(6.0, atk_neg / atk_pos)], device=device)
    use_pos = max(1.0, float((t_arrays["act_use"] == 1).sum()))
    use_neg = max(1.0, float((t_arrays["act_use"] == 0).sum()))
    use_weights = torch.tensor([1.0, min(8.0, use_neg / use_pos)], device=device)

    fast_prefixes = (
        "state_goal_encoder.",
        "think_mode_head.",
        "thought_chain_head.",
        "thought_embed.",
        "thought_proj.",
        "ore_target_y_head.",
        "ore_dir_head.",
        "tool_tier_head.",
        "prereq_item_head.",
    )
    fast_params = [
        p
        for name, p in policy.named_parameters()
        if p.requires_grad and name.startswith(fast_prefixes)
    ]
    slow_params = [
        p
        for name, p in policy.named_parameters()
        if p.requires_grad and not name.startswith(fast_prefixes)
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": fast_params, "lr": args.lr},
            {"params": slow_params, "lr": args.lr * 0.05},
        ],
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_score = -1e9
    t0 = time.perf_counter()
    last_k_eval: Dict[str, float] = {}
    last_traj_val = 0.0

    for epoch in range(1, args.epochs + 1):
        policy.train()
        k_iter = iter(k_train_loader)
        tr_k_loss = 0.0
        tr_t_loss = 0.0
        steps = 0

        for t_batch in t_train_loader:
            try:
                k_batch = next(k_iter)
            except StopIteration:
                k_iter = iter(k_train_loader)
                k_batch = next(k_iter)

            optimizer.zero_grad(set_to_none=True)
            t_dev = {k: v.to(device) for k, v in t_batch.items()}
            k_dev = {k: v.to(device) for k, v in k_batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_out = policy(t_dev)
                t_loss, _ = compute_losses(t_out, t_dev, attack_weights, use_weights)
                k_out = policy(k_dev)
                k_loss = compute_knowledge_loss(k_out, k_dev)
                total_loss = t_loss + 0.8 * k_loss
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_t_loss += float(t_loss.item())
            tr_k_loss += float(k_loss.item())
            steps += 1

        scheduler.step()

        last_k_eval = evaluate_knowledge(policy, k_val_loader, device, amp_dtype, use_amp)
        policy.eval()
        tv = 0.0
        with torch.no_grad():
            for t_batch in t_val_loader:
                t_dev = {k: v.to(device) for k, v in t_batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    t_out = policy(t_dev)
                    tl, _ = compute_losses(t_out, t_dev, attack_weights, use_weights)
                tv += float(tl.item())
        last_traj_val = tv / max(1, len(t_val_loader))

        # Combined score: knowledge accuracy - ore_y error - trajectory val loss
        score = (
            last_k_eval["ore_dir_acc"]
            + last_k_eval["think_mode_acc"]
            + last_k_eval["thought_chain_acc"]
            + last_k_eval["prereq_item_acc"]
            + last_k_eval["tool_tier_acc"]
            - 0.04 * last_k_eval["ore_y_mae_blocks"]
            - 0.6 * last_traj_val
        )
        if score >= best_score:
            best_score = score
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "stage": "novice",
                    "config": cfg.__dict__,
                    "vocab_sizes": vocab["sizes"],
                    "model_state_dict": policy.state_dict(),
                    "best_val_loss": round(last_traj_val, 4),
                    "knowledge_eval": last_k_eval,
                    "epoch": epoch,
                },
                args.out,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"[v4 Ep {epoch:02d}/{args.epochs}] traj_val={last_traj_val:.3f} "
                f"ore_dir={last_k_eval['ore_dir_acc']:.3f} y_mae={last_k_eval['ore_y_mae_blocks']:.1f} "
                f"tier={last_k_eval['tool_tier_acc']:.3f} prereq={last_k_eval['prereq_item_acc']:.3f} "
                f"think={last_k_eval['think_mode_acc']:.3f} chain={last_k_eval['thought_chain_acc']:.3f}"
            )

    elapsed = round(time.perf_counter() - t0, 2)
    best_ckpt = torch.load(args.out, map_location=device, weights_only=False)
    policy.load_state_dict(best_ckpt["model_state_dict"])
    probes = probe_version_ore_levels(policy, vocab, device)
    print("[v4 Zero-LLM Version Probes]", probes)

    metrics = {
        "device": str(device),
        "bf16": use_bf16,
        "elapsed_s": elapsed,
        "total_steps": int(len(t_arrays["episode_id"])),
        "knowledge_samples": int(n_k),
        "param_info": policy.count_parameters(),
        "best_val_loss": best_ckpt["best_val_loss"],
        "knowledge_eval": best_ckpt["knowledge_eval"],
        "version_ore_probes": probes,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[v4 Done] Saved {args.out} in {elapsed}s")


if __name__ == "__main__":
    main()
