"""Train MCSkillMoEPolicy from scratch on Novice trajectories (Colab Pro L4/A100 or local)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from mc_ai.models.mc_moe_policy import MCPolicyConfig, MCSkillMoEPolicy


class NoviceSequenceDataset(Dataset):
    """Slices flat trajectory arrays into non-crossing sequence windows of length seq_len."""

    def __init__(
        self,
        arrays: Dict[str, np.ndarray],
        episode_ids: set[int],
        seq_len: int = 16,
        stride: int = 2,
    ) -> None:
        self.arrays = arrays
        self.seq_len = seq_len
        self.windows: List[Tuple[int, int]] = []

        ep_arr = arrays["episode_id"]
        n = len(ep_arr)
        start = 0
        while start < n:
            ep = int(ep_arr[start])
            end = start
            while end < n and int(ep_arr[end]) == ep:
                end += 1
            if ep in episode_ids and (end - start) >= seq_len:
                for idx in range(start, end - seq_len + 1, stride):
                    self.windows.append((idx, idx + seq_len))
                last_start = end - seq_len
                if not self.windows or self.windows[-1][0] != last_start:
                    self.windows.append((last_start, end))
            start = end

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        s, e = self.windows[index]
        item: Dict[str, torch.Tensor] = {
            "voxels": torch.from_numpy(self.arrays["voxels"][s:e]).long(),
            "entity_types": torch.from_numpy(self.arrays["entity_types"][s:e]).long(),
            "entity_feats": torch.from_numpy(self.arrays["entity_feats"][s:e]).float(),
            "entity_mask": torch.from_numpy(self.arrays["entity_mask"][s:e]).bool(),
            "self_state": torch.from_numpy(self.arrays["self_state"][s:e]).float(),
            "hotbar_items": torch.from_numpy(self.arrays["hotbar_items"][s:e]).long(),
            "hotbar_counts": torch.from_numpy(self.arrays["hotbar_counts"][s:e]).float(),
            "goal_type": torch.from_numpy(self.arrays["goal_type"][s:e]).long(),
            "goal_target_item": torch.from_numpy(self.arrays["goal_target_item"][s:e]).long(),
            "goal_target_block": torch.from_numpy(self.arrays["goal_target_block"][s:e]).long(),
            "goal_target_entity": torch.from_numpy(self.arrays["goal_target_entity"][s:e]).long(),
            "goal_rel_xyz": torch.from_numpy(self.arrays["goal_rel_xyz"][s:e]).float(),
            "mc_version_id": torch.from_numpy(self.arrays["mc_version_id"][s:e]).long(),
            "preferred_expert": torch.from_numpy(self.arrays["preferred_expert"][s:e]).long(),
            "act_movement": torch.from_numpy(self.arrays["act_movement"][s:e]).float(),
            "act_dyaw": torch.from_numpy(self.arrays["act_dyaw"][s:e]).long(),
            "act_dpitch": torch.from_numpy(self.arrays["act_dpitch"][s:e]).long(),
            "act_attack": torch.from_numpy(self.arrays["act_attack"][s:e]).long(),
            "act_use": torch.from_numpy(self.arrays["act_use"][s:e]).long(),
            "act_hotbar": torch.from_numpy(self.arrays["act_hotbar"][s:e]).long(),
        }
        if "radar_blocks" in self.arrays:
            item["radar_height"] = torch.from_numpy(self.arrays["radar_height"][s:e]).float()
            item["radar_blocks"] = torch.from_numpy(self.arrays["radar_blocks"][s:e]).long()
            item["radar_biomes"] = torch.from_numpy(self.arrays["radar_biomes"][s:e]).long()
        return item


def compute_losses(
    out: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    attack_weights: torch.Tensor,
    use_weights: torch.Tensor,
    movement_pos_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    loss_move = F.binary_cross_entropy_with_logits(
        out["movement_logits"],
        batch["act_movement"],
        pos_weight=movement_pos_weight,
    )
    loss_yaw = F.cross_entropy(out["dyaw_logits"].flatten(0, 1), batch["act_dyaw"].flatten())
    loss_pitch = F.cross_entropy(out["dpitch_logits"].flatten(0, 1), batch["act_dpitch"].flatten())
    loss_atk = F.cross_entropy(
        out["attack_logits"].flatten(0, 1),
        batch["act_attack"].flatten(),
        weight=attack_weights,
    )
    loss_use = F.cross_entropy(
        out["use_logits"].flatten(0, 1),
        batch["act_use"].flatten(),
        weight=use_weights,
    )
    loss_hb = F.cross_entropy(out["hotbar_logits"].flatten(0, 1), batch["act_hotbar"].flatten())

    # Auxiliary router supervision guiding Skill-MoE toward preferred_expert
    pref = batch["preferred_expert"]  # (B, T)
    valid_pref = pref >= 0
    loss_router = torch.tensor(0.0, device=pref.device)
    if valid_pref.any():
        # routing_weights: (B, L_moe, T, E) -> mean over MoE layers -> (B, T, E)
        rw = out["routing_weights"].mean(dim=1).clamp(min=1e-6)
        log_rw = torch.log(rw)
        loss_router = F.nll_loss(log_rw[valid_pref], pref[valid_pref])

    total = loss_move + loss_yaw + loss_pitch + 0.8 * loss_atk + 0.8 * loss_use + 0.5 * loss_hb + 0.2 * loss_router
    metrics = {
        "total": float(total.item()),
        "move": float(loss_move.item()),
        "yaw": float(loss_yaw.item()),
        "pitch": float(loss_pitch.item()),
        "atk": float(loss_atk.item()),
        "use": float(loss_use.item()),
        "router": float(loss_router.item()),
    }
    return total, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MCSkillMoEPolicy from scratch on Novice trajectories.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=Path, default=Path("mc_novice_v1.pt"))
    parser.add_argument("--metrics-out", type=Path, default=Path("novice_train_metrics.json"))
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    use_amp = use_bf16 or use_fp16
    print(f"[Init] Device={device}, bf16={use_bf16}, fp16={use_fp16}")

    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    npz = np.load(args.data)
    arrays = {k: npz[k] for k in npz.files}

    unique_eps = sorted({int(x) for x in np.unique(arrays["episode_id"])})
    rng = np.random.default_rng(42)
    rng.shuffle(unique_eps)
    val_count = max(1, int(len(unique_eps) * 0.1))
    val_eps = set(unique_eps[:val_count])
    train_eps = set(unique_eps[val_count:])

    train_ds = NoviceSequenceDataset(arrays, train_eps, seq_len=args.seq_len, stride=2)
    val_ds = NoviceSequenceDataset(arrays, val_eps, seq_len=args.seq_len, stride=4)
    print(f"[Data] Total steps={len(arrays['episode_id'])}, train_windows={len(train_ds)}, val_windows={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    cfg = MCPolicyConfig.novice_small(
        block_vocab_size=vocab["sizes"]["blocks"],
        item_vocab_size=vocab["sizes"]["items"],
        entity_vocab_size=vocab["sizes"]["entities"],
        biome_vocab_size=vocab["sizes"]["biomes"],
    )
    policy = MCSkillMoEPolicy(cfg).to(device)
    policy.set_stage("novice")
    param_info = policy.count_parameters()
    print("[Model] From-scratch MCSkillMoEPolicy:", param_info)

    atk_pos = max(1.0, float((arrays["act_attack"] == 1).sum()))
    atk_neg = max(1.0, float((arrays["act_attack"] == 0).sum()))
    attack_weights = torch.tensor([1.0, min(6.0, atk_neg / atk_pos)], device=device)

    use_pos = max(1.0, float((arrays["act_use"] == 1).sum()))
    use_neg = max(1.0, float((arrays["act_use"] == 0).sum()))
    use_weights = torch.tensor([1.0, min(8.0, use_neg / use_pos)], device=device)

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_val = float("inf")
    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        policy.train()
        tr_loss = 0.0
        tr_steps = 0
        for batch in train_loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = policy(batch_dev)
                loss, _ = compute_losses(out, batch_dev, attack_weights, use_weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item())
            tr_steps += 1
        scheduler.step()

        policy.eval()
        val_loss = 0.0
        val_steps = 0
        yaw_correct = 0
        yaw_total = 0
        with torch.no_grad():
            for batch in val_loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = policy(batch_dev)
                    loss, _ = compute_losses(out, batch_dev, attack_weights, use_weights)
                val_loss += float(loss.item())
                val_steps += 1
                pred_yaw = out["dyaw_logits"].argmax(dim=-1)
                yaw_correct += int((pred_yaw == batch_dev["act_dyaw"]).sum().item())
                yaw_total += int(pred_yaw.numel())

        avg_tr = tr_loss / max(1, tr_steps)
        avg_val = val_loss / max(1, val_steps)
        yaw_acc = yaw_correct / max(1, yaw_total)
        history.append({"epoch": epoch, "train_loss": avg_tr, "val_loss": avg_val, "val_yaw_acc": yaw_acc})

        if avg_val < best_val:
            best_val = avg_val
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "stage": "novice",
                    "config": cfg.__dict__,
                    "vocab_sizes": vocab["sizes"],
                    "model_state_dict": policy.state_dict(),
                    "best_val_loss": best_val,
                    "epoch": epoch,
                },
                args.out,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"[Epoch {epoch:02d}/{args.epochs}] train={avg_tr:.4f} val={avg_val:.4f} val_yaw_acc={yaw_acc:.3f}")

    elapsed = time.perf_counter() - t0
    metrics_payload = {
        "device": str(device),
        "bf16": use_bf16,
        "elapsed_s": round(elapsed, 2),
        "total_steps": int(len(arrays["episode_id"])),
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "param_info": param_info,
        "best_val_loss": round(best_val, 4),
        "final_val_yaw_acc": round(history[-1]["val_yaw_acc"], 4) if history else 0.0,
        "history": history,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[Done] Saved best checkpoint to {args.out} in {elapsed:.1f}s (best_val={best_val:.4f})")


if __name__ == "__main__":
    main()
