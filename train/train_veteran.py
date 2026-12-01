"""Progressive Skill-MoE training for minetrce-veteran (freezes building, activates mechanics_farm)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from mc_ai.models.mc_moe_policy import MCPolicyConfig, MCSkillMoEPolicy
from mc_ai.train.train_novice_from_scratch import NoviceSequenceDataset, compute_losses


def main() -> None:
    parser = argparse.ArgumentParser(description="Progressive Veteran Skill-MoE training.")
    parser.add_argument("--novice-ckpt", type=Path, required=True)
    parser.add_argument("--veteran-data", type=Path, required=True)
    parser.add_argument("--novice-replay-data", type=Path, default=None)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--out", type=Path, default=Path("minetrce-veteran-v1.pt"))
    parser.add_argument("--metrics-out", type=Path, default=Path("veteran_v1_train_metrics.json"))
    args = parser.parse_args()

    torch.manual_seed(77)
    np.random.seed(77)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    use_amp = use_bf16 or use_fp16
    print(f"[Veteran Init] Device={device}, bf16={use_bf16}, fp16={use_fp16}")

    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    ckpt = torch.load(args.novice_ckpt, map_location="cpu", weights_only=False)
    cfg = MCPolicyConfig(**ckpt["config"])

    policy = MCSkillMoEPolicy(cfg).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.set_stage("veteran")  # Freezes building expert, activates mechanics_farm
    param_info = policy.count_parameters()
    print("[Veteran Model] Param info (building frozen):", param_info)

    vet_npz = np.load(args.veteran_data)
    vet_arrays = {k: vet_npz[k] for k in vet_npz.files}
    vet_eps = sorted({int(x) for x in np.unique(vet_arrays["episode_id"])})
    rng = np.random.default_rng(77)
    rng.shuffle(vet_eps)
    val_cnt = max(1, int(len(vet_eps) * 0.12))
    vet_val_eps = set(vet_eps[:val_cnt])
    vet_train_eps = set(vet_eps[val_cnt:])

    vet_train_ds = NoviceSequenceDataset(vet_arrays, vet_train_eps, seq_len=args.seq_len, stride=2)
    vet_val_ds = NoviceSequenceDataset(vet_arrays, vet_val_eps, seq_len=args.seq_len, stride=4)

    train_datasets = [vet_train_ds]
    replay_steps = 0
    if args.novice_replay_data and args.novice_replay_data.is_file():
        nov_npz = np.load(args.novice_replay_data)
        nov_arrays = {k: nov_npz[k] for k in nov_npz.files}
        nov_eps = sorted({int(x) for x in np.unique(nov_arrays["episode_id"])})
        rng.shuffle(nov_eps)
        replay_eps = set(nov_eps[: max(5, int(len(nov_eps) * 0.2))])
        nov_replay_ds = NoviceSequenceDataset(nov_arrays, replay_eps, seq_len=args.seq_len, stride=4)
        train_datasets.append(nov_replay_ds)
        replay_steps = len(nov_replay_ds)

    train_ds = ConcatDataset(train_datasets) if len(train_datasets) > 1 else vet_train_ds
    print(f"[Veteran Data] vet_train={len(vet_train_ds)}, novice_replay={replay_steps}, vet_val={len(vet_val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(vet_val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    atk_pos = max(1.0, float((vet_arrays["act_attack"] == 1).sum()))
    atk_neg = max(1.0, float((vet_arrays["act_attack"] == 0).sum()))
    attack_weights = torch.tensor([1.0, min(6.0, atk_neg / atk_pos)], device=device)

    use_pos = max(1.0, float((vet_arrays["act_use"] == 1).sum()))
    use_neg = max(1.0, float((vet_arrays["act_use"] == 0).sum()))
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
                    "stage": "veteran",
                    "config": cfg.__dict__,
                    "vocab_sizes": vocab["sizes"],
                    "model_state_dict": policy.state_dict(),
                    "best_val_loss": best_val,
                    "epoch": epoch,
                },
                args.out,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"[Vet Epoch {epoch:02d}/{args.epochs}] train={avg_tr:.4f} val={avg_val:.4f} val_yaw_acc={yaw_acc:.3f}")

    elapsed = round(time.perf_counter() - t0, 2)
    metrics_payload = {
        "device": str(device),
        "bf16": use_bf16,
        "fp16": use_fp16,
        "elapsed_s": elapsed,
        "total_steps": int(len(vet_arrays["episode_id"])),
        "train_windows": len(train_ds),
        "val_windows": len(vet_val_ds),
        "param_info": param_info,
        "best_val_loss": round(best_val, 4),
        "final_val_yaw_acc": round(history[-1]["val_yaw_acc"], 4) if history else 0.0,
        "history": history,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[Veteran Done] Saved {args.out} in {elapsed}s (best_val={best_val:.4f})")


if __name__ == "__main__":
    main()
