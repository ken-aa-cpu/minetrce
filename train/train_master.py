"""Progressive Skill-MoE training for minetrce-master-v1 (activates redstone, preserves Novice v4 + Veteran v1)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from mc_ai.models.mc_moe_policy import MCPolicyConfig, MCSkillMoEPolicy
from mc_ai.spec.observation_action_spec import SkillExpert
from mc_ai.train.train_native_knowledge_policy import probe_version_ore_levels
from mc_ai.train.train_novice_from_scratch import NoviceSequenceDataset, compute_losses


def _freeze_module(mod: nn.Module) -> None:
    for p in mod.parameters():
        p.requires_grad = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Progressive Master Skill-MoE training.")
    parser.add_argument("--novice-ckpt", type=Path, required=True)
    parser.add_argument("--veteran-ckpt", type=Path, default=None)
    parser.add_argument("--master-data", type=Path, required=True)
    parser.add_argument("--veteran-replay-data", type=Path, default=None)
    parser.add_argument("--novice-replay-data", type=Path, default=None)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=Path, default=Path("minetrce-master-v1.pt"))
    parser.add_argument("--metrics-out", type=Path, default=Path("master_v1_train_metrics.json"))
    args = parser.parse_args()

    torch.manual_seed(99)
    np.random.seed(99)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    use_amp = use_bf16 or use_fp16
    print(f"[Master Init] Device={device}, bf16={use_bf16}, fp16={use_fp16}")

    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    nov_ckpt = torch.load(args.novice_ckpt, map_location="cpu", weights_only=False)
    cfg = MCPolicyConfig(**nov_ckpt["config"])

    policy = MCSkillMoEPolicy(cfg).to(device)
    policy.load_state_dict(nov_ckpt["model_state_dict"], strict=True)

    # Copy Veteran mechanics_farm expert weights (experts.2) if provided
    if args.veteran_ckpt and args.veteran_ckpt.is_file():
        vet_ckpt = torch.load(args.veteran_ckpt, map_location="cpu", weights_only=False)
        vet_sd = vet_ckpt["model_state_dict"]
        cur_sd = policy.state_dict()
        copied = 0
        for k, v in vet_sd.items():
            if ".experts.2." in k and k in cur_sd:
                cur_sd[k] = v.to(device)
                copied += 1
        policy.load_state_dict(cur_sd, strict=True)
        print(f"[Master Merge] Copied {copied} mechanics_farm tensors from {args.veteran_ckpt.name}")

    policy.set_stage("master")  # Activates [0,1,2,3], freezes building
    policy.freeze_experts([SkillExpert.MECHANICS_FARM])

    # Freeze native zero-LLM knowledge + thought chain heads + version_embed
    for mod in (
        policy.think_mode_head,
        policy.thought_chain_head,
        policy.thought_embed,
        policy.thought_proj,
        policy.ore_target_y_head,
        policy.ore_dir_head,
        policy.tool_tier_head,
        policy.prereq_item_head,
        policy.state_goal_encoder.version_embed,
    ):
        _freeze_module(mod)

    param_info = policy.count_parameters()
    print("[Master Model] Param info (building+mechanics_farm+knowledge frozen):", param_info)

    m_npz = np.load(args.master_data)
    m_arrays = {k: m_npz[k] for k in m_npz.files}
    m_eps = sorted({int(x) for x in np.unique(m_arrays["episode_id"])})
    rng = np.random.default_rng(99)
    rng.shuffle(m_eps)
    val_cnt = max(1, int(len(m_eps) * 0.12))
    m_val_eps = set(m_eps[:val_cnt])
    m_train_eps = set(m_eps[val_cnt:])

    m_train_ds = NoviceSequenceDataset(m_arrays, m_train_eps, seq_len=args.seq_len, stride=2)
    m_val_ds = NoviceSequenceDataset(m_arrays, m_val_eps, seq_len=args.seq_len, stride=4)

    train_datasets = [m_train_ds]
    vet_replay_steps = 0
    if args.veteran_replay_data and args.veteran_replay_data.is_file():
        v_npz = np.load(args.veteran_replay_data)
        v_arrays = {k: v_npz[k] for k in v_npz.files}
        v_eps = sorted({int(x) for x in np.unique(v_arrays["episode_id"])})
        rng.shuffle(v_eps)
        v_rep_eps = set(v_eps[: max(4, int(len(v_eps) * 0.2))])
        v_rep_ds = NoviceSequenceDataset(v_arrays, v_rep_eps, seq_len=args.seq_len, stride=4)
        train_datasets.append(v_rep_ds)
        vet_replay_steps = len(v_rep_ds)

    nov_replay_steps = 0
    if args.novice_replay_data and args.novice_replay_data.is_file():
        n_npz = np.load(args.novice_replay_data)
        n_arrays = {k: n_npz[k] for k in n_npz.files}
        n_eps = sorted({int(x) for x in np.unique(n_arrays["episode_id"])})
        rng.shuffle(n_eps)
        n_rep_eps = set(n_eps[: max(4, int(len(n_eps) * 0.15))])
        n_rep_ds = NoviceSequenceDataset(n_arrays, n_rep_eps, seq_len=args.seq_len, stride=4)
        train_datasets.append(n_rep_ds)
        nov_replay_steps = len(n_rep_ds)

    train_ds = ConcatDataset(train_datasets) if len(train_datasets) > 1 else m_train_ds
    print(
        f"[Master Data] master_train={len(m_train_ds)}, vet_replay={vet_replay_steps}, "
        f"nov_replay={nov_replay_steps}, master_val={len(m_val_ds)}"
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(m_val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    atk_pos = max(1.0, float((m_arrays["act_attack"] == 1).sum()))
    atk_neg = max(1.0, float((m_arrays["act_attack"] == 0).sum()))
    attack_weights = torch.tensor([1.0, min(6.0, atk_neg / atk_pos)], device=device)

    use_pos = max(1.0, float((m_arrays["act_use"] == 1).sum()))
    use_neg = max(1.0, float((m_arrays["act_use"] == 0).sum()))
    use_weights = torch.tensor([1.0, min(8.0, use_neg / use_pos)], device=device)

    fast_substrings = (
        ".experts.3.",
        ".router.",
        "movement_head.",
        "dyaw_head.",
        "dpitch_head.",
        "attack_head.",
        "use_head.",
        "hotbar_head.",
        "value_head.",
    )
    fast_params = [
        p
        for name, p in policy.named_parameters()
        if p.requires_grad and any(s in name for s in fast_substrings)
    ]
    slow_params = [
        p
        for name, p in policy.named_parameters()
        if p.requires_grad and not any(s in name for s in fast_substrings)
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": fast_params, "lr": args.lr},
            {"params": slow_params, "lr": args.lr * 0.2},
        ],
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
        yaw_ok = 0
        yaw_tot = 0
        with torch.no_grad():
            for batch in val_loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = policy(batch_dev)
                    loss, _ = compute_losses(out, batch_dev, attack_weights, use_weights)
                val_loss += float(loss.item())
                val_steps += 1
                yaw_ok += int((out["dyaw_logits"].argmax(-1) == batch_dev["act_dyaw"]).sum().item())
                yaw_tot += int(batch_dev["act_dyaw"].numel())

        avg_tr = tr_loss / max(1, tr_steps)
        avg_val = val_loss / max(1, val_steps)
        yaw_acc = yaw_ok / max(1, yaw_tot)
        history.append({"epoch": epoch, "train_loss": round(avg_tr, 4), "val_loss": round(avg_val, 4), "val_yaw_acc": round(yaw_acc, 4)})
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"[Master Ep {epoch:02d}/{args.epochs}] train_loss={avg_tr:.4f} val_loss={avg_val:.4f} val_yaw_acc={yaw_acc:.4f}")

        if avg_val < best_val:
            best_val = avg_val
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "stage": "master",
                    "config": cfg.__dict__,
                    "vocab_sizes": vocab["sizes"],
                    "model_state_dict": policy.state_dict(),
                    "best_val_loss": round(best_val, 4),
                    "epoch": epoch,
                },
                args.out,
            )

    elapsed = round(time.perf_counter() - t0, 2)
    best_ckpt = torch.load(args.out, map_location=device, weights_only=False)
    policy.load_state_dict(best_ckpt["model_state_dict"])
    probes = probe_version_ore_levels(policy, vocab, device)
    print("[Master Zero-LLM Version Probes]", probes)

    metrics = {
        "device": str(device),
        "bf16": use_bf16,
        "fp16": use_fp16,
        "elapsed_s": elapsed,
        "total_steps": int(len(m_arrays["episode_id"])),
        "param_info": param_info,
        "best_val_loss": round(best_val, 4),
        "final_val_yaw_acc": history[-1]["val_yaw_acc"] if history else 0.0,
        "version_ore_probes": probes,
        "history": history,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[Master Done] Saved {args.out} in {elapsed}s (best_val_loss={best_val:.4f})")


if __name__ == "__main__":
    main()
