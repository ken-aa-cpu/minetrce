"""Colab Pro A100 Foundation Pretraining for minetrce-foundation-v1 (d_model=512, seq_len=32, semantic tags)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from mc_ai.models.mc_moe_policy import MCPolicyConfig, MCSkillMoEPolicy
from mc_ai.spec.observation_action_spec import GoalType, SkillExpert, UNK_TOKEN_ID, VOXEL_SIZE
from mc_ai.train.train_native_knowledge_policy import (
    NativeKnowledgeDataset,
    compute_knowledge_loss,
    evaluate_knowledge,
    probe_version_ore_levels,
)
from mc_ai.train.train_novice_from_scratch import compute_losses

MC_AI_ROOT = Path(__file__).resolve().parents[1]


class FoundationSequenceDataset(Dataset):
    """Slices trajectory arrays into seq_len windows, left-padding short episodes so none are dropped."""

    def __init__(
        self,
        arrays: Dict[str, np.ndarray],
        episode_ids: set[int],
        seq_len: int = 32,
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
            if ep in episode_ids:
                ep_len = end - start
                if ep_len >= seq_len:
                    for idx in range(start, end - seq_len + 1, stride):
                        self.windows.append((idx, idx + seq_len))
                    last_start = end - seq_len
                    if not self.windows or self.windows[-1][0] != last_start:
                        self.windows.append((last_start, end))
                elif ep_len > 0:
                    self.windows.append((start, end))
            start = end

    def __len__(self) -> int:
        return len(self.windows)

    def _slice_pad(self, arr: np.ndarray, s: int, e: int) -> np.ndarray:
        seg = arr[s:e]
        pad = self.seq_len - (e - s)
        if pad <= 0:
            return seg
        pad_block = np.repeat(seg[:1], pad, axis=0)
        return np.concatenate([pad_block, seg], axis=0)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        s, e = self.windows[index]
        pad = max(0, self.seq_len - (e - s))

        pref_arr = self._slice_pad(self.arrays["preferred_expert"], s, e).copy()
        if pad > 0:
            pref_arr[:pad] = -1

        item: Dict[str, torch.Tensor] = {
            "voxels": torch.from_numpy(self._slice_pad(self.arrays["voxels"], s, e)).long(),
            "entity_types": torch.from_numpy(self._slice_pad(self.arrays["entity_types"], s, e)).long(),
            "entity_feats": torch.from_numpy(self._slice_pad(self.arrays["entity_feats"], s, e)).float(),
            "entity_mask": torch.from_numpy(self._slice_pad(self.arrays["entity_mask"], s, e)).bool(),
            "self_state": torch.from_numpy(self._slice_pad(self.arrays["self_state"], s, e)).float(),
            "hotbar_items": torch.from_numpy(self._slice_pad(self.arrays["hotbar_items"], s, e)).long(),
            "hotbar_counts": torch.from_numpy(self._slice_pad(self.arrays["hotbar_counts"], s, e)).float(),
            "goal_type": torch.from_numpy(self._slice_pad(self.arrays["goal_type"], s, e)).long(),
            "goal_target_item": torch.from_numpy(self._slice_pad(self.arrays["goal_target_item"], s, e)).long(),
            "goal_target_block": torch.from_numpy(self._slice_pad(self.arrays["goal_target_block"], s, e)).long(),
            "goal_target_entity": torch.from_numpy(self._slice_pad(self.arrays["goal_target_entity"], s, e)).long(),
            "goal_rel_xyz": torch.from_numpy(self._slice_pad(self.arrays["goal_rel_xyz"], s, e)).float(),
            "mc_version_id": torch.from_numpy(self._slice_pad(self.arrays["mc_version_id"], s, e)).long(),
            "preferred_expert": torch.from_numpy(pref_arr).long(),
            "act_movement": torch.from_numpy(self._slice_pad(self.arrays["act_movement"], s, e)).float(),
            "act_dyaw": torch.from_numpy(self._slice_pad(self.arrays["act_dyaw"], s, e)).long(),
            "act_dpitch": torch.from_numpy(self._slice_pad(self.arrays["act_dpitch"], s, e)).long(),
            "act_attack": torch.from_numpy(self._slice_pad(self.arrays["act_attack"], s, e)).long(),
            "act_use": torch.from_numpy(self._slice_pad(self.arrays["act_use"], s, e)).long(),
            "act_hotbar": torch.from_numpy(self._slice_pad(self.arrays["act_hotbar"], s, e)).long(),
        }
        if "radar_blocks" in self.arrays:
            item["radar_height"] = torch.from_numpy(self._slice_pad(self.arrays["radar_height"], s, e)).float()
            item["radar_blocks"] = torch.from_numpy(self._slice_pad(self.arrays["radar_blocks"], s, e)).long()
            item["radar_biomes"] = torch.from_numpy(self._slice_pad(self.arrays["radar_biomes"], s, e)).long()
        return item


@torch.no_grad()
def probe_semantic_zero_shot(policy: MCSkillMoEPolicy, vocab: Dict[str, dict], device: torch.device) -> Dict[str, float]:
    """Compare action/routing stability when a known block ID is replaced with UNK_TOKEN_ID + explicit semantic tag."""
    policy.eval()
    b_vocab = vocab["blocks"]["token_to_id"]
    air_id = b_vocab["air"]
    log_id = b_vocab.get("oak_log", 2)

    voxels_known = torch.full((1, 1, VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), air_id, dtype=torch.long, device=device)
    voxels_known[0, 0, 7, 9, 7] = log_id

    voxels_unk = voxels_known.clone()
    voxels_unk[0, 0, 7, 9, 7] = UNK_TOKEN_ID

    sem_table = policy.voxel_encoder.block_semantic_table
    vox_sem = sem_table[voxels_known]  # (1, 1, 15, 15, 15, 16)

    base = {
        "radar_height": torch.zeros((1, 1, 32, 32), dtype=torch.float32, device=device),
        "radar_blocks": torch.zeros((1, 1, 32, 32), dtype=torch.long, device=device),
        "radar_biomes": torch.zeros((1, 1, 32, 32), dtype=torch.long, device=device),
        "entity_types": torch.zeros((1, 1, 32), dtype=torch.long, device=device),
        "entity_feats": torch.zeros((1, 1, 32, 11), dtype=torch.float32, device=device),
        "entity_mask": torch.zeros((1, 1, 32), dtype=torch.bool, device=device),
        "self_state": torch.zeros((1, 1, 14), dtype=torch.float32, device=device),
        "hotbar_items": torch.zeros((1, 1, 9), dtype=torch.long, device=device),
        "hotbar_counts": torch.zeros((1, 1, 9), dtype=torch.float32, device=device),
        "goal_type": torch.tensor([[int(GoalType.CHOP_TREE)]], dtype=torch.long, device=device),
        "goal_target_item": torch.zeros((1, 1), dtype=torch.long, device=device),
        "goal_target_block": torch.tensor([[log_id]], dtype=torch.long, device=device),
        "goal_target_entity": torch.zeros((1, 1), dtype=torch.long, device=device),
        "goal_rel_xyz": torch.tensor([[[0.0, 0.0, 2.0]]], dtype=torch.float32, device=device),
        "mc_version_id": torch.zeros((1, 1), dtype=torch.long, device=device),
        "preferred_expert": torch.tensor([[-1]], dtype=torch.long, device=device),
    }
    out_known = policy({**base, "voxels": voxels_known})
    out_unk = policy({**base, "voxels": voxels_unk, "voxel_semantics": vox_sem})

    dyaw_cos = F.cosine_similarity(out_known["dyaw_logits"][0, 0], out_unk["dyaw_logits"][0, 0], dim=-1).item()
    route_cos = F.cosine_similarity(
        out_known["routing_weights"][0, :, 0].mean(dim=0),
        out_unk["routing_weights"][0, :, 0].mean(dim=0),
        dim=-1,
    ).item()
    return {
        "unk_dyaw_cos": round(float(dyaw_cos), 4),
        "unk_route_cos": round(float(route_cos), 4),
    }


def load_trajectory_datasets(
    paths: Sequence[Path],
    seq_len: int,
    stride: int = 2,
    seed: int = 2026,
) -> Tuple[ConcatDataset, ConcatDataset, torch.Tensor, torch.Tensor, Dict[str, int]]:
    rng = np.random.default_rng(seed)
    train_sets: List[Dataset] = []
    val_sets: List[Dataset] = []
    atk_pos = atk_neg = use_pos = use_neg = 0.0
    per_file_steps: Dict[str, int] = {}

    for path in paths:
        npz = np.load(path)
        arrays = {k: npz[k] for k in npz.files}
        n_steps = int(len(arrays["episode_id"]))
        per_file_steps[path.name] = n_steps

        atk_pos += float((arrays["act_attack"] == 1).sum())
        atk_neg += float((arrays["act_attack"] == 0).sum())
        use_pos += float((arrays["act_use"] == 1).sum())
        use_neg += float((arrays["act_use"] == 0).sum())

        eps = sorted({int(x) for x in np.unique(arrays["episode_id"])})
        rng.shuffle(eps)
        val_cnt = max(1, int(len(eps) * 0.1))
        val_eps = set(eps[:val_cnt])
        train_eps = set(eps[val_cnt:]) if len(eps) > val_cnt else set(eps)

        train_sets.append(FoundationSequenceDataset(arrays, train_eps, seq_len=seq_len, stride=stride))
        val_sets.append(FoundationSequenceDataset(arrays, val_eps, seq_len=seq_len, stride=max(4, stride)))

    atk_w = torch.tensor([1.0, min(6.0, max(1.0, atk_neg) / max(1.0, atk_pos))])
    use_w = torch.tensor([1.0, min(8.0, max(1.0, use_neg) / max(1.0, use_pos))])
    return ConcatDataset(train_sets), ConcatDataset(val_sets), atk_w, use_w, per_file_steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Foundation Pretraining for minetrce-foundation-v1 (A100 / CUDA).")
    parser.add_argument(
        "--traj-data",
        type=Path,
        nargs="+",
        default=[
            MC_AI_ROOT / "data" / "trajectories" / "open_world_v1_dataset.npz",
            MC_AI_ROOT / "data" / "trajectories" / "novice_v3_dataset.npz",
            MC_AI_ROOT / "data" / "trajectories" / "veteran_v1_dataset.npz",
            MC_AI_ROOT / "data" / "trajectories" / "master_v1_dataset.npz",
        ],
    )
    parser.add_argument(
        "--knowledge-data",
        type=Path,
        default=MC_AI_ROOT / "data" / "processed" / "native_mc_knowledge.npz",
    )
    parser.add_argument(
        "--semantic-tables",
        type=Path,
        default=MC_AI_ROOT / "data" / "processed" / "semantic_tables_1_21_1.npz",
    )
    parser.add_argument("--vocab", type=Path, default=MC_AI_ROOT / "data" / "processed" / "vocab_1_21_1.json")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--k-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--knowledge-weight", type=float, default=0.8)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-batches-per-epoch", type=int, default=0)
    parser.add_argument("--out", type=Path, default=MC_AI_ROOT / "checkpoints" / "minetrce-foundation-v1.pt")
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=MC_AI_ROOT / "checkpoints" / "foundation_v1_train_metrics.json",
    )
    args = parser.parse_args()

    torch.manual_seed(2026)
    np.random.seed(2026)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    use_amp = use_bf16 or use_fp16
    print(f"[Foundation Init] Device={device}, bf16={use_bf16}, fp16={use_fp16}")

    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    cfg = MCPolicyConfig.foundation_a100(
        block_vocab_size=vocab["sizes"]["blocks"],
        item_vocab_size=vocab["sizes"]["items"],
        entity_vocab_size=vocab["sizes"]["entities"],
        biome_vocab_size=vocab["sizes"]["biomes"],
    )
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)

    policy = MCSkillMoEPolicy(cfg).to(device)
    policy.set_stage("master")  # All 4 Skill-MoE experts active & trainable from scratch
    policy.unfreeze_experts([int(e) for e in SkillExpert])

    sem_loaded = False
    if args.semantic_tables and args.semantic_tables.is_file():
        sem_npz = np.load(args.semantic_tables)
        policy.load_semantic_tables(sem_npz["block_semantics"], sem_npz["item_semantics"])
        sem_loaded = True
        print(
            f"[Semantic] Loaded tables: blocks={sem_npz['block_semantics'].shape}, "
            f"items={sem_npz['item_semantics'].shape}"
        )

    param_info = policy.count_parameters()
    print("[Foundation Model] Params:", param_info)

    traj_paths = [p for p in args.traj_data if p.is_file()]
    if not traj_paths:
        raise FileNotFoundError(f"No valid trajectory files found in {args.traj_data}")

    t_train_ds, t_val_ds, atk_w, use_w, per_file_steps = load_trajectory_datasets(
        traj_paths, seq_len=args.seq_len, stride=args.stride, seed=2026
    )
    attack_weights = atk_w.to(device)
    use_weights = use_w.to(device)

    k_npz = np.load(args.knowledge_data)
    k_arrays = {k: k_npz[k] for k in k_npz.files}
    n_k = len(k_arrays["goal_type"])
    perm = np.random.default_rng(2026).permutation(n_k)
    n_k_val = max(100, int(n_k * 0.1))
    k_val_ds = NativeKnowledgeDataset(k_arrays, perm[:n_k_val])
    k_train_ds = NativeKnowledgeDataset(k_arrays, perm[n_k_val:])

    print(
        f"[Foundation Data] files={per_file_steps}, train_windows={len(t_train_ds)}, "
        f"val_windows={len(t_val_ds)}, knowledge_train={len(k_train_ds)}"
    )

    pin_mem = device.type == "cuda"
    t_train_loader = DataLoader(t_train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False, pin_memory=pin_mem)
    t_val_loader = DataLoader(t_val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=pin_mem)
    k_train_loader = DataLoader(k_train_ds, batch_size=args.k_batch_size, shuffle=True, drop_last=False, pin_memory=pin_mem)
    k_val_loader = DataLoader(k_val_ds, batch_size=64, shuffle=False, drop_last=False, pin_memory=pin_mem)

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    warmup_epochs = max(1, min(3, args.epochs // 6))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_score = -1e9
    best_traj_val = float("inf")
    last_k_eval: Dict[str, float] = {}
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        policy.train()
        k_iter = iter(k_train_loader)
        tr_t_loss = 0.0
        tr_k_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, t_batch in enumerate(t_train_loader, start=1):
            if args.max_batches_per_epoch > 0 and b_idx > args.max_batches_per_epoch:
                break
            try:
                k_batch = next(k_iter)
            except StopIteration:
                k_iter = iter(k_train_loader)
                k_batch = next(k_iter)

            t_dev = {k: v.to(device) for k, v in t_batch.items()}
            k_dev = {k: v.to(device) for k, v in k_batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_out = policy(t_dev)
                loss_t, _ = compute_losses(t_out, t_dev, attack_weights, use_weights)
                k_out = policy(k_dev)
                loss_k = compute_knowledge_loss(k_out, k_dev)
                total = (loss_t + args.knowledge_weight * loss_k) / max(1, args.grad_accum_steps)

            scaler.scale(total).backward()
            if b_idx % max(1, args.grad_accum_steps) == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            tr_t_loss += float(loss_t.item())
            tr_k_loss += float(loss_k.item())
            steps += 1

        if steps % max(1, args.grad_accum_steps) != 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        # Validation
        policy.eval()
        val_t_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            for vb_idx, t_batch in enumerate(t_val_loader, start=1):
                if args.max_batches_per_epoch > 0 and vb_idx > max(2, args.max_batches_per_epoch // 2):
                    break
                t_dev = {k: v.to(device) for k, v in t_batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    t_out = policy(t_dev)
                    loss_t, _ = compute_losses(t_out, t_dev, attack_weights, use_weights)
                val_t_loss += float(loss_t.item())
                val_steps += 1

        avg_val_t = val_t_loss / max(1, val_steps)
        k_eval = evaluate_knowledge(policy, k_val_loader, device, amp_dtype, use_amp)
        last_k_eval = k_eval
        best_traj_val = min(best_traj_val, avg_val_t)

        score = (
            k_eval["think_mode_acc"]
            + k_eval["thought_chain_acc"]
            + k_eval["ore_dir_acc"]
            + k_eval["tool_tier_acc"]
            + k_eval["prereq_item_acc"]
            - 0.04 * k_eval["ore_y_mae_blocks"]
            - 0.6 * avg_val_t
        )
        if score > best_score:
            best_score = score
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "stage": "master",
                    "model_name": "minetrce-foundation-v1",
                    "config": cfg.__dict__,
                    "vocab_sizes": vocab["sizes"],
                    "semantic_tables_loaded": sem_loaded,
                    "model_state_dict": policy.state_dict(),
                    "epoch": epoch,
                    "traj_val_loss": round(avg_val_t, 4),
                    "knowledge_eval": k_eval,
                },
                args.out,
            )

        if epoch <= 2 or epoch % 3 == 0 or epoch == args.epochs:
            ep_s = time.perf_counter() - ep_t0
            print(
                f"[Epoch {epoch:02d}/{args.epochs}] ({ep_s:.1f}s) traj_tr={tr_t_loss / max(1, steps):.3f} "
                f"traj_val={avg_val_t:.3f} k_tr={tr_k_loss / max(1, steps):.3f} "
                f"chain={k_eval['thought_chain_acc']:.3f} oreY_mae={k_eval['ore_y_mae_blocks']:.2f}"
            )

    ver_probes = probe_version_ore_levels(policy, vocab, device)
    sem_probes = probe_semantic_zero_shot(policy, vocab, device)
    elapsed = time.perf_counter() - t0
    metrics = {
        "device": str(device),
        "bf16": use_bf16,
        "elapsed_s": round(elapsed, 2),
        "param_info": param_info,
        "per_file_steps": per_file_steps,
        "best_traj_val_loss": round(best_traj_val, 4),
        "knowledge_eval": last_k_eval,
        "version_probes": ver_probes,
        "semantic_zero_shot_probes": sem_probes,
    }
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Foundation Done]", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
