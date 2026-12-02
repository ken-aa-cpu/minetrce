"""Native MC Skill-MoE Policy Network (3D Voxels + Entities + State/Goal -> Actions)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mc_ai.spec.observation_action_spec import (
    ENTITY_FEAT_DIM,
    HOTBAR_SIZE,
    NUM_DPITCH_BINS,
    NUM_DYAW_BINS,
    NUM_HOTBAR_ACTIONS,
    NUM_MOVEMENT_FLAGS,
    NUM_ORE_DIRS,
    NUM_PLAN_TOKENS,
    NUM_TOOL_TIERS,
    RADAR_SIZE,
    SELF_STATE_DIM,
    SkillExpert,
    THOUGHT_CHAIN_LEN,
    UNK_TOKEN_ID,
    VOXEL_SIZE,
)

EXPERT_NAMES: Tuple[str, ...] = (
    "activity_survival",
    "building",
    "mechanics_farm",
    "redstone",
)


@dataclass
class MCPolicyConfig:
    block_vocab_size: int = 1200
    item_vocab_size: int = 1500
    entity_vocab_size: int = 200
    biome_vocab_size: int = 80
    d_model: int = 384
    voxel_embed_dim: int = 48
    n_heads: int = 6
    n_temporal_layers: int = 4
    n_moe_layers: int = 2
    num_experts: int = 4
    expert_ffn_mult: int = 4
    top_k_experts: int = 2
    max_seq_len: int = 64
    dropout: float = 0.1
    goal_bias_weight: float = 2.0
    num_goal_types: int = 12
    num_versions: int = 8
    num_plan_tokens: int = NUM_PLAN_TOKENS
    thought_chain_len: int = THOUGHT_CHAIN_LEN
    use_semantic_tags: bool = False
    block_semantic_dim: int = 16
    item_semantic_dim: int = 12
    semantic_id_dropout: float = 0.0

    @classmethod
    def foundation_a100(
        cls,
        block_vocab_size: int = 1200,
        item_vocab_size: int = 1500,
        entity_vocab_size: int = 200,
        biome_vocab_size: int = 80,
    ) -> "MCPolicyConfig":
        """~60M–75M params Foundation Policy for Colab Pro A100 training with cross-version semantic tags."""
        return cls(
            block_vocab_size=block_vocab_size,
            item_vocab_size=item_vocab_size,
            entity_vocab_size=entity_vocab_size,
            biome_vocab_size=biome_vocab_size,
            d_model=512,
            voxel_embed_dim=48,
            n_heads=8,
            n_temporal_layers=6,
            n_moe_layers=3,
            num_experts=4,
            expert_ffn_mult=4,
            top_k_experts=2,
            max_seq_len=32,
            use_semantic_tags=True,
            semantic_id_dropout=0.15,
        )

    @classmethod
    def novice_small(
        cls,
        block_vocab_size: int = 1200,
        item_vocab_size: int = 1500,
        entity_vocab_size: int = 200,
        biome_vocab_size: int = 80,
    ) -> "MCPolicyConfig":
        """~20M–24M params total; trains quickly on Colab A100/L4 and runs >20 Hz on RTX 4050 6GB."""
        return cls(
            block_vocab_size=block_vocab_size,
            item_vocab_size=item_vocab_size,
            entity_vocab_size=entity_vocab_size,
            biome_vocab_size=biome_vocab_size,
            d_model=384,
            voxel_embed_dim=48,
            n_heads=6,
            n_temporal_layers=4,
            n_moe_layers=2,
            num_experts=4,
            expert_ffn_mult=4,
            top_k_experts=2,
        )


class Voxel3DEncoder(nn.Module):
    """Encodes a (B, 15, 15, 15) integer voxel grid into compact spatial patch tokens."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        d_model: int,
        use_semantic_tags: bool = False,
        block_semantic_dim: int = 16,
        semantic_id_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_semantic_tags = use_semantic_tags
        self.semantic_id_dropout = semantic_id_dropout
        self.block_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if use_semantic_tags:
            self.register_buffer(
                "block_semantic_table",
                torch.zeros(vocab_size, block_semantic_dim, dtype=torch.float32),
            )
        in_ch = embed_dim + (block_semantic_dim if use_semantic_tags else 0)
        self.stem = nn.Sequential(
            # 15x15x15 -> 8x8x8
            nn.Conv3d(in_ch, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            # 8x8x8 -> 4x4x4
            nn.Conv3d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 192),
            nn.GELU(),
            # 4x4x4 -> 2x2x2 (8 spatial region tokens)
            nn.Conv3d(192, d_model, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 8, d_model) * 0.02)
        self.pool_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        voxels: torch.Tensor,
        voxel_semantics: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # voxels: (N, 15, 15, 15)
        if self.use_semantic_tags:
            sem = voxel_semantics if voxel_semantics is not None else self.block_semantic_table[voxels]
            vox_ids = voxels
            if self.training and self.semantic_id_dropout > 0.0:
                drop_mask = (torch.rand_like(voxels, dtype=torch.float32) < self.semantic_id_dropout) & (voxels != 0)
                vox_ids = torch.where(drop_mask, torch.full_like(voxels, UNK_TOKEN_ID), voxels)
            emb = torch.cat([self.block_embed(vox_ids), sem], dim=-1)
        else:
            emb = self.block_embed(voxels)  # (N, 15, 15, 15, E)
        x = emb.permute(0, 4, 1, 2, 3).contiguous()  # (N, C, D, H, W)
        x = self.stem(x)  # (N, d_model, 2, 2, 2)
        tokens = x.flatten(2).transpose(1, 2) + self.pos_embed  # (N, 8, d_model)
        return self.pool_proj(tokens.mean(dim=1))  # (N, d_model)


class Radar2DEncoder(nn.Module):
    """Encodes the 8-chunk surface radar (32x32 grid of height, surface block, biome)."""

    def __init__(self, block_vocab_size: int, biome_vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.block_embed = nn.Embedding(block_vocab_size, 24, padding_idx=0)
        self.biome_embed = nn.Embedding(biome_vocab_size, 8, padding_idx=0)
        in_ch = 24 + 8 + 1
        self.stem = nn.Sequential(
            # 32x32 -> 16x16
            nn.Conv2d(in_ch, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            # 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            # 8x8 -> 4x4
            nn.Conv2d(128, d_model, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        radar_height: torch.Tensor,
        radar_blocks: torch.Tensor,
        radar_biomes: torch.Tensor,
    ) -> torch.Tensor:
        # Inputs: (N, 32, 32)
        b_emb = self.block_embed(radar_blocks).permute(0, 3, 1, 2)
        bio_emb = self.biome_embed(radar_biomes).permute(0, 3, 1, 2)
        h = radar_height.unsqueeze(1)
        x = torch.cat([b_emb, bio_emb, h], dim=1).contiguous()
        feat = self.stem(x).mean(dim=(2, 3))  # (N, d_model)
        return self.out_proj(feat)


class EntitySetEncoder(nn.Module):
    """Permutation-invariant Transformer encoder over up to MAX_ENTITIES nearby entities."""

    def __init__(self, entity_vocab_size: int, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.type_embed = nn.Embedding(entity_vocab_size, 32, padding_idx=0)
        cont_dim = ENTITY_FEAT_DIM - 1  # excluding type_id
        self.in_proj = nn.Sequential(
            nn.Linear(32 + cont_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.empty_token = nn.Parameter(torch.randn(1, d_model) * 0.02)

    def forward(
        self,
        entity_types: torch.Tensor,
        entity_feats: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> torch.Tensor:
        # entity_types: (N, K), entity_feats: (N, K, 11), entity_mask: (N, K) True=valid
        n_batch = entity_types.shape[0]
        emb = self.type_embed(entity_types)
        x = self.in_proj(torch.cat([emb, entity_feats], dim=-1))

        has_any = entity_mask.any(dim=1)
        out = self.empty_token.expand(n_batch, -1).clone()
        if has_any.any():
            valid_x = x[has_any]
            valid_mask = entity_mask[has_any]
            # TransformerEncoder expects src_key_padding_mask=True for padded positions
            encoded = self.encoder(valid_x, src_key_padding_mask=~valid_mask)
            weights = valid_mask.unsqueeze(-1).float()
            pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            out[has_any] = pooled
        return out


class StateGoalEncoder(nn.Module):
    """Encodes player self_state, hotbar items/counts, and Commander GoalPacket."""

    def __init__(self, cfg: MCPolicyConfig) -> None:
        super().__init__()
        self.use_semantic_tags = cfg.use_semantic_tags
        self.semantic_id_dropout = cfg.semantic_id_dropout
        self.item_embed = nn.Embedding(cfg.item_vocab_size, 32, padding_idx=0)
        self.block_embed = nn.Embedding(cfg.block_vocab_size, 32, padding_idx=0)
        self.entity_embed = nn.Embedding(cfg.entity_vocab_size, 32, padding_idx=0)
        self.goal_type_embed = nn.Embedding(cfg.num_goal_types, 32)
        self.version_embed = nn.Embedding(cfg.num_versions, 16)

        if self.use_semantic_tags:
            self.register_buffer(
                "block_semantic_table",
                torch.zeros(cfg.block_vocab_size, cfg.block_semantic_dim, dtype=torch.float32),
            )
            self.register_buffer(
                "item_semantic_table",
                torch.zeros(cfg.item_vocab_size, cfg.item_semantic_dim, dtype=torch.float32),
            )

        hb_sem_dim = cfg.item_semantic_dim if self.use_semantic_tags else 0
        g_sem_dim = (cfg.item_semantic_dim + cfg.block_semantic_dim) if self.use_semantic_tags else 0
        hotbar_in_dim = HOTBAR_SIZE * (32 + 1 + hb_sem_dim)
        in_dim = SELF_STATE_DIM + hotbar_in_dim + (32 * 4 + 16 + 3 + g_sem_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

    def _maybe_dropout_ids(self, ids: torch.Tensor) -> torch.Tensor:
        if self.training and self.semantic_id_dropout > 0.0:
            drop_mask = (torch.rand_like(ids, dtype=torch.float32) < self.semantic_id_dropout) & (ids != 0)
            return torch.where(drop_mask, torch.full_like(ids, UNK_TOKEN_ID), ids)
        return ids

    def forward(
        self,
        self_state: torch.Tensor,
        hotbar_items: torch.Tensor,
        hotbar_counts: torch.Tensor,
        goal_type: torch.Tensor,
        goal_target_item: torch.Tensor,
        goal_target_block: torch.Tensor,
        goal_target_entity: torch.Tensor,
        goal_rel_xyz: torch.Tensor,
        mc_version_id: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_semantic_tags:
            hb_sem = self.item_semantic_table[hotbar_items]
            gi_sem = self.item_semantic_table[goal_target_item]
            gb_sem = self.block_semantic_table[goal_target_block]
            hb_ids = self._maybe_dropout_ids(hotbar_items)
            gi_ids = self._maybe_dropout_ids(goal_target_item)
            gb_ids = self._maybe_dropout_ids(goal_target_block)
            hb_emb = self.item_embed(hb_ids)
            hb_feat = torch.cat([hb_emb, hotbar_counts.unsqueeze(-1), hb_sem], dim=-1).flatten(1)
            g_parts = [
                self.goal_type_embed(goal_type),
                self.item_embed(gi_ids),
                gi_sem,
                self.block_embed(gb_ids),
                gb_sem,
                self.entity_embed(goal_target_entity),
                self.version_embed(mc_version_id),
                goal_rel_xyz,
            ]
        else:
            hb_emb = self.item_embed(hotbar_items)  # (N, 9, 32)
            hb_feat = torch.cat([hb_emb, hotbar_counts.unsqueeze(-1)], dim=-1).flatten(1)
            g_parts = [
                self.goal_type_embed(goal_type),
                self.item_embed(goal_target_item),
                self.block_embed(goal_target_block),
                self.entity_embed(goal_target_entity),
                self.version_embed(mc_version_id),
                goal_rel_xyz,
            ]

        g_feat = torch.cat(g_parts, dim=-1)
        return self.proj(torch.cat([self_state, hb_feat, g_feat], dim=-1))


class ExpertFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SkillMoEBlock(nn.Module):
    """Modular Skill-MoE layer with explicit freeze/unfreeze and active-expert masking."""

    def __init__(self, cfg: MCPolicyConfig) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = min(cfg.top_k_experts, cfg.num_experts)
        self.goal_bias_weight = cfg.goal_bias_weight

        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=cfg.d_model,
            num_heads=cfg.n_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.router = nn.Linear(cfg.d_model, cfg.num_experts)
        self.experts = nn.ModuleList(
            [
                ExpertFFN(cfg.d_model, cfg.d_model * cfg.expert_ffn_mult, cfg.dropout)
                for _ in range(cfg.num_experts)
            ]
        )
        self.register_buffer(
            "active_expert_mask",
            torch.ones(cfg.num_experts, dtype=torch.bool),
        )

    def set_active_experts(self, expert_indices: Sequence[int]) -> None:
        mask = torch.zeros(self.num_experts, dtype=torch.bool, device=self.active_expert_mask.device)
        for idx in expert_indices:
            mask[int(idx)] = True
        self.active_expert_mask.copy_(mask)

    def freeze_experts(self, expert_indices: Iterable[int]) -> None:
        for idx in expert_indices:
            for p in self.experts[int(idx)].parameters():
                p.requires_grad = False

    def unfreeze_experts(self, expert_indices: Iterable[int]) -> None:
        for idx in expert_indices:
            for p in self.experts[int(idx)].parameters():
                p.requires_grad = True

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        preferred_expert: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self-attention
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + attn_out

        # Modular Skill-MoE FFN
        h2 = self.norm2(x)
        logits = self.router(h2)  # (B, T, E)
        if preferred_expert is not None:
            # preferred_expert: (B, T), -1 means auto routing
            valid_pref = preferred_expert >= 0
            if valid_pref.any():
                bias = torch.zeros_like(logits)
                clamped = preferred_expert.clamp(min=0, max=self.num_experts - 1)
                bias.scatter_(-1, clamped.unsqueeze(-1), self.goal_bias_weight)
                logits = logits + bias * valid_pref.unsqueeze(-1).float()

        logits = logits.masked_fill(~self.active_expert_mask.view(1, 1, -1), -1e9)
        active_count = int(self.active_expert_mask.sum().item())
        k = max(1, min(self.top_k, active_count))

        top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
        top_weights = F.softmax(top_vals, dim=-1)  # (B, T, k)

        dense_weights = torch.zeros_like(logits, dtype=top_weights.dtype)
        dense_weights.scatter_(-1, top_idx, top_weights)

        moe_out = torch.zeros_like(h2)
        for e_idx, expert in enumerate(self.experts):
            if not bool(self.active_expert_mask[e_idx]):
                continue
            w = dense_weights[..., e_idx].unsqueeze(-1).to(h2.dtype)
            if (w > 0).any():
                moe_out = moe_out + w * expert(h2)

        return x + moe_out, dense_weights


class MCSkillMoEPolicy(nn.Module):
    """End-to-end Native MC Skill-MoE Policy mapping structured observations to tick actions."""

    def __init__(self, cfg: Optional[MCPolicyConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or MCPolicyConfig.novice_small()

        self.voxel_encoder = Voxel3DEncoder(
            self.cfg.block_vocab_size,
            self.cfg.voxel_embed_dim,
            self.cfg.d_model,
            use_semantic_tags=self.cfg.use_semantic_tags,
            block_semantic_dim=self.cfg.block_semantic_dim,
            semantic_id_dropout=self.cfg.semantic_id_dropout,
        )
        self.radar_encoder = Radar2DEncoder(
            self.cfg.block_vocab_size, self.cfg.biome_vocab_size, self.cfg.d_model
        )
        self.entity_encoder = EntitySetEncoder(
            self.cfg.entity_vocab_size, self.cfg.d_model, self.cfg.n_heads
        )
        self.state_goal_encoder = StateGoalEncoder(self.cfg)

        self.fusion = nn.Sequential(
            nn.Linear(self.cfg.d_model * 4, self.cfg.d_model),
            nn.LayerNorm(self.cfg.d_model),
            nn.GELU(),
        )
        self.time_pos_embed = nn.Parameter(
            torch.randn(1, self.cfg.max_seq_len, self.cfg.d_model) * 0.02
        )

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=self.cfg.d_model,
            nhead=self.cfg.n_heads,
            dim_feedforward=self.cfg.d_model * 4,
            dropout=self.cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_backbone = nn.TransformerEncoder(
            temporal_layer, num_layers=self.cfg.n_temporal_layers
        )
        self.moe_layers = nn.ModuleList(
            [SkillMoEBlock(self.cfg) for _ in range(self.cfg.n_moe_layers)]
        )
        self.out_norm = nn.LayerNorm(self.cfg.d_model)

        # Native Adaptive Internal Thought Chain (System 1 reflex vs System 2 symbolic PlanTokens)
        self.think_mode_head = nn.Linear(self.cfg.d_model, 2)  # 0=reflex, 1=think
        self.thought_chain_head = nn.Linear(
            self.cfg.d_model, self.cfg.thought_chain_len * self.cfg.num_plan_tokens
        )
        self.thought_embed = nn.Embedding(self.cfg.num_plan_tokens, self.cfg.d_model)
        self.thought_proj = nn.Linear(self.cfg.d_model, self.cfg.d_model)

        # Native MC Knowledge Heads (zero LLM dependency)
        self.ore_target_y_head = nn.Linear(self.cfg.d_model, 1)
        self.ore_dir_head = nn.Linear(self.cfg.d_model, NUM_ORE_DIRS)
        self.tool_tier_head = nn.Linear(self.cfg.d_model, NUM_TOOL_TIERS)
        self.prereq_item_head = nn.Linear(self.cfg.d_model, self.cfg.item_vocab_size)

        # Multi-head action decoders (conditioned by adaptive thought gate)
        self.movement_head = nn.Linear(self.cfg.d_model, NUM_MOVEMENT_FLAGS)
        self.dyaw_head = nn.Linear(self.cfg.d_model, NUM_DYAW_BINS)
        self.dpitch_head = nn.Linear(self.cfg.d_model, NUM_DPITCH_BINS)
        self.attack_head = nn.Linear(self.cfg.d_model, 2)
        self.use_head = nn.Linear(self.cfg.d_model, 2)
        self.hotbar_head = nn.Linear(self.cfg.d_model, NUM_HOTBAR_ACTIONS)
        self.value_head = nn.Linear(self.cfg.d_model, 1)

    def set_stage(self, stage: str) -> None:
        """Configure active and frozen experts for progressive Novice -> Veteran -> Master training."""
        stage_lower = stage.lower()
        if stage_lower == "novice":
            self.set_active_experts([SkillExpert.ACTIVITY_SURVIVAL, SkillExpert.BUILDING])
            self.unfreeze_experts([SkillExpert.ACTIVITY_SURVIVAL, SkillExpert.BUILDING])
        elif stage_lower == "veteran":
            self.set_active_experts(
                [SkillExpert.ACTIVITY_SURVIVAL, SkillExpert.BUILDING, SkillExpert.MECHANICS_FARM]
            )
            self.freeze_experts([SkillExpert.BUILDING])
            self.unfreeze_experts([SkillExpert.ACTIVITY_SURVIVAL, SkillExpert.MECHANICS_FARM])
        elif stage_lower == "master":
            self.set_active_experts(
                [
                    SkillExpert.ACTIVITY_SURVIVAL,
                    SkillExpert.BUILDING,
                    SkillExpert.MECHANICS_FARM,
                    SkillExpert.REDSTONE,
                ]
            )
            self.freeze_experts([SkillExpert.BUILDING])
            self.unfreeze_experts([SkillExpert.ACTIVITY_SURVIVAL, SkillExpert.MECHANICS_FARM, SkillExpert.REDSTONE])
        else:
            raise ValueError(f"Unknown stage '{stage}', expected 'novice', 'veteran', or 'master'.")

    def set_active_experts(self, expert_indices: Sequence[int]) -> None:
        for layer in self.moe_layers:
            layer.set_active_experts(expert_indices)

    def freeze_experts(self, expert_indices: Iterable[int]) -> None:
        idx_list = list(expert_indices)
        for layer in self.moe_layers:
            layer.freeze_experts(idx_list)

    def unfreeze_experts(self, expert_indices: Iterable[int]) -> None:
        idx_list = list(expert_indices)
        for layer in self.moe_layers:
            layer.unfreeze_experts(idx_list)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        expert_params = sum(
            sum(p.numel() for p in layer.experts.parameters()) for layer in self.moe_layers
        )
        return {
            "total_params": total,
            "trainable_params": trainable,
            "expert_params": expert_params,
            "backbone_params": total - expert_params,
        }

    def load_semantic_tables(self, block_sem: Any, item_sem: Any) -> None:
        """Load or hot-swap version-agnostic semantic tag tables into encoder buffers."""
        if not self.cfg.use_semantic_tags:
            return
        b_tensor = torch.as_tensor(block_sem, dtype=torch.float32, device=self.voxel_encoder.block_semantic_table.device)
        i_tensor = torch.as_tensor(item_sem, dtype=torch.float32, device=self.state_goal_encoder.item_semantic_table.device)
        nb = min(b_tensor.shape[0], self.voxel_encoder.block_semantic_table.shape[0])
        ni = min(i_tensor.shape[0], self.state_goal_encoder.item_semantic_table.shape[0])
        self.voxel_encoder.block_semantic_table[:nb].copy_(b_tensor[:nb])
        self.state_goal_encoder.block_semantic_table[:nb].copy_(b_tensor[:nb])
        self.state_goal_encoder.item_semantic_table[:ni].copy_(i_tensor[:ni])

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Accepts tensors of shape (B, T, ...) or (B, ...) which is promoted to T=1."""
        voxels = batch["voxels"]
        if voxels.ndim == 4:
            # Promote (B, 15, 15, 15) -> (B, 1, 15, 15, 15)
            promoted = {k: v.unsqueeze(1) for k, v in batch.items()}
            return self.forward(promoted)

        bsz, seq_len = voxels.shape[:2]
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.cfg.max_seq_len}")

        flat_voxels = voxels.reshape(bsz * seq_len, VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE)
        flat_ent_types = batch["entity_types"].reshape(bsz * seq_len, -1)
        flat_ent_feats = batch["entity_feats"].reshape(bsz * seq_len, -1, ENTITY_FEAT_DIM - 1)
        flat_ent_mask = batch["entity_mask"].reshape(bsz * seq_len, -1)

        flat_vox_sem = (
            batch["voxel_semantics"].reshape(bsz * seq_len, VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE, -1)
            if "voxel_semantics" in batch
            else None
        )
        vox_feat = self.voxel_encoder(flat_voxels, voxel_semantics=flat_vox_sem)
        if "radar_blocks" in batch:
            radar_feat = self.radar_encoder(
                batch["radar_height"].reshape(bsz * seq_len, RADAR_SIZE, RADAR_SIZE),
                batch["radar_blocks"].reshape(bsz * seq_len, RADAR_SIZE, RADAR_SIZE),
                batch["radar_biomes"].reshape(bsz * seq_len, RADAR_SIZE, RADAR_SIZE),
            )
        else:
            radar_feat = torch.zeros_like(vox_feat)
        ent_feat = self.entity_encoder(flat_ent_types, flat_ent_feats, flat_ent_mask)
        sg_feat = self.state_goal_encoder(
            batch["self_state"].reshape(bsz * seq_len, SELF_STATE_DIM),
            batch["hotbar_items"].reshape(bsz * seq_len, HOTBAR_SIZE),
            batch["hotbar_counts"].reshape(bsz * seq_len, HOTBAR_SIZE),
            batch["goal_type"].reshape(bsz * seq_len),
            batch["goal_target_item"].reshape(bsz * seq_len),
            batch["goal_target_block"].reshape(bsz * seq_len),
            batch["goal_target_entity"].reshape(bsz * seq_len),
            batch["goal_rel_xyz"].reshape(bsz * seq_len, 3),
            batch["mc_version_id"].reshape(bsz * seq_len),
        )

        step_tokens = self.fusion(torch.cat([vox_feat, radar_feat, ent_feat, sg_feat], dim=-1))
        step_tokens = step_tokens.reshape(bsz, seq_len, self.cfg.d_model)
        step_tokens = step_tokens + self.time_pos_embed[:, :seq_len, :]

        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=step_tokens.device),
            diagonal=1,
        )
        # Note: nn.TransformerEncoderLayer uses float additive mask where -inf masks future tokens
        hidden = self.temporal_backbone(step_tokens, mask=causal_mask)

        preferred = batch.get("preferred_expert")
        if preferred is not None:
            preferred = preferred.reshape(bsz, seq_len)

        routing_weights_list: List[torch.Tensor] = []
        for moe_layer in self.moe_layers:
            hidden, rw = moe_layer(hidden, attn_mask=causal_mask, preferred_expert=preferred)
            routing_weights_list.append(rw)

        hidden = self.out_norm(hidden)

        # Native Adaptive Internal Thought Chain
        think_mode_logits = self.think_mode_head(hidden)  # (B, T, 2)
        thought_chain_logits = self.thought_chain_head(hidden).view(
            bsz, seq_len, self.cfg.thought_chain_len, self.cfg.num_plan_tokens
        )
        # Soft-embed predicted plan tokens and gate by P(mode == think)
        thought_probs = F.softmax(thought_chain_logits, dim=-1)  # (B, T, L_chain, P)
        thought_vec = torch.matmul(thought_probs, self.thought_embed.weight).mean(dim=2)  # (B, T, D)
        think_gate = F.softmax(think_mode_logits, dim=-1)[..., 1:2]  # (B, T, 1)
        hidden_act = hidden + think_gate * self.thought_proj(thought_vec)

        return {
            "movement_logits": self.movement_head(hidden_act),
            "dyaw_logits": self.dyaw_head(hidden_act),
            "dpitch_logits": self.dpitch_head(hidden_act),
            "attack_logits": self.attack_head(hidden_act),
            "use_logits": self.use_head(hidden_act),
            "hotbar_logits": self.hotbar_head(hidden_act),
            "value": self.value_head(hidden).squeeze(-1),
            "routing_weights": torch.stack(routing_weights_list, dim=1),  # (B, L_moe, T, E)
            "think_mode_logits": think_mode_logits,
            "thought_chain_logits": thought_chain_logits,
            "ore_target_y_pred": self.ore_target_y_head(hidden).squeeze(-1),
            "ore_dir_logits": self.ore_dir_head(hidden),
            "tool_tier_logits": self.tool_tier_head(hidden),
            "prereq_item_logits": self.prereq_item_head(hidden),
        }


def _make_dummy_batch(bsz: int = 2, seq_len: int = 8, device: torch.device | str = "cpu") -> Dict[str, torch.Tensor]:
    return {
        "voxels": torch.randint(0, 500, (bsz, seq_len, VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE), device=device),
        "radar_height": torch.randn(bsz, seq_len, RADAR_SIZE, RADAR_SIZE, device=device),
        "radar_blocks": torch.randint(0, 500, (bsz, seq_len, RADAR_SIZE, RADAR_SIZE), device=device),
        "radar_biomes": torch.randint(0, 60, (bsz, seq_len, RADAR_SIZE, RADAR_SIZE), device=device),
        "entity_types": torch.randint(0, 50, (bsz, seq_len, 32), device=device),
        "entity_feats": torch.randn(bsz, seq_len, 32, ENTITY_FEAT_DIM - 1, device=device),
        "entity_mask": torch.ones(bsz, seq_len, 32, dtype=torch.bool, device=device),
        "self_state": torch.randn(bsz, seq_len, SELF_STATE_DIM, device=device),
        "hotbar_items": torch.randint(0, 100, (bsz, seq_len, HOTBAR_SIZE), device=device),
        "hotbar_counts": torch.rand(bsz, seq_len, HOTBAR_SIZE, device=device),
        "goal_type": torch.randint(0, 9, (bsz, seq_len), device=device),
        "goal_target_item": torch.randint(0, 100, (bsz, seq_len), device=device),
        "goal_target_block": torch.randint(0, 100, (bsz, seq_len), device=device),
        "goal_target_entity": torch.randint(0, 50, (bsz, seq_len), device=device),
        "goal_rel_xyz": torch.randn(bsz, seq_len, 3, device=device),
        "mc_version_id": torch.zeros((bsz, seq_len), dtype=torch.long, device=device),
        "preferred_expert": torch.full((bsz, seq_len), -1, dtype=torch.long, device=device),
    }


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = MCPolicyConfig.novice_small()
    policy = MCSkillMoEPolicy(cfg).to(dev)
    policy.set_stage("novice")
    print("Novice param counts:", policy.count_parameters())

    policy.set_stage("veteran")
    print("Veteran param counts (building frozen):", policy.count_parameters())

    policy.eval()
    step_batch = _make_dummy_batch(bsz=1, seq_len=16, device=dev)
    with torch.no_grad():
        for _ in range(3):
            _ = policy(step_batch)
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            out = policy(step_batch)
        elapsed = (time.perf_counter() - t0) / iters * 1000.0
    print(f"Device={dev}, T=16 single-step latency={elapsed:.2f} ms, movement_logits={tuple(out['movement_logits'].shape)}")
