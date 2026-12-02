"""Canonical Observation, Goal, and Action schema shared between Fabric Mod and PyTorch Policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Sequence

import numpy as np

# Spatial observation constants (egocentric around player feet)
VOXEL_RADIUS: int = 7
VOXEL_SIZE: int = VOXEL_RADIUS * 2 + 1  # 15x15x15 = 3375 blocks
VOXEL_COUNT: int = VOXEL_SIZE ** 3

# 8-Chunk Surface Radar constants (32x32 grid, stride 8 = 256x256 blocks = +-8 chunks)
RADAR_SIZE: int = 32
RADAR_STRIDE: int = 8
RADAR_CELLS: int = RADAR_SIZE * RADAR_SIZE

MAX_ENTITIES: int = 32
# [type_id, dx, dy, dz, vx, vy, vz, yaw, pitch, health_norm, is_hostile, distance]
ENTITY_FEAT_DIM: int = 12

# [health, food, saturation, air, on_ground, in_water, in_lava,
#  yaw, pitch, y_level_norm, dim_id, selected_slot, time_of_day, is_raining]
SELF_STATE_DIM: int = 14

HOTBAR_SIZE: int = 9
MAX_INV_SUMMARY: int = 32

# Discretized camera delta bins (in degrees)
DYAW_BINS: tuple[float, ...] = (-45.0, -30.0, -15.0, -5.0, -2.0, 0.0, 2.0, 5.0, 15.0, 30.0, 45.0)
DPITCH_BINS: tuple[float, ...] = (-45.0, -30.0, -15.0, -5.0, -2.0, 0.0, 2.0, 5.0, 15.0, 30.0, 45.0)

MOVEMENT_KEYS: tuple[str, ...] = (
    "forward",
    "back",
    "left",
    "right",
    "jump",
    "sneak",
    "sprint",
)
NUM_MOVEMENT_FLAGS: int = len(MOVEMENT_KEYS)  # 7
NUM_DYAW_BINS: int = len(DYAW_BINS)  # 11
NUM_DPITCH_BINS: int = len(DPITCH_BINS)  # 11
NUM_HOTBAR_ACTIONS: int = HOTBAR_SIZE + 1  # 0 = keep current, 1..9 = select slot 0..8

# Special token IDs in canonical vocab (1 = <unk> / <occluded> when Anti-Xray surface culling is enabled)
PAD_TOKEN_ID: int = 0
UNK_TOKEN_ID: int = 1
OCCLUDED_TOKEN_ID: int = UNK_TOKEN_ID


class GoalType(IntEnum):
    """High-level subgoal types dispatched by the LLM Commander."""

    EXPLORE = 0
    CHOP_TREE = 1
    MINE_ORE = 2
    COMBAT = 3
    BUILD_BLUEPRINT = 4
    CRAFT = 5
    EAT = 6
    GO_TO = 7
    SURVIVE = 8


class SkillExpert(IntEnum):
    """Modular Skill-MoE expert indices in the Native MC Policy."""

    ACTIVITY_SURVIVAL = 0
    BUILDING = 1
    MECHANICS_FARM = 2
    REDSTONE = 3


class DimensionId(IntEnum):
    OVERWORLD = 0
    NETHER = 1
    END = 2


class PlanToken(IntEnum):
    """Native symbolic internal Thought Chain tokens inside MCSkillMoEPolicy (no LLM required)."""

    NO_THINK = 0
    CHECK_VERSION_ORE_Y = 1
    GO_HIGHER_Y = 2
    GO_LOWER_Y = 3
    STAY_Y_STRIP_MINE = 4
    NEED_WOOD_TOOLS = 5
    NEED_STONE_TOOLS = 6
    NEED_IRON_TOOLS = 7
    NEED_DIAMOND_GEAR = 8
    CRAFT_WORKBENCH = 9
    SMELT_ORE = 10
    EQUIP_AXE = 11
    EQUIP_PICKAXE = 12
    EQUIP_SWORD = 13
    EQUIP_BLOCKS = 14
    IGNORE_WALLED_MOB = 15
    ENGAGE_HOSTILE = 16
    AVOID_LAVA_HAZARD = 17
    BUILD_SHELTER_WALL = 18
    BUILD_WATER_CHANNEL = 19
    PLACE_REDSTONE_CIRCUIT = 20
    EAT_FOOD = 21
    NAVIGATE_RADAR_TARGET = 22
    GOAL_COMPLETE = 23


NUM_PLAN_TOKENS: int = 24
THOUGHT_CHAIN_LEN: int = 4
NUM_TOOL_TIERS: int = 5  # 0=any/hand, 1=wood, 2=stone, 3=iron, 4=diamond
NUM_ORE_DIRS: int = 3  # 0=go_lower, 1=stay, 2=go_higher


@dataclass
class GoalPacket:
    """Structured command from LLM Commander to Native MC Policy."""

    goal_type: int = int(GoalType.SURVIVE)
    target_item_id: int = 0
    target_block_id: int = 0
    target_entity_id: int = 0
    target_rel_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mc_version_id: int = 0  # e.g., 0=1.21.1, 1=1.20.4, 2=1.18.2, 3=1.16.5
    preferred_expert: int = -1  # -1 = auto route, >=0 = soft/hard bias toward SkillExpert


@dataclass
class ObservationPacket:
    """Single-tick structured observation emitted by the Fabric Mod."""

    tick: int
    voxels: np.ndarray  # int32 shape (15, 15, 15), egocentric [y, z, x] or [x, y, z]
    entities: np.ndarray  # float32 shape (MAX_ENTITIES, ENTITY_FEAT_DIM)
    entity_mask: np.ndarray  # bool shape (MAX_ENTITIES,)
    self_state: np.ndarray  # float32 shape (SELF_STATE_DIM,)
    hotbar_items: np.ndarray  # int32 shape (HOTBAR_SIZE,)
    hotbar_counts: np.ndarray  # float32 shape (HOTBAR_SIZE,), normalized / 64.0
    inv_summary_ids: np.ndarray = field(
        default_factory=lambda: np.zeros((MAX_INV_SUMMARY,), dtype=np.int32)
    )
    inv_summary_counts: np.ndarray = field(
        default_factory=lambda: np.zeros((MAX_INV_SUMMARY,), dtype=np.float32)
    )
    radar_height: np.ndarray = field(
        default_factory=lambda: np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.float32)
    )
    radar_blocks: np.ndarray = field(
        default_factory=lambda: np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32)
    )
    radar_biomes: np.ndarray = field(
        default_factory=lambda: np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32)
    )


@dataclass
class ActionPacket:
    """Single-tick action returned to the Fabric Mod."""

    forward: bool = False
    back: bool = False
    left: bool = False
    right: bool = False
    jump: bool = False
    sneak: bool = False
    sprint: bool = False
    dyaw: float = 0.0
    dpitch: float = 0.0
    attack_mine: bool = False
    use_place: bool = False
    hotbar_slot: int = -1  # -1 = keep current, 0..8 = switch to slot

    def to_dict(self) -> Dict[str, Any]:
        return {
            "forward": bool(self.forward),
            "back": bool(self.back),
            "left": bool(self.left),
            "right": bool(self.right),
            "jump": bool(self.jump),
            "sneak": bool(self.sneak),
            "sprint": bool(self.sprint),
            "dyaw": float(self.dyaw),
            "dpitch": float(self.dpitch),
            "attack_mine": bool(self.attack_mine),
            "use_place": bool(self.use_place),
            "hotbar_slot": int(self.hotbar_slot),
        }


def _nearest_bin_index(value: float, bins: Sequence[float]) -> int:
    arr = np.asarray(bins, dtype=np.float32)
    return int(np.argmin(np.abs(arr - float(value))))


def encode_action(action: ActionPacket) -> Dict[str, Any]:
    """Encode an ActionPacket into discrete training targets."""
    movement = np.array(
        [
            int(action.forward),
            int(action.back),
            int(action.left),
            int(action.right),
            int(action.jump),
            int(action.sneak),
            int(action.sprint),
        ],
        dtype=np.float32,
    )
    hotbar_idx = 0 if action.hotbar_slot < 0 else min(int(action.hotbar_slot), HOTBAR_SIZE - 1) + 1
    return {
        "movement": movement,
        "dyaw_idx": _nearest_bin_index(action.dyaw, DYAW_BINS),
        "dpitch_idx": _nearest_bin_index(action.dpitch, DPITCH_BINS),
        "attack_mine": int(bool(action.attack_mine)),
        "use_place": int(bool(action.use_place)),
        "hotbar_slot_idx": hotbar_idx,
    }


def decode_action(
    movement_flags: Sequence[bool | int | float],
    dyaw_idx: int,
    dpitch_idx: int,
    attack_mine: bool | int,
    use_place: bool | int,
    hotbar_slot_idx: int = 0,
) -> ActionPacket:
    """Decode discrete model predictions back into an ActionPacket for the Fabric Mod."""
    if len(movement_flags) != NUM_MOVEMENT_FLAGS:
        raise ValueError(f"Expected {NUM_MOVEMENT_FLAGS} movement flags, got {len(movement_flags)}")
    clamped_dyaw = max(0, min(int(dyaw_idx), NUM_DYAW_BINS - 1))
    clamped_dpitch = max(0, min(int(dpitch_idx), NUM_DPITCH_BINS - 1))
    clamped_hotbar = max(0, min(int(hotbar_slot_idx), NUM_HOTBAR_ACTIONS - 1))
    hotbar_slot = -1 if clamped_hotbar == 0 else clamped_hotbar - 1

    return ActionPacket(
        forward=bool(movement_flags[0]),
        back=bool(movement_flags[1]),
        left=bool(movement_flags[2]),
        right=bool(movement_flags[3]),
        jump=bool(movement_flags[4]),
        sneak=bool(movement_flags[5]),
        sprint=bool(movement_flags[6]),
        dyaw=DYAW_BINS[clamped_dyaw],
        dpitch=DPITCH_BINS[clamped_dpitch],
        attack_mine=bool(attack_mine),
        use_place=bool(use_place),
        hotbar_slot=hotbar_slot,
    )


def pack_observation_dict(raw: Dict[str, Any]) -> ObservationPacket:
    """Convert a JSON/dict observation payload from the Fabric Mod into padded numpy arrays."""
    voxels_arr = np.asarray(raw.get("voxels", np.zeros((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE))), dtype=np.int32)
    if voxels_arr.shape == (VOXEL_COUNT,):
        voxels_arr = voxels_arr.reshape((VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE))
    elif voxels_arr.shape != (VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE):
        raise ValueError(
            f"Expected voxels shape {(VOXEL_SIZE, VOXEL_SIZE, VOXEL_SIZE)} or ({VOXEL_COUNT},), got {voxels_arr.shape}"
        )

    entities_arr = np.zeros((MAX_ENTITIES, ENTITY_FEAT_DIM), dtype=np.float32)
    entity_mask = np.zeros((MAX_ENTITIES,), dtype=bool)
    raw_entities: List[Sequence[float]] = raw.get("entities", [])
    for idx, feat in enumerate(raw_entities[:MAX_ENTITIES]):
        feat_arr = np.asarray(feat, dtype=np.float32)
        copy_len = min(len(feat_arr), ENTITY_FEAT_DIM)
        entities_arr[idx, :copy_len] = feat_arr[:copy_len]
        entity_mask[idx] = True

    self_state = np.zeros((SELF_STATE_DIM,), dtype=np.float32)
    raw_self = np.asarray(raw.get("self_state", []), dtype=np.float32)
    copy_self = min(len(raw_self), SELF_STATE_DIM)
    if copy_self > 0:
        self_state[:copy_self] = raw_self[:copy_self]

    hotbar_items = np.zeros((HOTBAR_SIZE,), dtype=np.int32)
    raw_hb_items = np.asarray(raw.get("hotbar_items", []), dtype=np.int32)
    copy_hb_i = min(len(raw_hb_items), HOTBAR_SIZE)
    if copy_hb_i > 0:
        hotbar_items[:copy_hb_i] = raw_hb_items[:copy_hb_i]

    hotbar_counts = np.zeros((HOTBAR_SIZE,), dtype=np.float32)
    raw_hb_counts = np.asarray(raw.get("hotbar_counts", []), dtype=np.float32)
    copy_hb_c = min(len(raw_hb_counts), HOTBAR_SIZE)
    if copy_hb_c > 0:
        hotbar_counts[:copy_hb_c] = raw_hb_counts[:copy_hb_c]

    inv_ids = np.zeros((MAX_INV_SUMMARY,), dtype=np.int32)
    raw_inv_ids = np.asarray(raw.get("inv_summary_ids", []), dtype=np.int32)
    copy_inv_i = min(len(raw_inv_ids), MAX_INV_SUMMARY)
    if copy_inv_i > 0:
        inv_ids[:copy_inv_i] = raw_inv_ids[:copy_inv_i]

    inv_counts = np.zeros((MAX_INV_SUMMARY,), dtype=np.float32)
    raw_inv_counts = np.asarray(raw.get("inv_summary_counts", []), dtype=np.float32)
    copy_inv_c = min(len(raw_inv_counts), MAX_INV_SUMMARY)
    if copy_inv_c > 0:
        inv_counts[:copy_inv_c] = raw_inv_counts[:copy_inv_c]

    radar_height = np.asarray(raw.get("radar_height", np.zeros((RADAR_SIZE, RADAR_SIZE))), dtype=np.float32)
    if radar_height.shape == (RADAR_CELLS,):
        radar_height = radar_height.reshape((RADAR_SIZE, RADAR_SIZE))
    elif radar_height.shape != (RADAR_SIZE, RADAR_SIZE):
        radar_height = np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.float32)

    radar_blocks = np.asarray(raw.get("radar_blocks", np.zeros((RADAR_SIZE, RADAR_SIZE))), dtype=np.int32)
    if radar_blocks.shape == (RADAR_CELLS,):
        radar_blocks = radar_blocks.reshape((RADAR_SIZE, RADAR_SIZE))
    elif radar_blocks.shape != (RADAR_SIZE, RADAR_SIZE):
        radar_blocks = np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32)

    radar_biomes = np.asarray(raw.get("radar_biomes", np.zeros((RADAR_SIZE, RADAR_SIZE))), dtype=np.int32)
    if radar_biomes.shape == (RADAR_CELLS,):
        radar_biomes = radar_biomes.reshape((RADAR_SIZE, RADAR_SIZE))
    elif radar_biomes.shape != (RADAR_SIZE, RADAR_SIZE):
        radar_biomes = np.zeros((RADAR_SIZE, RADAR_SIZE), dtype=np.int32)

    return ObservationPacket(
        tick=int(raw.get("tick", 0)),
        voxels=voxels_arr,
        entities=entities_arr,
        entity_mask=entity_mask,
        self_state=self_state,
        hotbar_items=hotbar_items,
        hotbar_counts=hotbar_counts,
        inv_summary_ids=inv_ids,
        inv_summary_counts=inv_counts,
        radar_height=radar_height,
        radar_blocks=radar_blocks,
        radar_biomes=radar_biomes,
    )


def observation_to_tensors(
    obs: ObservationPacket,
    goal: GoalPacket | None = None,
) -> Dict[str, np.ndarray]:
    """Convert ObservationPacket + GoalPacket into batch-ready numpy tensors (without batch dim)."""
    g = goal or GoalPacket()
    goal_scalars = np.array(
        [
            float(g.target_rel_xyz[0]),
            float(g.target_rel_xyz[1]),
            float(g.target_rel_xyz[2]),
        ],
        dtype=np.float32,
    )
    return {
        "voxels": obs.voxels.astype(np.int64, copy=False),
        "radar_height": obs.radar_height.astype(np.float32, copy=False),
        "radar_blocks": obs.radar_blocks.astype(np.int64, copy=False),
        "radar_biomes": obs.radar_biomes.astype(np.int64, copy=False),
        "entity_types": obs.entities[:, 0].astype(np.int64),
        "entity_feats": obs.entities[:, 1:].astype(np.float32),
        "entity_mask": obs.entity_mask.astype(bool, copy=False),
        "self_state": obs.self_state.astype(np.float32, copy=False),
        "hotbar_items": obs.hotbar_items.astype(np.int64, copy=False),
        "hotbar_counts": obs.hotbar_counts.astype(np.float32, copy=False),
        "inv_summary_ids": obs.inv_summary_ids.astype(np.int64, copy=False),
        "inv_summary_counts": obs.inv_summary_counts.astype(np.float32, copy=False),
        "goal_type": np.int64(g.goal_type),
        "goal_target_item": np.int64(g.target_item_id),
        "goal_target_block": np.int64(g.target_block_id),
        "goal_target_entity": np.int64(g.target_entity_id),
        "goal_rel_xyz": goal_scalars,
        "mc_version_id": np.int64(g.mc_version_id),
        "preferred_expert": np.int64(g.preferred_expert),
    }
