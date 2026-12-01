"""Fetch real Minecraft data from PrismarineJS/minecraft-data and build vocab, ore rules, and SFT dataset."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

MC_AI_ROOT = Path(__file__).resolve().parents[1]
if str(MC_AI_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_AI_ROOT.parent))

from mc_ai.spec.observation_action_spec import GoalType, PAD_TOKEN_ID, SkillExpert, UNK_TOKEN_ID

RAW_BASE_URL = "https://raw.githubusercontent.com/PrismarineJS/minecraft-data/master/data"
DATA_PATHS_URL = f"{RAW_BASE_URL}/dataPaths.json"

TARGET_VERSIONS: Tuple[str, ...] = ("1.16.5", "1.18.2", "1.20.4", "1.21.1")
DATA_FILES: Tuple[str, ...] = ("blocks", "items", "entities", "recipes", "biomes", "foods")

RAW_DIR = MC_AI_ROOT / "data" / "raw"
PROCESSED_DIR = MC_AI_ROOT / "data" / "processed"


def _fetch_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "mc-ai-knowledge-pipeline/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_version_key(pc_paths: Dict[str, Dict[str, str]], requested: str) -> str:
    if requested in pc_paths:
        return requested
    major_minor = ".".join(requested.split(".")[:2])
    candidates = [k for k in pc_paths if k == major_minor or k.startswith(f"{major_minor}.")]
    if candidates:
        candidates.sort()
        return candidates[-1]
    raise KeyError(f"Version {requested} not found in minecraft-data pc dataPaths")


def download_minecraft_data(
    versions: Iterable[str] = TARGET_VERSIONS,
    force: bool = False,
) -> Dict[str, str]:
    """Download real JSON files for each target MC version into data/raw/<version>/."""
    data_paths = _fetch_json(DATA_PATHS_URL)
    pc_paths: Dict[str, Dict[str, str]] = data_paths["pc"]
    resolved_map: Dict[str, str] = {}

    for requested_ver in versions:
        resolved_ver = _resolve_version_key(pc_paths, requested_ver)
        resolved_map[requested_ver] = resolved_ver
        ver_meta = pc_paths[resolved_ver]
        ver_dir = RAW_DIR / requested_ver
        ver_dir.mkdir(parents=True, exist_ok=True)

        for key in DATA_FILES:
            out_path = ver_dir / f"{key}.json"
            if out_path.exists() and not force:
                continue
            rel_path = ver_meta.get(key)
            if not rel_path:
                print(f"[WARN] {resolved_ver} has no '{key}' path in dataPaths.json")
                continue
            url = f"{RAW_BASE_URL}/{rel_path}/{key}.json"
            try:
                payload = _fetch_json(url)
                out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                print(f"[OK] Downloaded {requested_ver} ({resolved_ver}) -> {key}.json")
            except urllib.error.HTTPError as exc:
                print(f"[WARN] Failed {url}: HTTP {exc.code}")
    return resolved_map


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_vocab(version: str = "1.21.1") -> Dict[str, Any]:
    """Build compact integer token tables for blocks, items, entities, and biomes."""
    ver_dir = RAW_DIR / version
    blocks = _load_json(ver_dir / "blocks.json")
    items = _load_json(ver_dir / "items.json")
    entities = _load_json(ver_dir / "entities.json")
    biomes = _load_json(ver_dir / "biomes.json")

    def make_table(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, int] | List[str]]:
        token_to_id: Dict[str, int] = {"<pad>": PAD_TOKEN_ID, "<unk>": UNK_TOKEN_ID}
        id_to_token: List[str] = ["<pad>", "<unk>"]
        seen = {"<pad>", "<unk>"}
        for entry in sorted(entries, key=lambda e: int(e.get("id", 0))):
            name = str(entry["name"])
            if name not in seen:
                idx = len(id_to_token)
                token_to_id[name] = idx
                id_to_token.append(name)
                seen.add(name)
        return {"token_to_id": token_to_id, "id_to_token": id_to_token}

    vocab = {
        "source_version": version,
        "special_tokens": {"<pad>": PAD_TOKEN_ID, "<unk>": UNK_TOKEN_ID},
        "blocks": make_table(blocks),
        "items": make_table(items),
        "entities": make_table(entities),
        "biomes": make_table(biomes),
    }
    vocab["sizes"] = {
        "blocks": len(vocab["blocks"]["id_to_token"]),
        "items": len(vocab["items"]["id_to_token"]),
        "entities": len(vocab["entities"]["id_to_token"]),
        "biomes": len(vocab["biomes"]["id_to_token"]),
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "vocab_1_21_1.json"
    out_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    return vocab


def build_ore_rules() -> Dict[str, Any]:
    """Verified vanilla Java Edition ore distribution rules comparing pre-1.18 and 1.18+..1.21.1."""
    modern_rules = {
        "world_height": {"min_y": -64, "max_y": 320},
        "ores": {
            "coal_ore": {
                "range": [0, 320],
                "best_y": 96,
                "peaks": [
                    {"y": 96, "range": [0, 192], "distribution": "triangle", "note": "主生成帶，Y=96 密度最高，不生成於暴露空氣的極深處"},
                    {"y": 256, "range": [136, 320], "distribution": "uniform", "note": "高山暴露帶生成大量煤炭"},
                ],
                "strategy": "在 1.18+ / 1.21.1 不要往地底深處挖煤炭，Y=0 以下幾乎沒有煤；應該上山到 Y=96 左右或 Y>=136 山峰露天採集。",
            },
            "iron_ore": {
                "range": [-64, 320],
                "best_y": 16,
                "peaks": [
                    {"y": 232, "range": [80, 320], "distribution": "triangle", "note": "高山帶極高密度鐵礦"},
                    {"y": 16, "range": [-24, 56], "distribution": "triangle", "note": "地下主鐵礦脈與大型鐵礦脈區間"},
                    {"y": -32, "range": [-64, 72], "distribution": "uniform_small", "note": "深層少量均勻分布"},
                ],
                "strategy": "地表平地挖鐵推薦 Y=16；若附近有高山（石峰/積雪山坡），直接爬到 Y=232 附近採集最快。",
            },
            "copper_ore": {
                "range": [-16, 112],
                "best_y": 48,
                "peaks": [{"y": 48, "range": [-16, 112], "distribution": "triangle", "note": "溶洞(Dripstone Caves)中生成倍率更高"}],
                "strategy": "在 Y=48 附近或溶洞生物群系中挖掘銅礦效率最高。",
            },
            "lapis_ore": {
                "range": [-64, 64],
                "best_y": 0,
                "peaks": [
                    {"y": 0, "range": [-32, 32], "distribution": "triangle", "note": "Y=0 處密度最高"},
                    {"y": -32, "range": [-64, 64], "distribution": "uniform_buried", "note": "全區間埋藏分布"},
                ],
                "strategy": "青金石在 Y=0 附近最集中，建議貼近 Y=0 魚骨挖礦。",
            },
            "gold_ore": {
                "range": [-64, 32],
                "best_y": -16,
                "peaks": [
                    {"y": -16, "range": [-64, 32], "distribution": "triangle", "note": "一般群系最佳層數 Y=-16"},
                    {"y": 144, "range": [32, 256], "distribution": "uniform_badlands", "note": "惡地(Badlands)專屬大量高處金礦"},
                ],
                "strategy": "一般群系挖金礦到 Y=-16；若身處惡地(Badlands)，直接在 Y=32~256 高處大量開採。",
            },
            "redstone_ore": {
                "range": [-64, 15],
                "best_y": -59,
                "peaks": [{"y": -59, "range": [-64, -32], "distribution": "triangle_bottom", "note": "越接近基岩越多，Y=-59 可避開最底層基岩干擾"}],
                "strategy": "紅石礦需使用鐵鎬以上工具，在 Y=-59 挖掘（可與鑽石順便一起挖）。",
            },
            "diamond_ore": {
                "range": [-64, 16],
                "best_y": -59,
                "peaks": [{"y": -59, "range": [-64, 16], "distribution": "triangle_bottom", "note": "越深越多，1.20.2+ 提高埋藏生成量；Y=-59 最安全且高產"}],
                "strategy": "在 Y=-59 進行雙格高魚骨挖礦或探索深層含水洞穴（須注意深層岩漿湖在 Y=-54 以下常見）。",
            },
            "emerald_ore": {
                "range": [-16, 320],
                "best_y": 236,
                "peaks": [{"y": 236, "range": [-16, 320], "distribution": "triangle_mountains", "note": "僅限山地/風襲丘陵/櫻花樹林等山地群系"}],
                "strategy": "僅存在於山地系列群系，海拔越高（約 Y=236）生成率越高。",
            },
        },
    }

    legacy_1_16_5_rules = {
        "world_height": {"min_y": 0, "max_y": 256},
        "ores": {
            "coal_ore": {
                "range": [0, 128],
                "best_y": 64,
                "peaks": [{"y": 64, "range": [0, 128], "distribution": "uniform", "note": "1.16.5 在 Y=0..127 均勻大量生成，往下挖或山壁都有"}],
                "strategy": "在 1.16.5 中，煤炭從 Y=0 到 Y=127 均勻分布，隨便往下挖進石頭層就能穩定找到大量煤炭。",
            },
            "iron_ore": {
                "range": [0, 63],
                "best_y": 32,
                "peaks": [{"y": 32, "range": [0, 63], "distribution": "uniform", "note": "Y=0..63 均勻生成"}],
                "strategy": "1.16.5 只要挖到 Y=63 以下（例如 Y=11~40）就都會均勻生成鐵礦。",
            },
            "gold_ore": {
                "range": [0, 31],
                "best_y": 16,
                "peaks": [
                    {"y": 16, "range": [0, 31], "distribution": "uniform", "note": "一般群系 Y=0..31"},
                    {"y": 55, "range": [32, 79], "distribution": "uniform_badlands", "note": "惡地額外生成"},
                ],
                "strategy": "1.16.5 需挖到 Y=31 以下才會有一般金礦。",
            },
            "lapis_ore": {
                "range": [0, 30],
                "best_y": 15,
                "peaks": [{"y": 15, "range": [0, 30], "distribution": "triangle", "note": "1.16.5 以 Y=14~16 為峰值"}],
                "strategy": "1.16.5 挖青金石請在 Y=14~16 附近。",
            },
            "redstone_ore": {
                "range": [0, 15],
                "best_y": 11,
                "peaks": [{"y": 11, "range": [0, 15], "distribution": "uniform", "note": "Y=0..15 均勻生成"}],
                "strategy": "1.16.5 紅石集中在 Y=15 以下，通常在 Y=11 與鑽石一起挖。",
            },
            "diamond_ore": {
                "range": [0, 15],
                "best_y": 11,
                "peaks": [{"y": 11, "range": [1, 15], "distribution": "uniform", "note": "Y=11 剛好高於 Y=10 岩漿海層，為 1.16.5 標準鑽石層"}],
                "strategy": "1.16.5 絕對要在 Y=11（腳底高度）挖礦，正好避開 Y=10 岩漿海並涵蓋主要鑽石層。",
            },
        },
    }

    rules = {
        "versions": {
            "1.16.5": legacy_1_16_5_rules,
            "1.18.2": modern_rules,
            "1.20.4": modern_rules,
            "1.21.1": modern_rules,
        }
    }
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "ore_rules_by_version.json"
    out_path.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
    return rules


def _msg(system: str, user: str, assistant: str) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def _resolve_ingredient_names(raw_ing: Any, items_by_id: Dict[int, str]) -> List[str]:
    names: List[str] = []
    if raw_ing is None:
        return names
    if isinstance(raw_ing, int):
        return [items_by_id.get(raw_ing, f"item_{raw_ing}")]
    if isinstance(raw_ing, dict):
        iid = raw_ing.get("id")
        if iid is not None:
            return [items_by_id.get(int(iid), f"item_{iid}")]
        return names
    if isinstance(raw_ing, list):
        for elem in raw_ing:
            names.extend(_resolve_ingredient_names(elem, items_by_id))
    return names


def build_knowledge_sft(
    ore_rules: Dict[str, Any],
    vocab: Dict[str, Any],
    primary_version: str = "1.21.1",
) -> Tuple[Path, Dict[str, int]]:
    """Deterministically build non-hallucinated SFT records from real minecraft-data & ore rules."""
    records: List[Dict[str, Any]] = []
    counts = {
        "ore_version": 0,
        "blocks": 0,
        "recipes": 0,
        "foods": 0,
        "entities": 0,
        "commander_goals": 0,
    }

    sys_knowledge = (
        "你是 Minecraft 版本感知知識專家與指揮官（Knowledge Brain）。"
        "必須嚴格依據對應 MC 版本的真實遊戲數據回答，禁止猜測或混淆 1.16.5 與 1.18+/1.21.1 的規則。"
    )

    # 1. Version-aware ore rules (across 1.16.5, 1.18.2, 1.20.4, 1.21.1)
    for ver, ver_data in ore_rules["versions"].items():
        y_min = ver_data["world_height"]["min_y"]
        y_max = ver_data["world_height"]["max_y"]
        for ore_name, info in ver_data["ores"].items():
            rng = info["range"]
            best_y = info["best_y"]
            strat = info["strategy"]
            q1 = f"在 Minecraft {ver} 版本中，我想挖 {ore_name}，應該去哪個 Y 高度？為什麼？"
            a1 = (
                f"在 Minecraft {ver}（世界高度 Y={y_min}..{y_max}）中，{ore_name} 的生成範圍為 Y={rng[0]}..{rng[1]}，"
                f"最佳建議挖掘高度為 Y={best_y}。\n策略：{strat}"
            )
            records.append(_msg(sys_knowledge, q1, a1))
            counts["ore_version"] += 1

    # Explicit cross-version contrast examples (e.g. coal & diamond 1.16.5 vs 1.21.1)
    records.append(
        _msg(
            sys_knowledge,
            "為什麼在 1.16.5 往下挖很容易挖到煤炭，但在 1.21.1 往下深挖反而挖不到煤？",
            "因為 1.18 洞穴與山崖更新重寫了礦物分布：\n"
            "1. 在 1.16.5：煤炭於 Y=0..128 均勻分布，隨便往下挖都能挖到。\n"
            "2. 在 1.21.1：煤炭改為 Y=0..192（峰值 Y=96）以及 Y=136..320（高山），Y=0 以下幾乎不再生成煤炭。"
            "所以在 1.21.1 要找煤炭應該往山坡或 Y=96 附近尋找，而不是往負層深挖。",
        )
    )
    records.append(
        _msg(
            sys_knowledge,
            "1.16.5 跟 1.21.1 的鑽石最佳層數差在哪？",
            "1. 在 1.16.5 世界底層是 Y=0，岩漿海在 Y=10，最佳挖鑽高度是 Y=11。\n"
            "2. 在 1.21.1 世界底層下探至 Y=-64，鑽石生成在 Y=-64..16 且越深越多，最佳安全高產高度是 Y=-59（避開最底層基岩與 Y=-54 常見岩漿湖）。",
        )
    )
    counts["ore_version"] += 2

    ver_dir = RAW_DIR / primary_version
    blocks = _load_json(ver_dir / "blocks.json")
    items = _load_json(ver_dir / "items.json")
    entities = _load_json(ver_dir / "entities.json")
    recipes = _load_json(ver_dir / "recipes.json")
    foods = _load_json(ver_dir / "foods.json")

    items_by_id = {int(it["id"]): str(it["name"]) for it in items}
    items_by_id_display = {int(it["id"]): str(it.get("displayName", it["name"])) for it in items}

    # 2. Block harvest tools & hardness (curated important survival/building/redstone blocks)
    priority_block_keywords = (
        "log", "planks", "stone", "cobblestone", "deepslate", "ore", "obsidian",
        "dirt", "sand", "gravel", "furnace", "crafting_table", "chest", "bed",
        "redstone", "piston", "hopper", "observer", "repeater", "comparator",
        "netherrack", "soul_sand", "basalt", "blackstone", "ancient_debris", "end_stone",
    )
    selected_blocks = [
        b for b in blocks
        if any(kw in b["name"] for kw in priority_block_keywords)
    ][:220]
    for b in selected_blocks:
        name = b["name"]
        disp = b.get("displayName", name)
        hardness = b.get("hardness")
        diggable = b.get("diggable", True)
        material = b.get("material", "unknown")
        harvest_tools = b.get("harvestTools") or {}
        tool_names = [items_by_id.get(int(tid), tid) for tid in harvest_tools.keys()]
        tool_str = ", ".join(tool_names[:5]) if tool_names else "徒手或任意工具皆可掉落"
        records.append(
            _msg(
                sys_knowledge,
                f"在 Minecraft {primary_version} 中，方塊 {name}（{disp}）的硬度、材質與正確挖掘工具是什麼？",
                f"方塊 `{name}`（{disp}）：可挖掘={diggable}、硬度={hardness}、材質分類=`{material}`。"
                f"有效採集工具限制：{tool_str}。",
            )
        )
        counts["blocks"] += 1

    # 3. Recipes (real recipes.json entries)
    recipe_cap = 260
    for result_id_str, recipe_list in recipes.items():
        if counts["recipes"] >= recipe_cap:
            break
        result_id = int(result_id_str)
        result_name = items_by_id.get(result_id)
        if not result_name or not recipe_list:
            continue
        r = recipe_list[0]
        counts_map: Dict[str, int] = {}
        if "inShape" in r and r["inShape"]:
            for row in r["inShape"]:
                for cell in row:
                    for ing_name in _resolve_ingredient_names(cell, items_by_id)[:1]:
                        counts_map[ing_name] = counts_map.get(ing_name, 0) + 1
            shape_mode = "工作台排列合成（Shaped）"
        elif "ingredients" in r and r["ingredients"]:
            for ing in r["ingredients"]:
                for ing_name in _resolve_ingredient_names(ing, items_by_id)[:1]:
                    counts_map[ing_name] = counts_map.get(ing_name, 0) + 1
            shape_mode = "無序合成（Shapeless）"
        else:
            continue
        if not counts_map:
            continue
        res_count = r.get("result", {}).get("count", 1)
        mat_desc = "、".join(f"{k} ×{v}" for k, v in counts_map.items())
        records.append(
            _msg(
                sys_knowledge,
                f"在 Minecraft {primary_version} 中如何合成 `{result_name}`（{items_by_id_display.get(result_id, result_name)}）？",
                f"使用{shape_mode}，需要材料：{mat_desc}，可合成 `{result_name}` ×{res_count}。",
            )
        )
        counts["recipes"] += 1

    # 4. Foods
    for f in foods:
        fname = f["name"]
        fdisp = f.get("displayName", fname)
        fp = f.get("foodPoints", 0)
        sat = f.get("saturation", 0)
        records.append(
            _msg(
                sys_knowledge,
                f"在 Minecraft {primary_version} 中，食物 `{fname}`（{fdisp}）能回復多少飢餓值與飽和度？",
                f"食用 `{fname}`（{fdisp}）可回復 {fp} 點飢餓值（{fp / 2:.1f} 隻雞腿），飽和度為 {sat}。",
            )
        )
        counts["foods"] += 1

    # 5. Entities
    for ent in entities:
        ename = ent["name"]
        edisp = ent.get("displayName", ename)
        etype = ent.get("type", "unknown")
        cat = ent.get("category", "unknown")
        if etype in ("mob", "hostile", "passive", "animal", "water_creature", "ambient", "player"):
            records.append(
                _msg(
                    sys_knowledge,
                    f"Minecraft {primary_version} 中的實體 `{ename}`（{edisp}）屬於什麼類型？",
                    f"`{ename}`（{edisp}）在遊戲資料中的類型為 `{etype}`，分類為 `{cat}`。",
                )
            )
            counts["entities"] += 1

    # 6. LLM Commander -> GoalPacket dispatch examples
    sys_commander = (
        "你是連接到原生 MC Skill-MoE AI 的高階指揮官（Commander）。"
        "請根據玩家需求與當前 MC 版本，輸出單一 JSON GoalPacket 指令給底層 MC AI 執行。"
    )
    block_vocab = vocab["blocks"]["token_to_id"]
    item_vocab = vocab["items"]["token_to_id"]
    ent_vocab = vocab["entities"]["token_to_id"]

    commander_cases = [
        (
            "當前版本 1.21.1，玩家說：『去幫我多挖一點煤炭回來』",
            {
                "goal_type": int(GoalType.MINE_ORE),
                "goal_name": "MINE_ORE",
                "target_block": "coal_ore",
                "target_block_id": block_vocab.get("coal_ore", UNK_TOKEN_ID),
                "recommended_y": 96,
                "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                "reason": "1.21.1 煤炭最佳層數為 Y=96 或高山帶，避免往負層深挖。",
            },
        ),
        (
            "當前版本 1.16.5，玩家說：『幫我往下挖鑽石』",
            {
                "goal_type": int(GoalType.MINE_ORE),
                "goal_name": "MINE_ORE",
                "target_block": "diamond_ore",
                "target_block_id": block_vocab.get("diamond_ore", UNK_TOKEN_ID),
                "recommended_y": 11,
                "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                "reason": "1.16.5 鑽石於 Y=0..15 生成，Y=11 可避開 Y=10 岩漿海。",
            },
        ),
        (
            "當前版本 1.21.1，玩家說：『快天黑了，先幫我在旁邊蓋一間 5x5 的豆腐屋避雨躲怪』",
            {
                "goal_type": int(GoalType.BUILD_BLUEPRINT),
                "goal_name": "BUILD_BLUEPRINT",
                "target_block": "oak_planks",
                "target_block_id": block_vocab.get("oak_planks", UNK_TOKEN_ID),
                "preferred_expert": int(SkillExpert.BUILDING),
                "reason": "召喚建築專家（building）依序搭建基礎避難豆腐屋。",
            },
        ),
        (
            "當前版本 1.21.1，玩家說：『前面有兩隻苦力怕，清掉它們』",
            {
                "goal_type": int(GoalType.COMBAT),
                "goal_name": "COMBAT",
                "target_entity": "creeper",
                "target_entity_id": ent_vocab.get("creeper", UNK_TOKEN_ID),
                "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                "reason": "召喚活動與生存專家執行風箏近戰或弓箭拉打。",
            },
        ),
        (
            "當前版本 1.21.1，玩家說：『先去砍一些橡木原木做工具』",
            {
                "goal_type": int(GoalType.CHOP_TREE),
                "goal_name": "CHOP_TREE",
                "target_block": "oak_log",
                "target_block_id": block_vocab.get("oak_log", UNK_TOKEN_ID),
                "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                "reason": "砍伐 oak_log 作為新手合成木材起點。",
            },
        ),
        (
            "當前版本 1.21.1，玩家說：『把原木合成木板再做出工作台』",
            {
                "goal_type": int(GoalType.CRAFT),
                "goal_name": "CRAFT",
                "target_item": "crafting_table",
                "target_item_id": item_vocab.get("crafting_table", UNK_TOKEN_ID),
                "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                "reason": "執行工作台原子合成指令。",
            },
        ),
        (
            "當前版本 1.21.1，玩家說：『蓋一個基礎水流摔落式生怪塔』",
            {
                "goal_type": int(GoalType.BUILD_BLUEPRINT),
                "goal_name": "BUILD_BLUEPRINT",
                "target_block": "cobblestone",
                "target_block_id": block_vocab.get("cobblestone", UNK_TOKEN_ID),
                "preferred_expert": int(SkillExpert.MECHANICS_FARM),
                "reason": "需要理解光照為 0 生怪與水流 8 格機制，路由至結構與機制專家。",
            },
        ),
        (
            "當前版本 1.21.1，玩家說：『幫倉庫做一個紅石比較器自動分類機』",
            {
                "goal_type": int(GoalType.BUILD_BLUEPRINT),
                "goal_name": "BUILD_BLUEPRINT",
                "target_block": "comparator",
                "target_block_id": block_vocab.get("comparator", UNK_TOKEN_ID),
                "preferred_expert": int(SkillExpert.REDSTONE),
                "reason": "涉及紅石訊號強度計算與漏斗鎖定，路由至紅石專家。",
            },
        ),
    ]
    for prompt, payload in commander_cases:
        records.append(_msg(sys_commander, prompt, json.dumps(payload, ensure_ascii=False)))
        counts["commander_goals"] += 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "mc_knowledge_sft.jsonl"
    with out_path.open("w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return out_path, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real Minecraft data and build MC AI vocab + SFT dataset.")
    parser.add_argument("--force", action="store_true", help="Re-download raw JSON files even if cached.")
    args = parser.parse_args()

    print(f"[1/4] Downloading PrismarineJS/minecraft-data for {TARGET_VERSIONS}...")
    resolved = download_minecraft_data(TARGET_VERSIONS, force=args.force)
    print("Resolved versions:", resolved)

    print("[2/4] Building canonical vocab from 1.21.1...")
    vocab = build_vocab("1.21.1")
    print("Vocab sizes:", vocab["sizes"])

    print("[3/4] Writing version-aware vanilla ore rules...")
    ore_rules = build_ore_rules()
    print("Ore rules versions:", list(ore_rules["versions"].keys()))

    print("[4/4] Generating deterministic mc_knowledge_sft.jsonl...")
    sft_path, counts = build_knowledge_sft(ore_rules, vocab, primary_version="1.21.1")
    total = sum(counts.values())
    print(f"Generated {total} SFT records at {sft_path}")
    print("Breakdown:", counts)


if __name__ == "__main__":
    main()
