"""Build deterministic, zero-hallucination Multi-Version Knowledge + Adaptive CoT SFT dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

MC_AI_ROOT = Path(__file__).resolve().parents[1]
if str(MC_AI_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(MC_AI_ROOT.parent))

from mc_ai.spec.observation_action_spec import GoalType, SkillExpert, UNK_TOKEN_ID

RAW_DIR = MC_AI_ROOT / "data" / "raw"
PROCESSED_DIR = MC_AI_ROOT / "data" / "processed"
OUT_PATH = PROCESSED_DIR / "mc_knowledge_cot_sft.jsonl"

SYS_KNOWLEDGE = (
    "你是 minetrce 的版本感知 Minecraft 知識大腦（Knowledge & Commander Brain）。"
    "所有回答必須嚴格依據對應 MC 版本的真實遊戲數據，禁止幻覺。"
)

SYS_COMMANDER = (
    "你是 minetrce 雙腦架構的總指揮官（Model-Sovereign Commander）。"
    "你擁有完全的決策主導權；背景模組只會低頻提供不刷屏的狀態提醒（alerts）。"
    "請自行判斷該採取即時反射（mode='reflex'，不輸出長思考）或深度規劃（mode='think'，先用 <think>...</think> 推演），"
    "再輸出單一 JSON GoalPacket 指令給底層原生動作模型執行。"
)


def _msg(system: str, user: str, assistant: str) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_ing(raw_ing: Any, items_by_id: Dict[int, str]) -> List[str]:
    if raw_ing is None:
        return []
    if isinstance(raw_ing, int):
        return [items_by_id.get(raw_ing, f"item_{raw_ing}")]
    if isinstance(raw_ing, dict):
        iid = raw_ing.get("id")
        return [items_by_id.get(int(iid), f"item_{iid}")] if iid is not None else []
    if isinstance(raw_ing, list):
        out: List[str] = []
        for x in raw_ing:
            out.extend(_resolve_ing(x, items_by_id))
        return out
    return []


def build_dataset() -> Dict[str, int]:
    ore_rules = _load_json(PROCESSED_DIR / "ore_rules_by_version.json")
    vocab = _load_json(PROCESSED_DIR / "vocab_1_21_1.json")
    block_vocab = vocab["blocks"]["token_to_id"]
    item_vocab = vocab["items"]["token_to_id"]
    ent_vocab = vocab["entities"]["token_to_id"]

    records: List[Dict[str, Any]] = []
    counts = {
        "ore_multi_angle": 0,
        "blocks": 0,
        "recipes": 0,
        "foods_entities": 0,
        "progression_cot": 0,
        "adaptive_commander": 0,
    }

    # 1. Multi-perspective Version Ore & Mining Knowledge (Direct + Contrast + CoT)
    for ver, vdata in ore_rules["versions"].items():
        y_min = vdata["world_height"]["min_y"]
        y_max = vdata["world_height"]["max_y"]
        for ore_name, info in vdata["ores"].items():
            rng = info["range"]
            best_y = info["best_y"]
            strat = info["strategy"]

            # Perspective A: Direct Q&A
            records.append(
                _msg(
                    SYS_KNOWLEDGE,
                    f"在 Minecraft {ver} 版本中，{ore_name} 的生成高度範圍與最佳挖掘層數是多少？",
                    f"Minecraft {ver}（世界高度 Y={y_min}..{y_max}）中，`{ore_name}` 生成範圍為 Y={rng[0]}..{rng[1]}，"
                    f"最佳建議挖掘高度為 Y={best_y}。\n實戰策略：{strat}",
                )
            )
            # Perspective B: CoT planning from current Y
            sample_y = -40 if y_min < 0 and best_y > 0 else 64
            direction = "往上移動" if best_y > sample_y else "往下深挖"
            records.append(
                _msg(
                    SYS_COMMANDER,
                    f"版本={ver}，當前座標 Y={sample_y}，目標：挖掘 `{ore_name}`。",
                    f"<think>當前版本為 {ver}（Y={y_min}..{y_max}）。`{ore_name}` 的最佳層數在 Y={best_y}，"
                    f"而我目前在 Y={sample_y}，因此需要先{direction}至 Y={best_y} 附近再開始魚骨開採。</think>\n"
                    + json.dumps(
                        {
                            "mode": "think",
                            "goal": {
                                "goal_type": int(GoalType.MINE_ORE),
                                "target_block": ore_name,
                                "target_block_id": block_vocab.get(ore_name, UNK_TOKEN_ID),
                                "recommended_y": best_y,
                                "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                            },
                        },
                        ensure_ascii=False,
                    ),
                )
            )
            counts["ore_multi_angle"] += 2

    # Explicit cross-version contrasts
    contrasts = [
        (
            "為什麼 1.16.5 跟 1.21.1 挖煤炭、鐵礦、鑽石的策略完全不同？",
            "1.18 洞穴與山崖更新將世界高度從 Y=0..256 擴展到 Y=-64..320 並重寫了三角形礦脈分布：\n"
            "- **煤炭**：1.16.5 在 Y=0..128 均勻生成；1.21.1 移至 Y=0..192（峰值 Y=96）與高山帶 Y=136..320，Y=0 以下幾乎無煤。\n"
            "- **鐵礦**：1.16.5 在 Y=0..63 均勻分布；1.21.1 有兩大峰值——地表下 Y=16 與高山帶 Y=232。\n"
            "- **鑽石**：1.16.5 最佳層數為 Y=11（避開 Y=10 岩漿海）；1.21.1 下移至深板岩層，最佳安全高產層數為 Y=-59。",
        ),
        (
            "在 1.21.1 的 8 區塊雷達看到北方有高山（dY=+1.2），我現在缺煤炭跟鐵，該往下挖還是爬山？",
            "<think>1.21.1 中煤炭峰值在 Y=96、高山帶（Y=136..320）大量露天生成，鐵礦在高處也有 Y=232 大峰。雷達顯示北方有高山，直接爬山比盲目下挖效率高得多。</think>\n"
            + json.dumps(
                {
                    "mode": "think",
                    "goal": {
                        "goal_type": int(GoalType.EXPLORE),
                        "target_rel_xyz": [0.0, 48.0, -64.0],
                        "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                    },
                },
                ensure_ascii=False,
            ),
        ),
    ]
    for q, a in contrasts:
        records.append(_msg(SYS_KNOWLEDGE, q, a))
        counts["ore_multi_angle"] += 1

    # 2. Blocks across 1.21.1 and 1.16.5 (harvest tools & hardness)
    for ver in ("1.21.1", "1.16.5"):
        vdir = RAW_DIR / ver
        blocks = _load_json(vdir / "blocks.json")
        items = _load_json(vdir / "items.json")
        items_by_id = {int(it["id"]): str(it["name"]) for it in items}
        limit = 380 if ver == "1.21.1" else 140
        added = 0
        for b in blocks:
            if added >= limit:
                break
            name = b["name"]
            if name in ("air", "cave_air", "void_air"):
                continue
            disp = b.get("displayName", name)
            hardness = b.get("hardness")
            diggable = b.get("diggable", True)
            mat = b.get("material", "default")
            ht = b.get("harvestTools") or {}
            tools = [items_by_id.get(int(tid), tid) for tid in ht.keys()]
            tool_desc = ", ".join(tools[:5]) if tools else "無特定工具限制"
            records.append(
                _msg(
                    SYS_KNOWLEDGE,
                    f"Minecraft {ver} 中方塊 `{name}`（{disp}）的硬度、材質與採集工具需求？",
                    f"`{name}`（{disp}）在 {ver} 的屬性：可挖掘={diggable}、硬度={hardness}、材質=`{mat}`，有效工具：{tool_desc}。",
                )
            )
            added += 1
            counts["blocks"] += 1

    # 3. Full Crafting Recipes from 1.21.1 recipes.json
    v121_dir = RAW_DIR / "1.21.1"
    items_121 = _load_json(v121_dir / "items.json")
    items_by_id_121 = {int(it["id"]): str(it["name"]) for it in items_121}
    items_disp_121 = {int(it["id"]): str(it.get("displayName", it["name"])) for it in items_121}
    recipes_121 = _load_json(v121_dir / "recipes.json")

    for rid_str, rlist in recipes_121.items():
        if counts["recipes"] >= 900:
            break
        rid = int(rid_str)
        rname = items_by_id_121.get(rid)
        if not rname or not rlist:
            continue
        r = rlist[0]
        cmap: Dict[str, int] = {}
        if r.get("inShape"):
            for row in r["inShape"]:
                for cell in row:
                    for ing in _resolve_ing(cell, items_by_id_121)[:1]:
                        cmap[ing] = cmap.get(ing, 0) + 1
            mode_str = "工作台排列合成"
        elif r.get("ingredients"):
            for cell in r["ingredients"]:
                for ing in _resolve_ing(cell, items_by_id_121)[:1]:
                    cmap[ing] = cmap.get(ing, 0) + 1
            mode_str = "無序合成"
        else:
            continue
        if not cmap:
            continue
        res_cnt = r.get("result", {}).get("count", 1)
        mat_desc = "、".join(f"`{k}` ×{v}" for k, v in cmap.items())
        records.append(
            _msg(
                SYS_KNOWLEDGE,
                f"Minecraft 1.21.1 如何合成 `{rname}`（{items_disp_121.get(rid, rname)}）？",
                f"透過{mode_str}，材料：{mat_desc} $\\rightarrow$ `{rname}` ×{res_cnt}。",
            )
        )
        counts["recipes"] += 1

    # 4. Foods & Entities (1.21.1)
    foods_121 = _load_json(v121_dir / "foods.json")
    for f in foods_121:
        records.append(
            _msg(
                SYS_KNOWLEDGE,
                f"在 Minecraft 1.21.1 中，食物 `{f['name']}` 的飢餓值與飽和度？",
                f"`{f['name']}` 可回復 {f.get('foodPoints', 0)} 點飢餓值、飽和度 {f.get('saturation', 0)}。",
            )
        )
        counts["foods_entities"] += 1

    entities_121 = _load_json(v121_dir / "entities.json")
    for e in entities_121:
        etype = e.get("type", "unknown")
        if etype in ("mob", "hostile", "passive", "animal", "water_creature", "ambient", "player", "boss"):
            records.append(
                _msg(
                    SYS_KNOWLEDGE,
                    f"Minecraft 1.21.1 的實體 `{e['name']}`（{e.get('displayName', e['name'])}）類型為何？",
                    f"`{e['name']}` 屬於 `{etype}`（分類：`{e.get('category', 'unknown')}`）。",
                )
            )
            counts["foods_entities"] += 1

    # 5. Tool/Armor Progression CoT (Novice Diamond Gear -> Veteran Nether -> Master Redstone/End)
    progression_cases = [
        (
            "我剛出生一無所有，想在 1.21.1 穩定做出全套鑽石裝（頭盔/胸甲/護腿/靴子+鑽石鎬/劍），請規劃完整步驟。",
            "<think>全套鑽石裝共需 24 顆鑽石（頭5+胸8+腿7+靴4），加上鑽石鎬(3)+鑽石劍(2)共需 29 顆鑽石。"
            "依序需要：1) 砍樹做木鎬 2) 挖圓石做石鎬與熔爐 3) 下 Y=16 挖鐵並燒出鐵錠，先做鐵鎬(3)與鐵桶/盾牌 4) 下探至 Y=-59（1.21.1 最佳鑽石層）魚骨開採 29 顆鑽石並合成全套裝備。</think>\n"
            + json.dumps(
                {
                    "mode": "think",
                    "plan_steps": ["CHOP_TREE(oak_log)", "CRAFT(stone_pickaxe,furnace)", "MINE_ORE(iron_ore@Y=16)", "MINE_ORE(diamond_ore@Y=-59)", "CRAFT(diamond_armor_set)"],
                    "goal": {
                        "goal_type": int(GoalType.CHOP_TREE),
                        "target_block": "oak_log",
                        "target_block_id": block_vocab.get("oak_log", UNK_TOKEN_ID),
                        "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                    },
                },
                ensure_ascii=False,
            ),
        ),
        (
            "我是老手階，要準備進地獄（Nether）穩定存活並找地獄要塞，開門前與進門後需要注意什麼？",
            "<think>地獄充滿岩漿海、懸崖與敵對生物（豬靈、地獄幽靈、烈焰使者）。必備：1) 穿一件金裝避免一般豬靈主動敵對 2) 帶圓石防幽靈火球炸橋 3) 帶打火石與盾牌 4) 進地獄後用潛行貼邊搭橋並保護傳送門。</think>\n"
            + json.dumps(
                {
                    "mode": "think",
                    "goal": {
                        "goal_type": int(GoalType.SURVIVE),
                        "target_block": "netherrack",
                        "target_block_id": block_vocab.get("netherrack", UNK_TOKEN_ID),
                        "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                    },
                },
                ensure_ascii=False,
            ),
        ),
        (
            "我要蓋一個水流摔落式生怪塔，紅石與機制關鍵尺寸是多少？",
            "<think>MC 水流最大流動距離為 8 格，生怪區需保持光照等級 0 並距離玩家 24 格以上、128 格以內；摔落傷害扣 20 血以上需約 23~24 格高（保留半格血用 22 格）。應呼叫結構與機制專家依序搭建平台與水渠。</think>\n"
            + json.dumps(
                {
                    "mode": "think",
                    "goal": {
                        "goal_type": int(GoalType.BUILD_BLUEPRINT),
                        "target_block": "cobblestone",
                        "target_block_id": block_vocab.get("cobblestone", UNK_TOKEN_ID),
                        "preferred_expert": int(SkillExpert.MECHANICS_FARM),
                    },
                },
                ensure_ascii=False,
            ),
        ),
    ]
    for q, a in progression_cases:
        records.append(_msg(SYS_COMMANDER, q, a))
        counts["progression_cot"] += 1

    # 6. Model-Sovereign Adaptive System 1/2 Scenarios (Background Alert Filtering)
    adaptive_cases = [
        # Think mode: walled-off mobs inside mob farm -> DO NOT interrupt!
        (
            "目標：繼續搭建生怪塔水渠。背景提醒(alerts)：['zombie 距離 6.2 格 (視線已被方塊阻擋/牆後)']，自身血量=100%。",
            "<think>背景提醒有殭屍在 6.2 格外，但已經被生怪塔牆壁阻擋（視線遮蔽），我自身血量滿且未受傷害，不需要中斷建造流程，繼續執行生怪塔施工。</think>\n"
            + json.dumps(
                {
                    "mode": "think",
                    "ignore_alerts": True,
                    "goal": {
                        "goal_type": int(GoalType.BUILD_BLUEPRINT),
                        "target_block": "cobblestone",
                        "target_block_id": block_vocab.get("cobblestone", UNK_TOKEN_ID),
                        "preferred_expert": int(SkillExpert.MECHANICS_FARM),
                    },
                },
                ensure_ascii=False,
            ),
        ),
        # Think mode: building house, distant skeleton blocked
        (
            "目標：蓋完雙層木屋牆壁。背景提醒(alerts)：['skeleton 距離 11.0 格 (牆後遮蔽)']，自身血量=95%。",
            "<think>骷髏在 11 格外且有牆壁遮擋，無直接威脅，維持專注完成屋牆建造。</think>\n"
            + json.dumps(
                {
                    "mode": "think",
                    "ignore_alerts": True,
                    "goal": {
                        "goal_type": int(GoalType.BUILD_BLUEPRINT),
                        "target_block": "oak_planks",
                        "target_block_id": block_vocab.get("oak_planks", UNK_TOKEN_ID),
                        "preferred_expert": int(SkillExpert.BUILDING),
                    },
                },
                ensure_ascii=False,
            ),
        ),
        # Think mode: redstone comparator sorter
        (
            "目標：接線紅石比較器自動分類機。背景提醒(alerts)：[]，自身血量=100%。",
            "<think>比較器減法/比較模式需維持訊號強度精準（漏斗滿 41 個物品輸出強度 2~3），需仔細對準紅石元件朝向，不需切換戰鬥。</think>\n"
            + json.dumps(
                {
                    "mode": "think",
                    "ignore_alerts": False,
                    "goal": {
                        "goal_type": int(GoalType.BUILD_BLUEPRINT),
                        "target_block": "comparator",
                        "target_block_id": block_vocab.get("comparator", UNK_TOKEN_ID),
                        "preferred_expert": int(SkillExpert.REDSTONE),
                    },
                },
                ensure_ascii=False,
            ),
        ),
        # Reflex mode: unblocked creeper right in front! (NO <think>, immediate reflex JSON)
        (
            "目標：挖煤炭。背景提醒(alerts)：['creeper 距離 3.1 格 (無遮擋威脅！)']，自身血量=85%。",
            json.dumps(
                {
                    "mode": "reflex",
                    "goal": {
                        "goal_type": int(GoalType.COMBAT),
                        "target_entity": "creeper",
                        "target_entity_id": ent_vocab.get("creeper", UNK_TOKEN_ID),
                        "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                    },
                },
                ensure_ascii=False,
            ),
        ),
        # Reflex mode: taking lava/fire damage!
        (
            "目標：地獄搭橋。背景提醒(alerts)：['接觸岩漿/火焰，血量驟降 -4.0']，自身血量=55%。",
            json.dumps(
                {
                    "mode": "reflex",
                    "goal": {
                        "goal_type": int(GoalType.SURVIVE),
                        "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                    },
                },
                ensure_ascii=False,
            ),
        ),
        # Reflex mode: unblocked zombie attacking while chopping tree
        (
            "目標：砍橡木樹。背景提醒(alerts)：['zombie 距離 2.8 格 (無遮擋威脅！)', '受到近戰攻擊']，自身血量=75%。",
            json.dumps(
                {
                    "mode": "reflex",
                    "goal": {
                        "goal_type": int(GoalType.COMBAT),
                        "target_entity": "zombie",
                        "target_entity_id": ent_vocab.get("zombie", UNK_TOKEN_ID),
                        "preferred_expert": int(SkillExpert.ACTIVITY_SURVIVAL),
                    },
                },
                ensure_ascii=False,
            ),
        ),
    ]
    # Include adaptive cases cleanly (repeated 4x with slight framing is fine, or keep 1x clean canonical)
    for q, a in adaptive_cases:
        records.append(_msg(SYS_COMMANDER, q, a))
        counts["adaptive_commander"] += 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {"total": len(records), **counts}


if __name__ == "__main__":
    summary = build_dataset()
    print(f"Generated {summary['total']} records -> {OUT_PATH}")
    print("Breakdown:", summary)
