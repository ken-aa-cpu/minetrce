# Minetrce (MC AI) — Native Skill-MoE Agent + Version-Aware Knowledge Brain

專案代號：**`minetrce`**。從原本的動態 MoE 研究專案轉向 **原生 Minecraft AI Agent** 的子專案。
核心理念：**不靠純像素視覺硬看畫面，也不用純 LLM 寫死腳本**，而是透過 Fabric Mod 直接讀取遊戲內的 3D 方塊矩陣與實體狀態，讓原生神經網路真正習得 Minecraft 的物理與操作直覺，並由高階語言模型負責知識檢索、玩家對話與長程指令下達。

### Hugging Face Hub（正規化發布）

- **Foundation（基礎通用模型 v1 — 56.77M, `d_model=512`, `seq_len=32`, 跨版本語意標籤＋開放世界＋全 4 專家）**：[kenaa/minetrce-foundation-v1](https://huggingface.co/kenaa/minetrce-foundation-v1)
- **Brain LoRA（高階知識＋思考鏈總指揮官）**：[kenaa/minetrce-brain-4b-lora](https://huggingface.co/kenaa/minetrce-brain-4b-lora)
- **Model（大師模型 v1 — 激活 `redstone` 專家、保留 `mechanics_farm` 與跨版本知識）**：[kenaa/minetrce-master-v1](https://huggingface.co/kenaa/minetrce-master-v1)
- **Model（新手模型 v4 — 零 LLM 原生跨版本知識＋內部自適應思考鏈）**：[kenaa/minetrce-novice-v4](https://huggingface.co/kenaa/minetrce-novice-v4)
- **Model（老手模型 v1 — 漸進擴充 `mechanics_farm`、凍結 `building`）**：[kenaa/minetrce-veteran-v1](https://huggingface.co/kenaa/minetrce-veteran-v1)
- **Model（新手模型 v3 — Anti-Xray 表面遮罩＋8 區塊雷達）**：[kenaa/minetrce-novice-v3](https://huggingface.co/kenaa/minetrce-novice-v3)
- **Model（新手模型 v2）**：[kenaa/minetrce-novice-v2](https://huggingface.co/kenaa/minetrce-novice-v2)
- **Model（新手模型 v1）**：[kenaa/minetrce-novice-v1](https://huggingface.co/kenaa/minetrce-novice-v1)
- **Dataset（知識庫＋軌跡資料集）**：[kenaa/minetrce-datasets](https://huggingface.co/datasets/kenaa/minetrce-datasets)
- **GitHub 原始碼倉庫**：[ken-aa-cpu/minetrce](https://github.com/ken-aa-cpu/minetrce)
- **長期開發計劃欄（Roadmap）**：[`ROADMAP.md`](ROADMAP.md)
- **三階基準指標規格**：[`spec/minetrce_benchmarks.md`](spec/minetrce_benchmarks.md)
- **一鍵發布腳本**：[`hub/publish_minetrce.py`](hub/publish_minetrce.py)

---

## 系統雙腦架構

1. **高階知識與指揮腦（Knowledge & Commander Brain）**
   - 運行於本地 4B LLM（如 `Qwen3.5-4B` / `Gemma-4-E4B`）+ 結構化版本知識庫（`PrismarineJS/minecraft-data` 與原版世界生成規則）。
   - 負責理解玩家自然語言、判斷當前 MC 版本差異（例如 `1.16.5` 與 `1.21.1` 的礦物高度分布不同）、產生 `GoalPacket` 結構化目標並監督卡關恢復。
   - 支援與現有的 [`../colab_docker.ps1`](../colab_docker.ps1) / [`../colab_train_main.py`](../colab_train_main.py) QLoRA 微調管線直接對接。

2. **原生 MC 動作策略腦（Native MC Skill-MoE Policy）**
   - 目標執行版本：**Minecraft Java 1.21.1（Fabric + Carpet Mod，Java 21）**（本地已確認安裝 Temurin OpenJDK 21.0.7）。
   - 感知輸入：`15×15×15` 以玩家為中心的 3D 方塊 Token 網格、最多 32 個鄰近實體特徵向量、自身狀態與快捷欄、以及高階 `GoalPacket`。
   - **四技能專家架構（Skill-MoE）**：
     - `0: activity_survival` — 走路、跑酷、砍樹、挖礦、近戰/遠程戰鬥、吃東西與生存避險。
     - `1: building` — 讀懂 3D 藍圖（對接 DreamCubed / `.schem`），規劃放置順序與搭鷹架（豆腐屋 → 完整房屋）。
     - `2: mechanics_farm` — 理解光照生怪、水流與尋路機制，搭建基礎與進階生怪農場（老手 → 大師）。
     - `3: redstone` — 紅石訊號強度、中繼器延遲、比較器與活塞機關（大師）。
   - 參數設計為 **15M ～ 80M**，針對 **Colab Pro (L4/A100)** 訓練與 **本地 RTX 4050 6GB (>20 Hz)** 即時推論最佳化，並支援凍結舊專家、漸進擴充新專家。

---

## 能力進化路線（Novice → Veteran → Master）

- **Novice（新手模型）**：激活 `activity_survival` + `building`。會走路、砍樹、階梯挖煤/鐵、打基本怪物、吃東西、蓋基礎豆腐屋。
- **Veteran（老手模型）**：凍結新手基礎能力並強化生存與農場專家。能蓋完整結構房屋、進地獄（Nether）穩定生存、搭建基礎生怪農場。
- **Master（大師模型）**：引入 `redstone` 專家與完整終界/結構訓練。可挑戰通關終界龍、建造複雜紅石機關與高效率複合農場。

---

## 開發里程碑（Milestones）

- [x] **Milestone 1 — 規格定義與真實 MC 知識管線**（目前階段）
  - 統一觀測 / 目標 / 動作 Schema（[`spec/observation_action_spec.py`](spec/observation_action_spec.py)）
  - 從 `PrismarineJS/minecraft-data` 抓取真實跨版本遊戲資料（`1.16.5`、`1.18.2`、`1.20.4`、`1.21.1`），建構詞彙表、礦物生成規則與無幻覺 SFT 資料集（[`data/fetch_mc_knowledge.py`](data/fetch_mc_knowledge.py)）
  - 建立支援專家凍結與漸進擴充的 PyTorch `MCSkillMoEPolicy` 骨架（[`models/mc_moe_policy.py`](models/mc_moe_policy.py)）
- [x] **Milestone 2 — 無頭 Fabric 1.21.1 + Carpet Mod 模擬環境與感知/動作橋接**
  - 建立自動化伺服器部署腳本 [`env/setup_server.py`](env/setup_server.py)（Fabric Loader `0.20.1` + Fabric API `0.116.18+1.21.1` + Carpet `1.4.147+v240613`）
  - 開發並編譯原生橋接模組 [`McAiBridgeMod.java`](env/bridge_mod/src/main/java/com/mcai/bridge/McAiBridgeMod.java)（透過 TCP JSON Lines 提供 `15×15×15` 方塊/實體/狀態感知，並直接呼叫 Carpet `EntityPlayerMPFake` 與 `EntityPlayerActionPack` 控制假人）
  - 建立 Python Gym 介面 [`env/mc_env.py`](env/mc_env.py) 與整合測試 [`tests/test_milestone2_bridge.py`](tests/test_milestone2_bridge.py)（實測 40 步移動 `11.26` 格、視角轉向 `0.0° → 90.0°`、辨識 10 種方塊 ID、無頭加速實測 ~`37.2 TPS`）
- [x] **Milestone 3 — 新手軌跡自動採集與 Colab Pro 從頭訓練（v1 → v3 Anti-Xray＋8 區塊雷達）**
  - 建立自動化無頭軌跡採集器 [`env/collect_novice_data.py`](env/collect_novice_data.py)，於 Minecraft `1.21.1` 實裝 **6 鄰面 Anti-Xray 表面遮罩** 與 **8 區塊地表雷達（`32×32` 涵蓋 ±128 格）**，採集 `novice_v3` 共 **60 回合 / 5,653 步**
  - 從零訓練 `minetrce-novice-v3`（`23.51M` 參數，最佳驗證 Loss `1.2416`），於 15 輪官方基準實測：`chop_tree` 最高 **4/4 整棵砍完**（平均 `1.33`）、`mine_ore` 平均 **`1.0` 顆**、`combat` 殭屍擊殺率 **`66.7%`**、`build_tofu_house` 平均 **`2.67` 塊**（`ppo_novice.py` 亦已實作備查）
- [x] **Milestone 4 — 老手版（Veteran v1）漸進式專家擴充與本地 RTX 4050 GPU 實戰驗證**
  - 採集 [`env/collect_veteran_data.py`](env/collect_veteran_data.py)（36 回合 / 3,555 步：地獄岩漿橋避險、生怪塔水渠、雙層牆建築）
  - 透過 [`train/train_veteran.py`](train/train_veteran.py) 凍結 `building` 專家、激活 `mechanics_farm` 並混入 20% 新手回放，於本地 **RTX 4050 Laptop GPU（BF16）** 耗時 **312.16s** 訓練 25 Epochs（`best_val_loss = 0.0495`、轉向準確率 **`98.4%`**）
  - 實機 GPU 基準 [`env/eval_veteran.py`](env/eval_veteran.py)：單步推論延遲 **`20.88 ms`**（~48 Hz）；`mob_farm_base` 成功放置 `4.67` 塊圓石（`mechanics_farm` 路由 `0.558`）、凍結的 `building` 保留雙層牆建造（`0.991`）、舊挖礦能力保留 `0.67` 顆煤炭、`redstone` 保持 `0.0`
- [x] **Milestone 4.5 — 版本知識＋情境思考鏈（CoT）餵養與模型主導雙腦總管**
  - 產出 **1,497 筆**零幻覺跨版本知識＋自適應思考鏈資料集 [`mc_knowledge_cot_sft.jsonl`](data/processed/mc_knowledge_cot_sft.jsonl)（含礦層多視角問答、完整合成鏈、生怪塔／紅石／鑽石裝規劃，以及「牆後怪物忽略 vs 無遮擋即時反射」情境）
  - 於 **Colab Pro L4** 以 Unsloth QLoRA 微調 `Qwen3.5-4B` 共 3 Epochs（282 steps，`train_loss = 0.2445`），產出 [`minetrce-brain-4b-lora`](https://huggingface.co/kenaa/minetrce-brain-4b-lora)
  - 實作 [`runtime/dual_brain_agent.py`](runtime/dual_brain_agent.py)（含防刷屏冷卻的 `BackgroundAlertThrottler` 與視線遮擋偵測，將 System 1 / System 2 切換主導權完整交給模型）
- [x] **Milestone 4.6 — 原生零 LLM 知識與內部自適應思考鏈內化（`minetrce-novice-v4`）**
  - 於 [`spec/observation_action_spec.py`](spec/observation_action_spec.py) 與 [`models/mc_moe_policy.py`](models/mc_moe_policy.py) 新增 24 個符號思考 Token（`PlanToken`）、自適應直覺/思考模式門控（`think_mode_head` + `thought_chain_head`），以及原生地質礦層／工具階級／合成前置知識頭（`24.22M` 參數，不依賴任何外部 LLM）
  - 透過 [`data/build_native_knowledge_tensors.py`](data/build_native_knowledge_tensors.py) 生成 **5,940 筆**張量化遊戲知識（`native_mc_knowledge.npz`），並以分層學習率聯合微調 [`train/train_native_knowledge_policy.py`](train/train_native_knowledge_policy.py)（RTX 4050 BF16 耗時 `431.39s`）：
    - 自適應反射/思考判斷準確率 **`100%`**、4 步思考鏈準確率 **`99.63%`**、礦物挖掘方向 **`97.33%`**（Y 軸誤差 `4.31` 格）、工具階級 **`95.84%`**、前置合成 **`100%`**
    - 零 LLM 跨版本礦層探針：`1.21.1` 鑽石 Y=`-57.0` vs `1.16.5` 鑽石 Y=`+9.4`（煤炭 `97.3` vs `83.0`）
  - 無頭 `1.21.1` 實機基準（RTX 4050）：推論延遲 **`17.74 ms`**（~56 Hz），`mine_ore` **`1.67` 顆**、`combat` 擊殺/存活率 **`66.7%`**、`build_tofu_house` **`4.0` 塊**
- [x] **Milestone 5 — 大師版（Master v1：`redstone` 專家＋終界水晶實戰）**
  - 採集 [`env/collect_master_data.py`](env/collect_master_data.py)（36 回合 / 1,866 步：紅石電路與火把供電、中繼器活塞機關、終界水晶＋敵對生物戰鬥）
  - 透過 [`train/train_master.py`](train/train_master.py) 繼承 `Novice v4` 原生知識頭與 `Veteran v1` 的 `mechanics_farm` 專家、激活第 4 專家 `redstone`（RTX 4050 BF16 耗時 `151.66s`）
  - 實機 GPU 基準 [`env/eval_master.py`](env/eval_master.py)：單步推論延遲 **`18.92 ms`**（~53 Hz）；`redstone_circuit` 平均放置 **`4.67/5`** 塊（`redstone` 路由 **`0.786`**）、`redstone_piston_gate` **`1.33`** 塊（`0.554`）、保留 `mob_farm_retention` **`5.67`** 塊（`mechanics_farm` `0.598`）與 `house_wall_retention` **`2.0`** 塊
- [ ] **Milestone 6+ — 開放世界大規模預訓練（A100 `minetrce-foundation-v1`）與真機陪玩整合**（詳見 [`ROADMAP.md`](ROADMAP.md)）
