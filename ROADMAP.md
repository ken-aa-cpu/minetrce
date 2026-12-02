# Minetrce 長期開發計劃欄（Long-Term Roadmap）

> **終極目標**：打造一個**真正理解原版 Minecraft 各版本機制**（`1.16.5` ～ `1.21.1+`）、具備高頻直覺操作（System 1）與深度規劃思考鏈（System 2），且不依賴外部 LLM 即可獨立生存、建造、生怪塔與紅石工程的原生 **Skill-MoE Embodied AI**。

---

## Phase 1 — 系統骨架與感知橋接（已完成）
- [x] **統一觀測／目標／動作 Schema**（[`spec/observation_action_spec.py`](spec/observation_action_spec.py)）：`15×15×15` 3D 方塊網格、6 鄰面 Anti-Xray 表面遮罩、8 區塊地表雷達（`32×32` 涵蓋 ±128 格）、32 實體向量、`GoalPacket`、`PlanToken`。
- [x] **無頭 Minecraft 1.21.1 Fabric + Carpet 橋接**（[`McAiBridgeMod.java`](env/bridge_mod/src/main/java/com/mcai/bridge/McAiBridgeMod.java)）：TCP JSON Lines 低延遲控制，支援 Tick 加速、自動重生與假人操作。
- [x] **四專家 Skill-MoE 神經網路架構**（[`models/mc_moe_policy.py`](models/mc_moe_policy.py)）：`activity_survival`、`building`、`mechanics_farm`、`redstone`。

---

## Phase 2 — 三階專精原型驗證 / Vertical Slice POC（已完成）
- [x] **新手版 `minetrce-novice-v1..v4`**（[HF: kenaa/minetrce-novice-v4](https://huggingface.co/kenaa/minetrce-novice-v4)）
  - 完成從零訓練、Anti-Xray＋8 區塊雷達整合，並於 `v4` 內建 **零 LLM 原生跨版本知識頭**（`1.21.1` 鑽石 Y=`-57.0` vs `1.16.5` Y=`+9.4`）與 **4 步符號思考鏈（`PlanToken`）**。
- [x] **老手版 `minetrce-veteran-v1`**（[HF: kenaa/minetrce-veteran-v1](https://huggingface.co/kenaa/minetrce-veteran-v1)）
  - 凍結 `building`、激活 `mechanics_farm`，於本機 RTX 4050 完成地獄岩漿橋避險、生怪塔水渠與雙層牆保留實測（~48 Hz）。
- [x] **大師版 `minetrce-master-v1`**（[HF: kenaa/minetrce-master-v1](https://huggingface.co/kenaa/minetrce-master-v1)）
  - 激活第 4 專家 `redstone`（紅石線／火把／中繼器／活塞機關）與終界水晶實戰，同時保留 `Novice v4` 跨版本知識與 `Veteran v1` 生怪塔能力（~53 Hz）。
- [x] **可選雙腦指揮官與防刷屏機制**（[HF: kenaa/minetrce-brain-4b-lora](https://huggingface.co/kenaa/minetrce-brain-4b-lora) / [`runtime/dual_brain_agent.py`](runtime/dual_brain_agent.py)）
  - 實作後台靜默節流提醒（`BackgroundAlertThrottler`）與極簡 `GoalPacket`/`PlanToken` 符號通訊協議，將主導權交給動作模型。

---

## Phase 3 — 跨版本語意相容架構 & 開放世界大規模資料引擎（進行中）
> 不靠硬背所有歷史版本 ID，而是透過**關鍵時代錨點（`1.16.5` / `1.21.1` / `26.1`）＋語意屬性（Tags＋物理特徵）＋外部規則查表**達成向上／向下零樣本相容，並將 A100 算力聚焦於開放世界泛化。
- [x] **Phase 3A：動態版本註冊表與語意屬性編碼器**（[`data/version_registry.py`](data/version_registry.py) / [`models/mc_moe_policy.py`](models/mc_moe_policy.py)）
  - 納入最新 **`26.1`** 官方資料（與 `1.16.5`、`1.21.1` 組成跨時代錨點），實作 16 維方塊語意與 12 維物品語意提取，讓 `26.1` 新增方塊（109 種未見方塊）即使為 `<unk>` 也能自動產生語意特徵。
  - 實作 `MCPolicyConfig.foundation_a100()`（`d_model=512`, `seq_len=32`, `semantic_id_dropout=0.15`）供後續 A100 預訓練。
- [x] **Phase 3B：開放世界多任務採集器**（[`env/collect_open_world.py`](env/collect_open_world.py) / [HF: kenaa/minetrce-datasets](https://huggingface.co/datasets/kenaa/minetrce-datasets)）
  - 於真實程序生成地形完成 170 回合、**12,252 步**多樣化採集（地形穿越 3,091、多樣砍樹/挖礦 2,123、隨機旋轉 3D 藍圖 3,325、夜間戰鬥＋飢餓回血 2,879、旋轉生怪/紅石機關 834），涵蓋全 4 大專家與 `GoalType.EAT`（2,269 步）。

---

## Phase 4 — 基礎通用模型預訓練（`minetrce-foundation-v1`, 56.77M，已完成）
- [x] **放大模型容量與開放世界聯合預訓練**（[HF: kenaa/minetrce-foundation-v1](https://huggingface.co/kenaa/minetrce-foundation-v1)）
  - 因 Colab Pro 發生全區 GPU 配發異常（`colabtools#6299`），改於本機 **RTX 4050 (`bf16`)** 完成 `15` Epochs 聯合預訓練（`d_model=512`、`seq_len=32`、`23,326` 步軌跡＋原版跨版本知識＋語意表與 `semantic_id_dropout=0.15`），`best_traj_val_loss=0.9772`、`thought_chain_acc=0.9969`、`ore_y_mae_blocks=6.14`。
- [x] **跨版本零樣本語意穩定與本機實機基準**
  - 已知方塊遮蔽為 `<unk>`＋語意向量時，`unk_dyaw_cos=1.0`、`unk_route_cos=1.0`。
  - 本機 RTX 4050 無頭實機閉環基準（[`eval_master.py`](env/eval_master.py)）：平均推論延遲 **`30.61 ms`（~32.7 Hz）**，紅石活塞門 `2.67`（max `4`，`redstone=0.818`）、生怪塔 `3.33`（max `5`，`mechanics_farm=0.915`）、終界戰鬥 `activity_survival=0.984`。

---

## Phase 5 — 長程自主閉環與 DAgger 自我進化（進行中）
- [x] **即時網頁觀戰儀表板＋長程自主閉環與 DAgger 紀錄器**（[`runtime/live_spectator.py`](runtime/live_spectator.py) / [`env/eval_long_horizon.py`](env/eval_long_horizon.py)）
  - 支援 `http://127.0.0.1:8765` 即時顯示 `15×15` 體素切片、8 區塊雷達、4 專家 MoE 路由、System 1/2 思考鏈與 DAgger 卡關自動紀錄。
  - 首輪真機閉環實測（450 Ticks）：依序打通 `Chop Wood` → `Wood/Stone Tools` → `Mine Ore` → `descend_diamond` 階段。
- [x] **玩家歷程 5 時代知識課綱＋內在好奇心湧現式強化學習（Emergent PPO）**（[`spec/knowledge_curriculum.py`](spec/knowledge_curriculum.py) / [`train/ppo_emergent.py`](train/ppo_emergent.py)）
  - 鎖定原版知識頭，以 `200 TPS` 在無頭 1.21.1 真實地形完成 **Era 1 → Era 5** 漸進開放線上強化學習（`rl1.pt` → `rl5.pt`）：
    - **Era 1 (`first_day_survival`, 12×256 步, 298.6s)**：解凍生存專家＋路由器＋動作/價值頭（`6.33M`），`idle_ratio` 從 `0.465` 降至 `0.004`，探索距離最高 `245.9m`（`55` 格、`3` 新物品）。
    - **Era 2 (`caves_and_iron`, 8×256 步, 195.6s)**：加入石/煤/鐵/鑽石探索與 `Y<56` 深度獎勵，報酬提升至 `+8.20 ~ +15.49`（avg `+11.10`），發現 `4~7` 種物品、`idle_ratio` `0.023`。
    - **Era 3 (`nether_and_end`, 8×256 步, 189.6s)**：夜間生成敵對生物與戰鬥生存獎勵，報酬 `+11.13 ~ +20.64`（avg `+14.50`），`49` 格、`228.9m`、`idle_ratio` `0.008`。
    - **Era 4 (`redstone_discovery`, 8×256 步, 191.2s)**：同時解凍 `building / mechanics_farm / redstone` 全 4 專家（`25.23M`）並加入方塊放置／體素變化獎勵，報酬 `+10.16 ~ +29.30`（avg `+20.84`），最高 `65` 格、`8` 種物品。
    - **Era 5 (`technical_mechanics`, 8×256 步, 221.7s)**：全專家協同技術機制探索，報酬達 `+11.78 ~ +49.48`（avg `+29.67`），最遠探索 `395.9m`、最高 `10` 種物品、`idle_ratio` 降至 `0.004`。
- [x] **Era 2～5 漸進開放驗收（`minetrce-foundation-v1-rl5.pt`）**（[HF: kenaa/minetrce-foundation-v1](https://huggingface.co/kenaa/minetrce-foundation-v1)）
  - 本機 RTX 4050 [`eval_master.py`](env/eval_master.py)（3 trials/task）實測：平均推論延遲 `32.89 ms`（~30.4 Hz）、**生怪塔水渠 `5.0/5` 滿分（`mechanics_farm=0.878`）**、**雙層房屋牆 `11.0/11` 滿分（`building=0.820`）**、**紅石活塞門 `3.33`（max `6`，`redstone=0.385`）**、**紅石電路 `2.33`（max `6`，`redstone=0.361`）**、終界戰鬥存活率 `100%`（`activity_survival=0.859`）。
- [x] **Phase 5C：老手結果導向強化學習（Veteran Outcome-Based RL，`minetrce-foundation-v1-outcome1.pt`）**（[`spec/outcome_verifiers.py`](spec/outcome_verifiers.py) / [`train/ppo_outcome.py`](train/ppo_outcome.py) / [HF: kenaa/minetrce-foundation-v1](https://huggingface.co/kenaa/minetrce-foundation-v1)）
  - 定義無固定座標物理結果驗證器軌道（`OUTCOME_TRACKS`）：
    - `mechanics_farm`: `cobble_gen` → `sugarcane_farm` → `mob_farm_loot` → `iron_golem_farm`
    - `redstone`: `redstone_power_door` → `hopper_sorter` → `auto_smelter`
  - 凍結原版知識頭與感知編碼器，解凍 `experts.1..3`、`router` 與動作/價值頭（`18.93M` 可訓練參數），於無頭 1.21.1 以 `200 TPS` 完成 4 項核心任務（每任務 8×200 步，總耗時 `567.4s`）：
    - `cobble_gen`（`mechanics_farm`）：avg `+36.92`、max `+113.90`、結果觸發 `26` 次（avg `3.25`）
    - `sugarcane_farm`（`mechanics_farm`）：avg `+8.38`、max `+13.07`、結果觸發 `1` 次
    - `redstone_power_door`（`redstone`）：avg `+21.91`、max `+27.80`、結果觸發 `7` 次（7/8 回合達成活塞伸出或紅石燈供電）
    - `hopper_sorter`（`redstone`）：avg `+14.97`、max `+26.67`、結果觸發 `5` 次（5/8 回合達成比較器鄰接漏斗）
  - 本機 RTX 4050 [`eval_master.py`](env/eval_master.py)（3 trials/task）實測：平均推論延遲 `25.0 ms`（~40.0 Hz）、`redstone_circuit` **`18.0`（max `20`）**、`redstone_piston_gate` **`17.33`（max `30`）**、`end_crystal_combat` 存活率 **`100%`**（`avg_attack_ticks=85.3`，`activity_survival=0.870`）、`mob_farm_retention`（`mechanics_farm=0.935`）、`house_wall_retention` `1.0`。
- [x] **Phase 5D：100% 本機零 API RSI 資料飛輪（Cycle 1 ～ Cycle 4，`minetrce-flywheel-c1.pt` .. `c4.pt`）**（[`env/local_teacher.py`](env/local_teacher.py) / [`train/rsi_flywheel.py`](train/rsi_flywheel.py) / [HF: kenaa/minetrce-foundation-v1](https://huggingface.co/kenaa/minetrce-foundation-v1)）
  - **Cycle 1**：實作 `MistakeDetector`（15-tick 滑動視窗偵測 `spinning` / `stuck` / `whiffing`）與 `LocalRescueTeacher`（15×15×15 障礙跳躍＋`aim_delta` 鎖定），以 `minetrce-foundation-v1.pt`（Cycle 0）執行 24 回合 DAgger 採集＋本地物理驗證過濾（保留 `1,317` 步），並凍結知識頭進行 `bf16` 防遺忘重播微調（`4` epochs、`lr=1e-4`）。
    - 純原生閉環評測（Teacher OFF，8 回合 / 4 任務）：Cycle 0 → Cycle 1 `native_win_rate` `0.625` → `0.625`（`real_chop_wood` **`0.0` → `1.0`**、`real_build_redstone` `1.0` → `1.0`、`real_mine_ore` `1.0` → `0.5`、`real_combat_survive` `0.5` → `0.0`）、`spin_rate` `0.0` → `0.0`、`stuck_rate` `0.625` → `1.0`、`avg_items_gained` `1.125` → `0.5`、`promoted=False`（知識頭 `prereq_item_acc=1.0`、`unk_dyaw_cos=1.0`）。
    - 本機 RTX 4050 [`eval_master.py`](env/eval_master.py)（3 trials/task）：`avg_latency_ms=29.29 ms`、`end_crystal_combat` 存活率 **`1.0`**（`0.667` → `1.0`）、`redstone_circuit` `1.33`（max `2`）、`redstone_piston_gate` `3.0`（max `3`）。
  - **Cycle 2**（KL 錨定防遺忘＋障礙繞行／戰鬥救援升級）：升級 `LocalRescueTeacher`（`stuck` 時以體素左右淨空檢查＋`left`/`right` 側移偏航繞行 2 格牆／樹；戰鬥追擊 `sprint=dist>3.5`、近戰 `dist<=3.6` 揮劍、`health<0.60` 自動切換食物進食），並於 `rsi_flywheel.py` 加入 `--kl-coef 0.15` 凍結 Cycle 0 參考策略 KL 散度錨定與 **60% 重播／40% DAgger** 平衡採樣（`3` epochs、`lr=5e-5`）。DAgger 採集勝率由 `0.5417` 提升至 **`0.7917`**（保留 `1,582` 步）。
    - 純原生閉環評測（Teacher OFF，8 回合 / 4 任務）：Cycle 0 → Cycle 2 `native_win_rate` `0.625` → `0.375`、`spin_rate` `0.0` → `0.0`、`stuck_rate` `0.5` → `0.5`、`avg_items_gained` **`1.125` → `1.25`**、`promoted=False`（`real_build_redstone` `1.0`，`think_mode_acc=1.0`、`tool_tier_acc=0.997`、`prereq_item_acc=1.0`、`unk_dyaw_cos=1.0`、`unk_route_cos=1.0`）。
    - 本機 RTX 4050 [`eval_master.py`](env/eval_master.py)（3 trials/task）：`avg_latency_ms=31.88 ms`、**`redstone_circuit` `2.33`（max `3`，`redstone=0.958`）**、**`redstone_piston_gate` `5.33`（max `7`，`redstone=0.928`）**、**`mob_farm_retention` `5.67`（max `11`，`mechanics_farm=0.876`）**、**`house_wall_retention` `12.0`（max `13`，`building=0.991`）**、`end_crystal_combat` 存活率 **`1.0`**（`activity_survival=0.994`），驗證 KL 錨定有效防止專家遺忘。
  - **Cycle 3**（`movement_pos_weight` 修復 `jump` 類別權重＋即時觀戰節流優化）：於 `train_novice_from_scratch.py`（`compute_losses`）與 `rsi_flywheel.py` 加入 7 維移動按鍵 `pos_weight`（上限 `[1.0, 6.0]`，`jump` 權重 `2.63`）並記錄 `jump_rate`，以 `minetrce-flywheel-c2.pt` 執行 24 回合 DAgger 採集（保留 `1,525` 步）與 KL 錨定重播微調（`--kl-coef 0.10`、`3` epochs、`lr=5e-5`）；同步於 `companion_agent.py` 將 `_classify_voxel_grid` + `spectator.update` 節流為 `tick % 4 == 0`。
    - 純原生閉環評測（Teacher OFF，8 回合 / 4 任務）：Cycle 2 → Cycle 3 **`native_win_rate` `0.5000` → `0.8750`**（`real_chop_wood` **`0.5` → `1.0`**、`real_mine_ore` `1.0` → `1.0`、`real_combat_survive` **`0.0` → `0.5`**、`real_build_redstone` **`0.5` → `1.0`**）、**`jump_rate` `0.1554` → `0.1686`**（砍樹 `0.0833` → `0.4944`、戰鬥 `0.0` → `0.1618`）、`stuck_rate` `0.625` → `0.625`、`spin_rate` `0.0` → `0.0`、`avg_items_gained` `2.375` → `2.875`、**`promoted=True`**（知識頭 `think_mode_acc=1.0`、`tool_tier_acc=0.997`、`prereq_item_acc=1.0`、`unk_dyaw_cos=1.0`、`unk_route_cos=1.0`）。
    - 本機 RTX 4050 [`eval_master.py`](env/eval_master.py)（3 trials/task）：`avg_latency_ms=31.94 ms`、`redstone_circuit` **`4.33`（max `5`，`redstone=0.956`）**、`redstone_piston_gate` `1.67`（max `3`，`redstone=0.887`）、`mob_farm_retention` **`5.0`（max `5`，`mechanics_farm=0.971`）**、`end_crystal_combat` 存活率 **`1.0`**（`avg_attack_ticks=38.7`，`activity_survival=0.987`）、`house_wall_retention` `0.0`（`building=0.980`）。
  - **Cycle 4**（修復戰鬥後退 `S` 行為＋強化主動跳躍＋真實生存進度規劃）：於 `rsi_flywheel.py` 採用生存調優權重 `[1.2, 1.0, 1.0, 1.0, 3.5, 1.0, 1.5]`（強化 `JUMP` `3.5x`、壓低 `S` 至 `1.0x`）並追蹤 `back_rate`；`LocalRescueTeacher` 在 `health >= 0.55` 時強制禁用 `back=True`、主動逼近與跳躍揮劍，僅在 `health < 0.55` 且持食物時退後進食；同步將 `companion_agent.py` `auto` 模式升級為 `chop_wood` → `mine_stone_iron` → `survive_explore` 真實生存進度與 `EAT`（`hp<0.55`）／`COMBAT`（`≤8` 格）切換。以 `minetrce-flywheel-c3.pt` 執行 32 回合 DAgger 採集（勝率 `0.75`，保留 `2,048` 步）與 KL 錨定重播微調（`--kl-coef 0.08`、`4` epochs、`lr=5e-5`）。
    - 純原生閉環評測（Teacher OFF，12 回合 / 4 任務）：Cycle 3 → Cycle 4 **`back_rate` `0.0539` → `0.0129`**（**`real_combat_survive` 後退率由 `0.2471` 大幅降至 `0.0459`**）、`jump_rate` `0.4604` → `0.4453`（戰鬥 `0.4770` → `0.4694`）、`native_win_rate` `0.6667` → `0.6667`（`real_mine_ore` `0.6667` → **`1.0`**、`real_chop_wood` `1.0` → `1.0`、`real_combat_survive` `0.0` → `0.0`、`real_build_redstone` `1.0` → `0.6667`）、`stuck_rate` `0.5` → `0.6667`、`spin_rate` `0.0` → `0.0`、`promoted=False`。
    - 本機 RTX 4050 [`eval_master.py`](env/eval_master.py)（3 trials/task）：`avg_latency_ms=31.41 ms`、**`redstone_piston_gate` `15.33`（max `26`，`redstone=0.961`）**、`redstone_circuit` `2.33`（max `3`，`redstone=0.971`）、`mob_farm_retention` `3.0`（max `3`，`mechanics_farm=0.927`）、`end_crystal_combat` 存活率 **`1.0`**（`crystal_destroyed_rate=0.333`、`mob_killed_rate=0.333`、**`avg_attack_ticks=71.7`**、`activity_survival=0.987`）、`house_wall_retention` `0.0`（`building=0.972`）。

---

## Phase 6 — 真機 Minecraft 陪玩與前沿實驗（進行中）
- [x] **真機 `1.21.1` 多人伺服器人機陪玩與社交反應系統**（[`runtime/companion_agent.py`](runtime/companion_agent.py) / [`runtime/live_spectator.py`](runtime/live_spectator.py)）
  - 支援高空創造模式觀察者自動過濾（`observer_ignored`，不打擾 AI 自主生存）、落地靠近時眼神注視＋蹲起打招呼（防刷屏冷卻）、丟物品撿取感謝、主動護主與防誤傷保護（`apply_safety_guard`），並支援網頁即時切換 `Auto / Follow / Chop / Mine / Build / Stay`。
- [ ] **AI-to-AI 腦波直連實驗（Latent Vector Projector）**：探索不經文字、直接以連續隱藏向量（Soft-Token）在千問與 `minetrce` 之間傳遞空間意圖與長程規劃。
