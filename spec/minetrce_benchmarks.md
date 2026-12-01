# Minetrce Tier & Benchmark Specification (`Novice` → `Veteran` → `Master`)

本文件定義 **`minetrce`** 原生 Minecraft Skill-MoE Agent 的三階能力標準與客觀閉環量化驗收指標（於無頭 Minecraft `1.21.1` 實機伺服器中測試，嚴禁靠作弊座標提示取代 3D 方塊/實體感知）。

---

## 一、三階領域劃分與專家配置

| 階級代號 | 啟用專家（Active） | 凍結專家（Frozen） | 核心能力領域 |
| :--- | :--- | :--- | :--- |
| **`minetrce-novice`** | `activity_survival`<br>`building` | 無（從零訓練底座＋兩專家） | 基礎地面導航與跑跳、識別並砍伐原木、識別並挖掘煤炭/鐵礦、近戰追蹤擊殺敵對生物（殭屍）、依藍圖建造 5×5 基礎豆腐屋。 |
| **`minetrce-veteran`** | `activity_survival`<br>`building`<br>`mechanics_farm` | `building`（保留基礎建造手感） | 完整結構房屋建造、多方塊合成鏈與熔煉、地獄（Nether）地形避險與烈焰使者戰鬥、搭建基礎水流/光照控制生怪農場。 |
| **`minetrce-master`** | `activity_survival`<br>`building`<br>`mechanics_farm`<br>`redstone` | `building` | 終界（The End）末影龍通關戰鬥與水晶破壞、複合高效率生怪農場、紅石比較器/中繼器/活塞時序邏輯與自動機關。 |

---

## 二、客觀驗收指標（Benchmark Graduation Criteria）

### 1. Novice（新手階）基準測試（5 大閉環任務，每任務多輪隨機測試）
> **感知紀律**：`chop_tree`、`mine_ore`、`combat` 任務中 `GoalPacket.target_rel_xyz` 一律設為 `(0, 0, 0)`，模型必須完全透過 `15×15×15` 3D Voxel 網格與實體列表自主定位目標。

| 任務 | 核心量化指標 | 合格線（Pass） | 優秀線（Graduated） |
| :--- | :--- | :---: | :---: |
| **`explore`** | 抵達目標半徑 2.5 格成功率 (`reached_rate`) | ≥ 60% | ≥ 90% |
| **`chop_tree`** | 實測敲掉原木數 (`logs_broken / 4`) | ≥ 1 格 (25%) | ≥ 3 格 (75%+) |
| **`mine_ore`** | 實測挖到煤炭礦數 (`ores_mined / 6`) | ≥ 1 格 (17%) | ≥ 4 格 (67%+) |
| **`combat`** | 存活率 (`alive_rate`) / 擊殺殭屍率 (`zombie_killed_rate`) | 存活 ≥ 80%、擊殺 ≥ 33% | 存活 100%、擊殺 ≥ 80% |
| **`build_tofu_house`** | 實測放置橡木木板數 (`planks_placed / 13`) | ≥ 4 格 (31%) | ≥ 10 格 (77%+) |
| **系統共通** | 專家路由純度 (`routing_purity`) & 推論延遲 | 路由 ≥ 95%、延遲 < 50ms | 路由 ≥ 98%、GPU < 15ms |

### 2. Veteran（老手階）預定基準指標
- 地獄生存 5 分鐘存活率 ≥ 80%、擊殺烈焰使者取得烈焰棒成功率 ≥ 50%。
- 20×20 區域內完成 2 層完整屋頂木屋（含門/火把/工作台/熔爐）放置完整度 ≥ 85%。
- 單層水流摔落生怪塔結構完整度 ≥ 85% 且可正常生怪運作。

### 3. Master（大師階）預定基準指標
- 紅石時脈／比較器分類機／活塞門電路正確觸發率 ≥ 90%。
- 終界生存＋摧毀終界水晶＋擊殺終界龍通關率 ≥ 50%。
