# design.md — TWD-LBL-005：13:00 漲幅榜分母的價軌位移量測

**假說卡來源**：HH-102（HypothesisLead 產卡，使用者 2026-09-30 批准並改派 RLHF_Quant）
**parent**：TWD-LBL-002（`tw_stock_xsec_daily`）
**stage**：confirmatory（預註冊：§5 凍結預測 + §6 kill 條件）
**依賴**：HH-101 / TWD-DAT-002（池層曝險量測）已於 2026-09-30 給出可引用結論，見 §0.1

> **本檔在第一筆結果之前 commit。**凍結欄位＝§1–§6。§7–§9（結果 / 裁決 / 後果）由執行與 ResearchReviewer 填。
> 本檔與 HH-102 issue 描述衝突時，以使用者 2026-09-30 `[範圍修訂]` 留言為準。

---

## 0. 執行前提

### 0.1 HH-101 的依賴已解除（可引用）

HH-101（TWD-DAT-002）Stage A/0/B 的結論：bug (a) 的還原價衛生篩在池層位移 **≤ 0.02 bps/場**、
兩池差 **0.018% 名字**，B1／B2／K2 全通過，並明文交辦：

> 建議：不需為 bug (a) 改池、不需重跑。用 `orig` 池執行即可，讀數可引用。

**本卡據此以 `orig`（現行 `pool_mask(..., "aprime")`）池執行**，不套 HH-101 的 `fixB` 變體。
這是依賴的解除方式，不是繞過：HH-101 量到的位移比本卡的 K2 門檻（10 bps）小兩個數量級。

### 0.2 資料與機器

- 機器 host-mac-a（`needs_cuda: false`、`ram_gb: 16` ⊆ 24 GB）。
- **SMB 分享 `/mnt/research-datas` 在 host-mac-a 為 Permission denied**（HH-101 §6 第 6 項的同一個未解阻塞）。
  因此 `Datas/tw_xsec_exec.pkl` 與 `Datas/tw_min_close_panel.pkl` 都取不到，
  **依 HH-101 先例由 `tw_min.klines` / `tw_daily.bars` 等價重建**，寫到 `$HOME/hh102/cache/`（不寫鏡像）。
- **鏡像是唯讀的**：`$HOME/.cache/rlhf/Datas` 只由 `sync_mirror.py` 寫入（HH-105／HH-115）。本卡一個位元都不寫進去。
- `tw_min_close_panel.pkl["last"]` ≡ `build_exec.py` SQL 的 `px_last`（每日最後一筆 1min close，RAW）。
  本卡用重建的 exec cache 的 `px_last` 當 1min 軌前收，**不另外重建那個 pkl**。

### 0.3 口徑凍結（逐字不動 parent）

| 項目 | 取值 | 出處 |
|---|---|---|
| 池 | `pool_mask(p, ex, "aprime")` | `tools/tw_xsec/common.py` |
| 成本檔 | 58.5 / 47.1 / 38.0 bps（隔日沖） | `common.py` `COST_TIERS` |
| null 協定 | 隨機選股 bootstrap（1000 draws）+ circular-roll（20 offsets） | `g1_baselines.py` §B / §D |
| label | 不動 | parent design §5 |
| 執行腿 | V 窗（buy 13:00–13:25(t)，sell 09:01–09:15(t+1)） | parent design §2 |

---

## 1. 動機

**L-TWX06**（NoGo，2026-09-07）判「明天誰上交易所漲幅榜」在可交易口徑下不可預測（hit@1 **1.12×**），
且被 `2b3e341` 標了 `invalidated_by`，偏差方向**偏悲觀**。
**L-TRI03**（NoGo，2026-09-17）已量到具名位移：1min 軌前收算的 gainer-1300 比「A′ 同臂」高 **+30 bps**，
並明文建議「值得以 1min 軌重讀後再決定是否改寫 L-TWX 結論」。

T1(b) 排序中，18 條 `invalidated_by` lesson 只有這一條同時滿足：偏悲觀 ＋ 已有具名前導位移 ＋ 重測成本低。

## 2. 目的

決定 L-TWX06 是「被儀器污染的 NoGo」還是「乾淨的 NoGo」。兩個答案都改地圖：
前者撤回一條結論，後者把一條 medium 信心 lesson 升為可引用、並回收一支 `invalidated_by` 旗標。

## 3. 機制與對手方

- **誰付錢**：13:00 的交易所漲幅榜是散戶注意力的集合點；隔日開盤追價的人付錢。
- **他為什麼願意輸**：買「已經在漲」的顯著性訊號，付隔夜跳空溢價。
- **為什麼還沒被套利掉——誠實回答：很可能已經被套利掉。**
  L-TWX06 原判 1.12×、L-TRI02 四池臂全死於凍結 kill、L-TSM10 量到當沖三大選股指標在日內腿**單調反向**。
  **本卡的立案理由不是「這裡有 edge」，而是「這扇門是被分母錯軌關上的，關門的成本已經付了，開門的成本極低」。**
  讀數仍 ≤ 隨機 p95 也是有價值的地圖修正。

## 4. 變動（相對 parent，**只換價軌一軸**）

13:00 漲幅榜的**分母**從 `tw_daily.bars` 的 `raw_close(t−1)`（還原價軌）改為 **1min 軌前收**（同軌相除，L-TSM12 / L-OP07）。
程式上的具名位點（`tools/tw_xsec/common.py`，現行 `origin/main` `d8d8a33`）：

| 位點 | 現行式子 | 本卡的同軌式子 |
|---|---|---|
| `board_change_intraday()` L197 | `preclose_raw / p.raw_close.shift(1) - 1` | `preclose_raw / px_last.shift(1) - 1` |
| `locked_at_1300()` L242 | `ex["p1300"] / p.raw_close.shift(1) - 1` | `ex["p1300"] / px_last.shift(1) - 1` |

兩處的分子都來自 1min exec cache（`ppc_a` / `p1300`），分母卻來自日線還原價軌 ⇒ 跨軌相除。
`px_last` 與 `p1300` 同為 `tw_min.klines` 的 RAW 1min close ⇒ 同軌。

**label 定義、成本檔、null 協定、折界逐字不動。** 除上表兩行以外不改任何判準。

### 4.1 前提校正（開工時發現，寫進凍結檔以免結果被誤讀）

讀 `g1_baselines.py:70` 後確認：**parent 的 A′「gainer」rank 臂用的是 `board_change_prev`**
（`raw_close(t−1)/raw_close(t−2)`，**同軌**，昨日收盤對收盤的漲幅榜），**不是 13:00 盤中榜**。
L-TRI03 的「A′ 同臂」是 tristate 以 `ex["p1300"]/p.raw_close.shift(1)` **重建**的 13:00 榜，
與 A′ §1.1／§1.4 實際跑的臂**不是同一張榜**。

因此跨軌污染在 parent 的實際影響範圍是：

- **會咬**：`locked_at_1300`（aprime 池成員 ＋ `xboard100` 的 buyable 項）、`board_change_intraday`（目前只在 `g0_census.py` 當普查欄）
- **不會咬**：A′ §1.1／§1.4 的 gainer rank 臂（同軌）、`xboard100` 的榜身（`p_full.raw_return.shift(-1)`，同軌日線）

本卡**不因此縮減範圍**——仍照 §4 做同軌修正並量位移，但 §5 的判定必須分開報「13:00 榜臂」與「L-TWX06 的 1.12×」兩個讀數，
不得把前者的位移當成後者的位移。這條校正本身就是交付物之一。

## 5. 凍結預測

| # | 分支 | 判準 |
|---|---|---|
| **P1 成立** | 13:00 榜臂位移 | 以 1min 軌重建後，gainer-1300 的 `net@38.0` 相對同池跨軌同臂位移 **≥ +20 bps**（L-TRI03 的 +30 為 anchor） |
| **P2 成立** | L-TWX06 可預測性 | `xboard100` hit@1 比值由 **1.12× 上修到 ≥ 1.30×** |
| **P3 不成立** | 位移太小 | 位移 **< 10 bps** |
| **P4 不成立** | 過不了 null | 位移存在但 `net@43.5`（當沖主檔）仍 ≤ 同頻率隨機 p95 |

**先驗：位移存在（L-TRI03 已量到，90/10），但仍不過 null（70/30）。**

> **DoD 判準（刻意寫成這樣）：量到位移即成功，不是過 null 才成功。**
> 否則這張卡會被自己的判準判死——先驗已經說了它大概過不了 null。

**位移的成本不變性（開工時的解析結論，預先寫明以免被當成湊數）**：
兩臂同 K、同 non-sticky、同交易次數 ⇒ 成本是常數項 ⇒
`位移(net@38.0) = 位移(net@58.5) = 位移(gross)`。因此 P1 的門檻在哪個成本檔量都一樣，不存在挑成本檔的自由度。

## 6. Kill 條件

| # | 條件 | 動作 |
|---|---|---|
| **K1** | 修正後 2019 的分母相對 2020–24 出現 **> 5%** 的系統性 level shift | **停**——修法把第二個 bug 引進來了 |
| **K2** | 位移 **< 10 bps** | **當場結案**：把 L-TWX06 的 `invalidated_by` 清掉、升為乾淨 NoGo，不做後續 |

**K2 的便宜前置閘（照假說卡「可行性」欄）**：先只重建榜、只印新舊兩張榜的**名字交集**與 `net@38.0` 位移。
**交集 > 95% ⇒ 位移不可能有 30 bps ⇒ 當場觸發 K2**，不碰 null、不碰四折。

### ⚠ 洩漏紀律（硬約束）

**L-TWX09**：台股四個 TEST 面已被具名花掉，同資料跨度上的任何新 label 都是 in-sample。
**本卡只產出位移量測，不得產出 edge 宣稱。** 要宣稱只能另開 forward 卡。
只在 DEV 讀；frozen/TEST 面不碰。

---

## 7. 結果

（由執行填）

## 8. 裁決草案

（由執行填草案，ResearchReviewer 裁決）

## 9. 後果

（關了哪個軸、開了哪個 thread）
