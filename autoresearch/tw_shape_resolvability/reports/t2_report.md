# TWD-DAT-006 L-TSM06 形狀子句可解析度重測 研究報告

**日期**：2026-10-18 | **Config**：tw_daily 台股（mom60 top-10 × breadth 五分位，非 RL） | **Campaign**：`tw_shape_resolvability` | **Trial**：S1（old 臂 bootstrap；K2 停） | **研究類型**：Data（confirmatory）

---

## 1. 實驗設定

| 欄位 | 值 |
|------|-----|
| Trial ID | `TWD-DAT-006/S1`：`t0/s1_old.json`、`t0/s1_full.json`、`t0/s1_summary.json`（＋ `t0/s1_boot_L20_dev_all.npz`，gitignored） |
| 研究類型 | Data（confirmatory；凍結預測＋K 條件；全部是已花面 dev_all／dev_wvalid／inner_val） |
| Git Hash | 設計凍結 `c9e79fc`（§0 卡片＋§7 操作化，早於第一筆結果）→ S1 `1d1d144` → S2（本 commit：三圖、T1／T2、design §8–§11） |
| 時間戳 | 2026-10-18（台北）；S1 T0 `generated_at` 09:43 UTC，`git_head` ＝ `c9e79fc` |
| 假說卡 / 實作 | HH-946（HypothesisLead 產卡 HH-913，源自 TWD-DAT-005 D2，HH-911 Approve）；S2 收尾 HH-1175 |
| Branch | `research/TWD-DAT-006` |
| Platform | `PLATFORM_VERSION` 1.12.0；每筆 T0 帶 `code_hash` `8b7652e4…`、`wrapper_sha256`、`git_head`、`script_sha256`（6 支被呼叫腳本）、`data_manifest_hash`、`platform_version` |
| data_manifest_hash | `tw_daily.bars`（`end=2026-09-04`，經 `modules.input_pin`）content sha `a1248da7…`；`tw_xsec_exec.pkl` `9b6f5b19…` |

### 資料來源與驗證

- 輸入走 `tw_pool_fix_triage/tools/s2_g2.inputs()` 的 pin（`modules.input_pin` 驗 content sha，不符即停），與 TWD-DAT-005 S2 同一路徑；K1 逐位重現即輸入未漂移的直接證據。
  S1 的 run log 沒有記下 `sync_mirror.py --ensure` 的輸出；S2 只讀 T0、不讀 `Datas/`。
- 兩臂池明寫：old ＝ `pool_mask(..., "aprime", fixes=())`；full ＝ `fixes=("turnover_raw", "floor_raw_prev", "lock_same_track")`，程式內 assert 等於 `common.POOL_FIXES`。
- 逐日序列以 `tw_breadth_sizing/tools/s1_k1_feasibility.py` 的函式原樣算出（`breadth_series`、`top_k`、`cohort_frames`、`day_net`、`quintile_table`）。
- `modules/`、`tools/`、`configs/`、`tests/` 相對 `main` 零 diff；`design.md` §0／§7 自 `c9e79fc` 起零 diff。

### 訓練命令

```bash
uv run python autoresearch/tw_shape_resolvability/tools/s1_shape_boot.py   # K1 + old 臂 bootstrap（K2 判斷）→ t0/s1_*.json、npz（約 6 s）
uv run python autoresearch/tw_shape_resolvability/tools/s2_figures.py      # 只讀 T0 → reports/fig_*.png
```

### 參數 Diff（vs TWD-DAT-005 S2 `s2_bsz.py`）

| 參數 | 前次值 | 本次值 |
|------|--------|--------|
| 讀數 | 五分位點估計、負步數 | 同左 ＋ **交易日移動區塊 bootstrap**（L＝20、B＝1000、seed 946、每次重切五分位） |
| 池 `fixes` | `()` 與 `POOL_FIXES`（後者依賴預設） | 兩者都明寫字面值 |
| 其餘（載體 mom60 top-10、H＝20、成本 `no_discount`、面、輸入 pin） | — | 不變 |

---

## 2. 超參數快照

本卡不訓練模型。bootstrap 規格：

| 項 | 值 |
|---|---|
| 資料列 | 每交易日一列 (breadth, cohort net)，dev_all n＝1391（2019-04-17～2024-12-31） |
| 區塊 | 移動區塊，L＝20（＝持有期 H）；敏感度 L＝10、40（只報） |
| 重抽 | B＝1000；每次 ⌈n/L⌉ 個起點、均勻取自 0…n−L，接起截到 n；兩臂共用起點（成對） |
| 分位 | 每次 `pd.qcut(b*, 5)` 重切；有效 1000／無效 0 |
| 亂數 | `np.random.default_rng(946)` |

---

## 3. 讀數分析＋對齊原則表

### 標配圖的替代（本卡沒有策略淨值、也沒有折）

| 標配圖 | 本卡替代 | 理由 |
|---|---|---|
| 累積淨值 vs null 帶 | `fig_quintiles.png`：兩臂五分位點估計 ＋ old 臂 bootstrap 90% 帶 | 本卡的「null」是抽樣雜訊本身；帶就是每個分位均值的 5–95 百分位 |
| 逐折 bar（Q1／中位） | `fig_steps.png`：四個相鄰步的 bootstrap 中位 ＋ 90% CI，三個面 | 形狀子句的單位是「步」；CI 扮演逐折 bar 的離散角色 |
| 裁決診斷圖 | `fig_verdict.png`：負步數分布｜各面／區塊長的 P vs [0.3, 0.8] 與 K2＝0.5｜Q3→Q4 步分布＋兩臂點估計 | 同職責 |

### 3.1 觀察

![五分位與抽樣帶](fig_quintiles.png)

- 兩臂點估計幾乎重疊；差別只在 Q3、Q4 兩個點交換高低（old +180／+165，full +148／+180）。
- old 臂 bootstrap 90% 帶在每個分位都寬 400～900 bps；Q3、Q4 的帶下界都在 0 以下。
- 點估計本身是 U 形（Q1 +654 → Q3/Q4 ≈ +165～+180 → Q5 +460），「近單調」只對 Q1→Q4 的前三步成立。

![相鄰步](fig_steps.png)

- dev_all 相鄰步中位 −342／−88／+14／+255；**四步的 90% CI 全部跨 0**（Q1→Q2 上界 +45、Q4→Q5 下界 −184 也跨）。
- dev_wvalid、inner_val 同樣四步全跨 0；inner_val 的中位在前三步都為負（−361／−245／−250），所以它的 P 最高（0.799）。

![裁決診斷](fig_verdict.png)

- 負步數分布 0／1／2／3／4 ＝ 7／107／501／352／33：最常見的是 2 步，3 步次之；舊池的 3 與修正池的 2 是分布的兩個眾數。
- P 對區塊長不敏感（L＝10 0.384、20 0.385、40 0.440），全部 < 0.5。
- Q3→Q4 步的 bootstrap 中位 +14，old −14.7 與 full +32.2 都落在分布中段，CI [−269, +277]。

### 3.2 推理

- **「3/4 → 2/4」不是池的效應。** 同一個舊池，重抽就有 50.1% 機率得到 2 步、35.2% 得到 3 步。TWD-DAT-005 看到的翻面，是點估計在一個本來就擲幣的計數上換了邊。
- **最弱的一步本來就不是讀數。** Q3→Q4 的 CI 寬約 ±270 bps，卡片期望 ±50 bps，低估 5 倍以上。原因是每個分位只有約 278 日，且 cohort net 以 20 日重疊、區塊內高度自相關；有效樣本遠小於 278。
- **Spearman 子句在寬面也解析不了。** Spearman(breadth, mom60 net) 的 90% CI：dev_all [−0.158, +0.099]、dev_wvalid [−0.226, +0.056] 都跨 0；只有 inner_val [−0.347, −0.026] 不跨。
  這和 L-TSM06 claim 原文「強度為 inner-val 面限定」一致，但說明寬面上連「負相關」都不是可解析的讀數，卡片選項 (a)「Spearman 為負；階梯解析不了」在 dev_all 不完全成立。
  （registry 的決定性讀數是 mom20 dev_wvalid Spearman +0.021 → +0.016，本卡未重測；這裡是 mom60 的只報讀數。）

### 3.3 對齊原則表

本研究不是 RL，不命中 `_common.md` §3 的 P-RL 原則表，此節不適用。

---

## 4. 評估結果

### 本次指標（mom60／aprime 池）

| 面 | 臂 | n | 點估計五分位（bps） | 點負步 | P(負步 ≥ 3) | Q3→Q4 90% CI | Spearman 點／90% CI |
|---|---|---|---|---|---|---|---|
| **dev_all L20（判準）** | old | 1391 | 654／290／180／165／460 | 3 | **0.385** | **[−269, +277]** | −0.037／[−0.158, +0.099] |
| dev_all | full | 1391 | 655／300／148／180／472 | 2 | 未跑（K2） | 未跑 | −0.036／— |
| dev_all L10（只報） | old | 1391 | — | — | 0.384 | [−283, +294] | — |
| dev_all L40（只報） | old | 1391 | — | — | 0.440 | [−282, +296] | — |
| dev_wvalid L20（只報） | old | 1184 | 785／327／250／176／421 | 3 | 0.567 | [−385, +247] | −0.082／[−0.226, +0.056] |
| inner_val L20（只報） | old | 700 | 735／480／90／−180／−63 | 3 | 0.799 | [−758, +199] | −0.221／[−0.347, −0.026] |

成對差（§7.5，兩臂共用起點）：需要 full 臂 bootstrap，K2 下未算。

### 交叉核對

| 核對 | 結果 |
|---|---|
| K1 old 臂 vs `tw_breadth_sizing/reports/stageA_k1.tsv`（sha `18fea58f…`），五個分位 | 最大差 4e-5 bps ✓；負步 3 ＝ 3 ✓ |
| K1 full 臂 vs TWD-DAT-005 `stageA_k1_full.tsv`（sha `f5fe2ff8…`） | 最大差 4e-5 bps ✓；負步 2 ＝ 2 ✓ |
| `s2_figures.py` 由 npz 重算 P、Q3→Q4 CI、五分位 CI、負步分布，與 `s1_old.json` 相等 | ✓（程式內 assert） |
| `design.md` §0／§7 自 `c9e79fc` 起零 diff；S1 T0 `git_head` ＝ `c9e79fc`（結果晚於凍結） | ✓ |

### 凍結預測逐條對照（design.md §0 第 5 欄、§7.3）

| # | 預測（凍結） | 讀數 | 判定 |
|---|---|---|---|
| 成立 | 兩臂 P 都在 [0.3, 0.8]，且兩臂 Q3→Q4 90% CI 都跨 0 | old：P 0.385、CI 跨 0；full：未測（K2） | **old 臂半句命中；full 臂半句未測**——依 K2 不判「成立」 |
| 不成立 | P_old ≥ 0.8 且 P_full ≤ 0.3 | P_old 0.385 | **不成立**（排除） |
| 兩者之間 | 其餘組合，照實回報 | — | 不適用：K2 先於 §7.3 判準停下 |
| 期望 | P 0.3–0.8；Q3→Q4 CI 寬約 ±50 bps | P 0.385 命中；CI 約 ±270 | P **命中**；CI 寬 **未命中**（低估 5 倍以上） |
| K1 | old Q3／Q4 重現 +180／+165、full +148／+180，差 ≤ 1 bps；負步 3／2 | 差 0.00 bps；負步 3／2 | 通過 |
| K2 | P_old < 0.5 → 停在 old 臂 | 0.385 | **觸發** |
| 已花面 | 只用 dev_all／dev_wvalid（＋ inner_val 只報），不碰 FROZEN、不碰 2026-09-03 之後 | 照做（資料至 2024-12-31） | 遵守 |

---

## 5. 決策（草案，裁決權在 ResearchReviewer）

| 規則 | 條件 | 讀數 | 判定 |
|---|---|---|---|
| K1 | 點估計重現 | 差 0.00 bps | 通過 |
| **K2** | P_old < 0.5 → 停在 old 臂 | 0.385 | **觸發：原形狀子句一開始就解析不了** |
| §7.3 不成立 | P_old ≥ 0.8 且 P_full ≤ 0.3 | 0.385 | 排除 |

- **Decision**：K2 停（不是 GateFail，也不寫成「成立」）。不需要 Q3／Q4 進出池名字清單。
- **改寫建議（交 Librarian，Approve 後）**：L-TSM06 的 TWD-DAT-005 附註由「翻（形狀子句）」改記「量測粒度不足」；
  claim 改為「inner-val 面 Spearman 為負（可解析）；寬面 Spearman 與五分位階梯在此樣本下皆解析不了」，拿掉「形狀在放寬面後仍成立」半句。
- **下一步**：見 `design.md` §11（卡片 9）。

---

## 6. 完整診斷

1. **K2 讓卡片的二元判準只判了一半。** 「成立」要兩臂，K2 在 old 臂就停。這是卡片設計刻意的便宜路徑：old 臂既然解析不了，full 臂的 P 無論多少都不會讓 L-TSM06 的形狀子句變成可用讀數。
   ResearchReviewer 需要裁定的是：K2 停的結論是否足以支撐「翻 → 量測粒度不足」的改記（本報告的建議是足以）。
2. **卡片的期望量級低估了 CI 5 倍以上。** ±50 bps 的直覺大概來自「−15 bps 的一步」本身的量級；實際上單一分位均值的 90% 帶寬就有 400～900 bps。
   日後「近單調」類卡片的凍結預測，先用本卡的 CI 寬當先驗。
3. **inner_val 的 P 0.799 不是反證。** 那是 claim 原本的面（n＝700，最低 breadth 分位集中在 2021–2022），P 貼近 0.8 但 Q3→Q4 CI 仍跨 0；四個相鄰步也全部跨 0。
   它只說明 inner_val 上「前三步為負」的傾向較強，不說明形狀可解析。
4. **14 條含「單調」的 claim 可用同一支工具篩。** `s1_shape_boot.py` 的 bootstrap 部分不依賴載體，換 `net`／`b` 序列即可；本卡跑一臂含敏感度約 6 秒。
   是否晉升到 `tools/` 由 HypothesisLead 開卡時決定（本卡不開格）。
5. **已花面。** 全部讀數來自已用過的面；本卡只量讀數的抽樣分布，不產生新的樣本外證據。

---

## 7. 附件

- 設計（凍結）：`../design.md`（§0／§7 commit `c9e79fc`，早於第一筆結果；§8 S1 紀錄；§9–§11 為卡片 7–9）
- T0：`../t0/s1_old.json`、`../t0/s1_full.json`、`../t0/s1_summary.json`、`../t0/s1_run.log`；`../t0/s1_boot_L20_dev_all.npz`（gitignored；sha256 `1cb60023…`，由 `s1_shape_boot.py` 決定性重生）
- 圖：`fig_quintiles.png`、`fig_steps.png`、`fig_verdict.png`（`../tools/s2_figures.py`，只讀 T0）
- T1：`t1_brief.md`
