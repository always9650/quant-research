# well_gen1 campaign — 北極星新井生成第一輪（打破「單標的×方向符號×固定h×平均IC」）

**啟動**：用戶 2026-08-31 指示「下一步回北極星——新井生成」。依 `_common.md §★` 協定：
agent 自主執行生成→離線 gate→排序→（過門檻才）升格，第 5 步回報待裁決。
本 spec 於任何分析執行前 commit（L-S2-04 紀律）；預測 P-WG-1..4 分析前凍結。

## §0 紅線與窗口紀律

- **零 frozen 接觸**：所有讀數限 **dev 窗 < 2024-12-11**（= `final_oos.OOS_START`，W1 已消費
  OOS 起點；亦早於 L-FT01 已消費窗之外的任何未讀資料——本輪不產生任何 OOS/frozen 宣稱）。
- 過 gate ≠ 加冕：過者進入「升格候選」，下一步（RL sizing/棄權 或 frozen 加冕）**必須另立
  spec + 用戶裁決**（P-METHO-01 紀律不降）。
- 所有 null 實跑（≥20 offsets pooled，L-UNI-06）；讀數對不上預測如實寫。
- 收口時記錄各候選的資產類別歸屬與尾部重疊預估（L-ES-02：分散邊界=資產類別）。

## §1 候選格子登記表（Step 1 生成；矩陣 = dataprocess × label × 框架 × horizon）

| 格 | 打破的假設 | dataprocess | label | 目標框架 | horizon | 本輪 |
|---|---|---|---|---|---|---|
| **C1 meta-abstain-W1** | 平均 IC → 條件棄權 | 4H 規則觀測特徵（vol 比/動量強度/廣度/翻轉齡） | 「本 rebalance 段淨報酬>0」二元 | 棄權 meta on 活井 W1（L-ES-03 合規：載體自帶正 premium） | 24h 段 | **執行** |
| **C2 lead-lag** | 單標的 → 關係 | BTC/ETH 滯後 4H 報酬 | alt fwd 24h log return | 關係 IC probe（IC-only，B 類決策邊界） | 24h | **執行** |
| **C3 ms-agree** | 固定 h → 多尺度一致 | sign(r_168h) × sign(r_720h) | —（規則載體） | W1 變體：僅雙尺度同號時持倉 | 168h+720h | **執行** |
| C4 vol-label sizing | 方向符號 → 二階 | — | fwd RV quantile | W1 sizing overlay 增量（須勝既有 EWMA vol-targeting，L-UNI-04） | 24–72h | 登記延後（增量測試設計待 C1 結果定形） |
| C5 path-signature | summary-stat 編碼盲區 | log-signature depth 2 | 方向+vol 雙 label | 編碼 gate（oracle-MI） | multi | 登記延後（實作預算另排；根因 A 家族性檢驗） |

## §2 三格的 gate 協定（凍結）

**共通**：crypto universe9 4H（`Datas/universal/`，`tsmom_scan.load_close`）；成本 maker 2bps
per-side × |Δpos|（W1 同口徑）；年化 √2190；basket = 等權跨 symbol。

- **G-C1**：母體 = per-symbol rebalance 段（W1 網格 L=42/H=6 bars，dev）。label = 段淨報酬>0。
  特徵（reb 時點因果）：σ_t/σ*、|r_168|/(σ√42)、順勢短動量 sig·r_6、跨標的符號廣度、翻轉齡。
  HGB walk-forward 年折（train 累積 ≥3y → test 1y，test∈{2021,2022,2023,2024→12-10}）。
  棄權 = 每折 p(pay) 底部 q=0.2（τ 取自 train 分位）。
  **PASS 判準**：basket dev ΔSharpe（棄權後−基線）> 0 於 ≥3/4 折，且 pooled ΔSharpe >
  20× permuted-prediction null p95。
- **G-C2**：特徵 = BTC lag-k（k=1..6 bars）+ ETH lag-1 4H log return；label = 8 alt fwd 6-bar
  log return；pooled Spearman IC（跨 alt×時點）。null = 24 circular offsets pooled |IC| p95。
  **PASS 判準**：任一特徵 pooled |IC| > null p95 且符號在 ≥6/8 alt 一致。
- **G-C3**：pos = sig168 若 sign(r_168h)==sign(r_720h) 否則 0（vol overlay 前後兩口徑皆報）。
  **PASS 判準**：dev basket net Sharpe（agree）> 基線 W1-dev 且 > 20× 隨機 circular-shift
  sig720 null p95；另報曝險比。

## §3 預測預登記（P-WG-1..4，分析前寫死）

- **P-WG-1（C1）**：AUC 0.52–0.56（載體恐=vol-regime，與既有 vol-sizing overlay 部分重複；
  6b/6c「好壞觸發於進場點不可分」同機制）→ **預測 FAIL gate**（ΔSharpe 正但不超 null p95）。
- **P-WG-2（C2）**：4H lead-lag 2021 後已衰減 → **預測 FAIL**（pooled IC 不超 24-offset null p95）。
- **P-WG-3（C3）**：**預測 PASS**——L-UNI-03（慢活快死）+ 慢速第二載體 L≥720h open thread：
  曝險降至 ~50–65%、dev Sharpe 升且超 null p95；ann 絕對值降。
- **P-WG-4**：本輪 ≥1/3 過 gate；過者=升格候選，下一步另立 spec 待裁決（RL 不自動開）。

## §4 裁決形狀

- 過 gate → 進升格候選表（排序按 gate margin）；本輪**不做**任何 OOS/frozen 動作。
- 全滅 → 回報「本輪三格死在哪個假設」，C4/C5 升為下輪優先。
- 讀數與預測不符照實記；C3 若 PASS 但機制=純曝險縮減（per-exposure Sharpe 未升）須降級註記。

## §5 產出

`autoresearch/well_gen1/reports/wg1_{c1,c2,c3}.tsv`、`wg1_read.md`；research_tree、baseline
一行索引、記憶同步。程式碼走 worktree；commit 分層（spec／code／report）。
