# well_gen2 campaign — 升格輪：C3+C1 疊上 W1 完整載體＋C2 經濟化（用戶裁決 (a) 先跑）

**啟動**：用戶 2026-08-31 裁決「(a) 先跑、(b) 排後」。承 well_gen1（3/3 過 gate，wg1_read.md）。
本 spec 於任何分析執行前 commit；預測 P-WG2-1..5 分析前凍結。(b) 真獨立新井輪（C4/C5/非
crypto）排於本輪之後另立 spec。

## §0 紅線與窗口紀律（沿用 wg1）

- 全讀數 **dev < 2024-12-11**、零 frozen 接觸；null 實跑；過 gate ≠ 加冕。
- **W1 OOS 已消費（uni_007）**：本輪產物即使全過也只記為「W1v2 dev 配方」，驗證路徑=
  live-forward 或未來新資料窗，**不做任何 OOS 宣稱**。
- wg1 已知瑕疵修正：C1 特徵 σ* 改為 **per-fold train-window** 計算（消除全 dev 常數前視）；
  overlay 的 σ* 維持 W1 凍結配方原樣（dev 中位，載體忠實度優先）。

## §1 A1 — 交互消融（8 臂全登記，無中途加臂）

載體會計同 wg1（4H、段=6 bars、maker 2bps×|Δpos|、段年化 √365、等權 basket）。
組合語意：`pos = sig168 × 1[agree] × 1[keep_meta] × vol_size`（濾網先、sizing 後）。

| 臂 | 定義 |
|---|---|
| 1 base | sign-only TSMOM L=168h（wg1 基線，延續對照） |
| 2 overlay | W1 完整載體：sig × clip(σ*/σ, 0.25, 1.5) |
| 3 agree | base + ms-agree（sign(r_720h) 同號才持倉） |
| 4 abstain | base + meta-abstain（HGB walk-forward，棄權 train p 底部 20%） |
| 5 overlay+agree | |
| 6 overlay+abstain | |
| 7 agree+abstain | |
| 8 **full**（overlay+agree+abstain） | 升格候選配方 |

讀數：各臂 dev Sharpe / ann / 曝險 / 換手；**交互性**：Δ(5)−Δ(2)−Δ(3) 等成對加性檢查。
Gate：
- **G-A1a**：臂 8 full > 臂 2 overlay（W1 現行配方）且 > max(臂 5, 臂 6)（疊加有意義）。
- **G-A1b**（agree 在完整載體上存活）：臂 5 − 臂 2 > 0 且臂 5 > shifted-sig720 null p95
  （null 在 overlay 載體上重算 ×20）。
- **G-A1c**（abstain 邊際）：臂 8 − 臂 5 > 0 於 ≥3/4 walk-forward 年折（2021–2024），且
  pooled > permuted-keep null p95（在臂 5 載體上重算）。

## §2 A2 — C2 lead-lag 經濟化 rule probe（2 臂全登記）

規則（預登記，不掃參數）：alt 於每 6-bar rebalance 取 `s = −sign(r_btc,lag1 + r_eth,lag1)`；
持有 6 bars；8 alt 等權 basket；成本 maker 2bps 與 taker 7bps 雙報。
- 臂 R1 always-on；臂 R2 conviction 濾網：僅 |r_btc,lag1| > 1.5×σ_btc(EWMA span180) 時進場。

**G-A2**：任一臂 net@maker dev Sharpe > 0 且 > 20-offset circular-shift null p95。

## §3 預測預登記（P-WG2-1..5，分析前寫死）

- **P-WG2-1**：增益**次可加**（agree/abstain/overlay 機制部分重疊）；full 臂 dev Sharpe 1.2–1.4，
  高於 overlay 臂但低於個別 Δ 之和。
- **P-WG2-2**：G-A1b PASS——agree 在完整載體上存活（多尺度一致與 vol-sizing 正交性高）。
- **P-WG2-3**（最不確定）：abstain 疊在 overlay+agree 上邊際 Δ 縮水（過熱段與不一致段母體
  部分重疊）；預測 Δ>0 但 **可能不過** null p95。
- **P-WG2-4**：G-A2 兩臂 **FAIL**——換手成本吃掉 IC 0.04（maker 刀鋒、taker 死；L-CA 同構）。
- **P-WG2-5**：本輪產物=「W1v2 dev 配方」記錄件（非加冕）；若 G-A1a+b PASS 而 A1c FAIL，
  配方=overlay+agree（臂 5）。

## §4 裁決形狀

- G-A1a+b PASS → **W1v2 dev 配方立案**（記錄件），live-forward 監測換用 W1v2 之裁決交用戶；
  abstain 依 G-A1c 決定入不入配方。
- G-A1b FAIL（agree 不在完整載體存活）→ wg1 C3 讀數降級為「sign-only 載體限定」，
  W1 現行配方不動。
- G-A2 FAIL → C2 關係軸記為「統計真/經濟死」（與 cross_asset L-CA 同型），關閉 4H 執行域；
  存為未來低成本執行域（若出現）的登記資訊。
- 全部讀數與預測不符照實寫。

## §5 產出

`autoresearch/well_gen2/reports/wg2_a1.tsv`、`wg2_a2.tsv`、`wg2_read.md`；research_tree、
baseline 一行索引、記憶同步。程式碼走 worktree；commit 分層（spec／code／report）。
