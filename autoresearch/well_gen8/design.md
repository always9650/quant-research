# Design — well_gen8（棄權 meta-label 一般化；北極星「校準+棄權」井，用戶裁決順序第二，2026-09-07 裁決先做）

> **預登記凍結（2026-09-07）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10；W1 段 ts + 24h ≤ 2024-12-11）。
> 打破的共同假設：「模型預測方向」→ **第一模型（W1 規則）判方向、第二模型只判「這一段值不值得持有」**（R-CT01 校準+棄權從 BTC 1min 推廣到 W1 段級）。
> well_gen7 教訓：目標必須是**段損益符號**而非訊號翻轉（翻轉可測但棄權誤殺正 carry 段，L-WG7-01）。

## 承接
- wg2 meta-keep（W1v2 組件）：HGB 於 5 個段特徵（sigma_ratio / mom_strength / trend_r6 / breadth / flip_age）判 y = 1[sig·seg_fwd − 翻倉成本 > 0]，τ = train 機率 0.2 分位，dev 邊際 +0.067 > permuted-keep null 0.035、3/4 折；frozen W1v2 +0.351（含 keep）。**本井不重做 meta-keep**，而是問：把校準+棄權做成「一般化的第二模型」是否對 W1v2（已含 keep）仍有增量。
- R-CT01 / feedback_confidence_msp_standard：置信度統一用 **MSP**（temperature 校準後 max softmax prob），帶狀 p95–99 棄 top 1%，禁回歸差值當置信度。
- L-WG7-01：null 必用 shuffled-keep（各幣內置換）；四檢查含 ex-2021 專屬 null。

## 與 wg2 meta-keep 的三點區隔（預登記，缺一即視為重做 wg2）
| # | wg2 meta-keep | well_gen8 |
|---|---|---|
| 目標 | y = 段 gross − 翻倉 maker 成本 > 0（二分） | **y_net = 段 maker + funding 淨損益 > 0**（主）；**y_mag = sig·seg_fwd 三分位**（fold-train，次；棄權只棄「loss」類） |
| 觀測 | 5 段特徵 | K0 = 同 5 特徵（wg2 複製臂）；K1 = K0 + wg7 日線 14 自身特徵（對映至段決策時刻）+ vol_size；K2 = K1 + wg7 OOS P(vs5) / P(rev24/72)（stacking，二階量作第二模型輸入） |
| 棄權規則與 null | τ = train 0.2 分位；permuted-keep null | τ 由 fold-train **校準切片** MSP 分位定（q ∈ {0.1, 0.2, 0.3}，主 0.2）；**shuffled-keep null 300**（各幣內置換）+ ex-2021 專屬 null；對照臂 = **W1v2_full（含 wg2 keep）**，不只 W1v2 vol-size |

## 預先登記（凍結）
### 資料 / 單位
W1 dev 段表（`wg7_common.load_w1_segments`，19,978 段，U9，funding 實算）；日線 panel 對映規則同 wg7 P2（決策時刻 ts+4h 前最後已完成日線列）。WF K=3 expanding 同 wg7 折界（cut 2020-12-27 / 2022-04-21 / 2023-08-14），purge 1 日（段視界 24h）。
### Label
- `y_net`：1[sig1·seg_fwd − |Δpos|·maker − sig1·fund_sum > 0]（主，二分）。
- `y_mag`：sig1·seg_fwd 的 fold-train 三分位（次，三類：loss / flat / gain）。
### 臂（同 HGB 讀出 + 85/15 時序 temperature 校準；label-roll null 20；Go 同 wg7）
K0 / K1 / K2 如上；Go(K1) 另需 > K0 + 0.002；Go(K2) 另需 > K1 + 0.002。分層：fomc_window in/out（沿用）與 |r_168h| 三分位（翻轉距離；確認增量不只是 wg7 的 rev 結構）。
### 控制
P1_flat 正控制；P3 植入：段 label 由 K0 特徵的已知函數 + 噪音生成（K0 必解）。
### 經濟 gate（P2，僅 P1 任一臂過 Go）
- 棄權：pos = W1v2_full 倉位 × 1[MSP-校準 P(y_net=1) ≥ τ_q]，q ∈ {0.1, 0.2, 0.3}（主 0.2，其他只報）；y_mag 版 = 棄 P(loss) 為 top-q。
- 對照：W1v2（vol-size）、**W1v2_full（+agree+keep）**；ΔSharpe(maker+funding) 對 shuffled-keep null 300、ex-2021 專屬 null、四檢查、成本解耦、尾部（CVaR5、共現）、曝險與換手。
- 置信度帶：MSP 帶 p50–95 / p95–99 / top 1% 的段損益，確認 top 1% 是否應棄（R-CT01 慣例）。
### 預測（凍結，不得事後改）
- **P-1** K0 於 y_net 過 null（wg2 邊際為真）但 MI 薄（+0.005～+0.02）；K1 邊際 < +0.002（日線特徵與段特徵冗餘）；K2 邊際 < +0.002（wg7 二階量對段損益無資訊，corr(P_high, |報酬|) −0.008）。
- **P-2** 棄權對 W1v2 的 Δ ≈ wg2 量級（+0.05～+0.15，過 null）；**對 W1v2_full 的 Δ ≤ +0.05 且 ≤ null p95**（一般化 = 重做 keep）。
- **P-3** y_mag 三類版不優於 y_net 二分（棄 loss 類 = 棄權 q 的等價形式）。
- **P-4** MSP top 1% 段平均損益不為負（W1 段級無 R-CT01 式「過度自信錯」現象），棄 top 1% 無增量。
- **P-5** |r_168h| 最低三分位內 K0 MI 最高（棄權訊號主要就是「趨勢弱」），高三分位 ≈ null。
### STOP
P0 段 label 建構與對映審計（label 與 wf1_run 會計逐段一致、無前視）→ P1 三臂 × 兩 label × 兩分層 → P2 經濟 gate → 每 Phase report 後 STOP。工具 `tools/well_gen/wg8_*.py`（沿用 wg7_common / 讀出器），目錄 `autoresearch/well_gen8/`，`/worktree` 執行，合併需裁決。
