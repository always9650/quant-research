# Design — well_gen9（止損柵欄 first-passage meta-label 井；草稿，編號暫定）

> **草稿（2026-09-07）— 待用戶裁決 Q1～Q4 後凍結。** 零 RL、零 frozen 讀取（dev ≤ 2024-12-10；W1 段 ts + h ≤ 2024-12-11）。
> 原以 well_gen8 起草；同日另一 agent 已以 well_gen8 凍結並執行「meta-keep 一般化」（e800990，y_net / y_mag × K0/K1/K2），故本設計改編號為 well_gen9，排在 wg8 結案後執行，不與其搶運算資源。
> 打破的共同假設：「label = 標的的報酬正負號」。本井的 label 是**載體自己的段路徑**：
> 這一段會不會先觸到止損柵欄（first-passage，只設下柵欄 + 時間柵欄，**不設止盈**）。
> 與 wg8 的區隔：wg8 的 y_net 是段終點損益符號（無路徑）；本井是段內路徑的最大不利偏移（有路徑），臂含 4h 路徑特徵，P2 含機械止損對照臂。

## 承接
- L-WG7-01：vs5 / rev24/72 統計過 Go 但於 W1 不可變現；翻轉可預測性 = |r_168h| 幅度；棄權誤殺正 carry 段。
- wg8（執行中）：若 wg8 的 y_net 於 W1v2_full 過 gate，本井對照臂改為 W1v2_full + wg8 棄權；若 wg8 GateFail，對照臂 = W1v2_full。
- L-LR01：triple-barrier 作為進場母體重定義不可轉移。本井不重定義母體，柵欄只當 label，母體固定為 W1 段。
- L-XO01：機械止損/止盈/trailing 於出場層零增量。本井把機械止損列為**對照臂**，要求 meta-label 棄權必須贏過它。
- L-TM01：肥左尾 = 方向錯誤固有。本井不宣稱尾部可分；尾部宣稱先過歸因線（worst-5% 對候選座標集中度 ≥ 50%）。
- b2aa069：排程事件旗標軸關閉 → 不用事件旗標。L-SSL01 / L-XDA01 → 不設 ssl 臂。

## 設計選項（用戶 2026-09-07 同意建議欄）
| # | 問題 | 建議（已同意） |
|---|---|---|
| Q1 主 label | `sl_hit(k=1.5, h=24h)`：W1 段自決策時刻 ts+4h 起，依 sig 方向以 4h High/Low 路徑計不利偏移，h 內先觸 −k·σ_d（σ_d 與 W1v2 的 σ 同源）記 1，時間柵欄到期記 0；不設止盈。網格 k∈{1.0,1.5} × h∈{24h,72h} 只作穩健性，主判定點唯 (1.5, 24h) |
| Q2 共主 label | `seg_sign24`（段 24h maker+funding 淨損益符號）為共主。⚠ 與 wg8 的 y_net 定義相同：若 wg8 已對其判定，本井直接沿用 wg8 讀數，不重跑 |
| Q3 臂 | A（wg7 日線 own feats + 段入場相對量：\|r_168h\|/σ、σ*/σ、距上次翻轉天數）vs **A-path**（A + 4h 路徑特徵：前 24/72h MAE/MFE/σ_d、前段是否觸柵、hl_4h/σ_d、週末旗標 raw 不 z 化）。不設 S 臂、不加事件旗標 |
| Q4 經濟臂 | 棄權 P(sl_hit)>τ / sizing f(P(sl_hit)) / **`mae24` 連續回歸 sizing** / 機械止損對照（W1v2 + 執行層 −k·σ_d 硬止損，零模型）/ 交集棄權；τ 只用 fold-train 校準切片 0.8 分位 |

## 預先登記（草稿）
### 資料
- W1 段：`wg7_common.load_w1_segments`（wf1_run.build_segments_full；4H sign r_168h、reb 24h、U9、σ*/σ）。
- 路徑：`Datas/external/pit_universe/{SYM}_4h.parquet`（OHLC，2019-09 起；P0 審計 U9 全在、ts 對齊、缺口 > 8h 記錄）。
- 日線 own feats：`tools/xasset_daily/build_panel.py` panel_7d_s1，shift(1)。funding：`wf1_funding_supp.load_funding`。
### Label（段層）
- `sl_hit_k_h`（主 (1.5,24h)，網格 4 格）、`seg_sign24`（共主；沿用 wg8 y_net）、`mae24`（次，連續：24h 內最大不利偏移 / σ_d）。
- 禁止任何以標的未來報酬為目標的 label（L-SSL01 紅線）。
### 臂與讀出
- 讀出器沿用 `wg7_p1_probe`（HGB + 時序 temperature 校準；label-roll null 20；WF K=3 expanding 同 xasset 折界）。置信度用 MSP。
- Go = MI-LB > null p95 ∧ > +0.002 ∧ 多數折；A-path 邊際 = A-path − A > +0.002。
- 多重比較：主判定只認 sl_hit(1.5,24h) 與 seg_sign24；其餘只報穩健性，不得單獨觸發 P2。
- 正控制：P1_flat + 植入 first-passage 結構（4h 路徑加入 ≥ 2.5× 尺度 vol regime，A-path 必解）。
- 分層：段入場 |r_168h|/σ 三分位。
### 經濟 gate（P2，僅主 label 任一過 Go）
- 五臂如 Q4，基準 W1v2_full（依 wg8 結果決定是否再疊 wg8 棄權），讀數同 wg7_p2_econ：ΔSharpe_mf 對 shuffled-multiplier null 300、四檢查、成本解耦、左尾共現、CVaR5。
- 硬條件：(a) 棄權臂 Δ > 機械止損對照臂 Δ；(b) 尾部宣稱需 worst-5% 段對 P(sl_hit) 頂端十分位集中度 ≥ 50%；(c) keep rate ≥ 0.75。
### 預測（草稿；凍結後不得改）
- P-1 `sl_hit(1.5,24h)`：A > null，MI-LB +0.02～+0.05；A-path − A ≤ +0.005（路徑家族被 RV 支配）。
- P-2 `seg_sign24`：≈ null（≤ +0.005），與 wg8 P-1 一致。
- P-3 經濟：機械止損對照 Δ ≤ 0；棄權 P(sl_hit) Δ 落 null 帶內；sizing / mae24 Δ ≤ +0.05；交集不優於單臂。
- P-4 診斷：corr(P(sl_hit), seg_fwd) ≈ 0 而 corr(P(sl_hit), |seg_fwd|) > +0.2；若 corr(P(sl_hit), seg_fwd) < −0.05 且歸因線過 → 反預測 = 出水。
### STOP
P0 路徑 PIT 審計 → P1 兩臂 × 六 label × 分層 + 正控制 → P2 五臂經濟 gate → 每 Phase report 後 STOP。
### 執行條件
wg8 結案並合併後才開 worktree；執行期間若偵測到其他 `tools/well_gen` / `main.py` 程序在跑，暫停等待。
