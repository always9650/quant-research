# Design — well_gen9（止損柵欄 first-passage meta-label 井；北極星「校準+棄權」井路徑型變體）

> **預登記凍結（2026-09-07；Q1～Q4 用戶同意建議欄；wg8 結案後依 L-WG8-01 修訂 Q2 與對照臂）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10；W1 段 ts + h ≤ 2024-12-11）。
> 原以 well_gen8 起草；同日另一 agent 以 well_gen8 執行「meta-keep 一般化」並結案 GateFail（dc1e84e，L-WG8-01），本設計改編號 well_gen9，於 wg8 合併後執行。
> 打破的共同假設：「label = 標的的報酬正負號」。本井的 label 是**載體自己的段路徑**：
> 這一段會不會先觸到止損柵欄（first-passage，只設下柵欄 + 時間柵欄，**不設止盈**）。
> 與 wg8 的區隔：wg8 的 y_net 是段終點損益符號（無路徑）；本井是段內路徑的最大不利偏移（有路徑），臂含 4h 路徑特徵，P2 含機械止損對照臂。

## 承接
- L-WG7-01：vs5 / rev24/72 統計過 Go 但於 W1 不可變現；翻轉可預測性 = |r_168h| 幅度；棄權誤殺正 carry 段。
- **L-WG8-01（wg8 結案）**：段損益符號 y_net 三臂全 ≤ null（不可學）；幅度類 y_mag 棄權於 W1v2 過 gate 但於 **W1v2_full（sig × agree × vol_size × keep）全 ≤ null** = 被既有濾網吸收；唯一 > null 分層 = |r_168h| 高三分位；wg2 keep 對折界/seed 脆弱（用戶裁決 live shadow keep vs no-keep 並列）。→ 本井：(1) 取消 seg_sign24 共主 label（= y_net，已判不可學）；(2) 對照臂**必含 W1v2_full**，另報 W1v2_nokeep（sig × agree × vol_size）對應 live shadow；(3) 本井唯一可能的新資訊 = **4h 路徑家族**（A-path − A 邊際），因 vol 水位類資訊已被 vol_size 吸收；(4) 分層改以 |r_168h| 高三分位為主要觀察層。
- L-LR01：triple-barrier 作為進場母體重定義不可轉移。本井不重定義母體，柵欄只當 label，母體固定為 W1 段。
- L-XO01：機械止損/止盈/trailing 於出場層零增量。本井把機械止損列為**對照臂**，要求 meta-label 棄權必須贏過它。
- L-TM01：肥左尾 = 方向錯誤固有。本井不宣稱尾部可分；尾部宣稱先過歸因線（worst-5% 對候選座標集中度 ≥ 50%）。
- b2aa069：排程事件旗標軸關閉 → 不用事件旗標。L-SSL01 / L-XDA01 → 不設 ssl 臂。

## 設計選項（用戶 2026-09-07 同意建議欄）
| # | 問題 | 建議（已同意） |
|---|---|---|
| Q1 主 label | `sl_hit(k=1.5, h=24h)`：W1 段自決策時刻 ts+4h 起，依 sig 方向以 4h High/Low 路徑計不利偏移，h 內先觸 −k·σ_d（σ_d 與 W1v2 的 σ 同源）記 1，時間柵欄到期記 0；不設止盈。網格 k∈{1.0,1.5} × h∈{24h,72h} 只作穩健性，主判定點唯 (1.5, 24h) |
| Q2 共主 label | ~~`seg_sign24`~~ **取消**（= wg8 y_net，三臂 ≤ null、0/3 折，L-WG8-01）。主 label 唯 `sl_hit(1.5,24h)`；`mae24` 升為次 label（連續） |
| Q3 臂 | A（wg7 日線 own feats + 段入場相對量：\|r_168h\|/σ、σ*/σ、距上次翻轉天數）vs **A-path**（A + 4h 路徑特徵：前 24/72h MAE/MFE/σ_d、前段是否觸柵、hl_4h/σ_d、週末旗標 raw 不 z 化）。不設 S 臂、不加事件旗標 |
| Q4 經濟臂 | 棄權 P(sl_hit)>τ / sizing f(P(sl_hit)) / **`mae24` 連續回歸 sizing** / 機械止損對照（執行層 −k·σ_d 硬止損，零模型）；交集棄權改為 sl_hit × |r_168h| 高三分位。τ 只用 fold-train 校準切片 0.8 分位；基準 **W1v2_full**，另報 W1v2_nokeep 與 W1v2（vol-size only，對照 wg8 量級） |

## 預先登記（草稿）
### 資料
- W1 段：`wg7_common.load_w1_segments`（wf1_run.build_segments_full；4H sign r_168h、reb 24h、U9、σ*/σ）。
- 路徑：`Datas/external/pit_universe/{SYM}_4h.parquet`（OHLC，2019-09 起；P0 審計 U9 全在、ts 對齊、缺口 > 8h 記錄）。
- 日線 own feats：`tools/xasset_daily/build_panel.py` panel_7d_s1，shift(1)。funding：`wf1_funding_supp.load_funding`。
### Label（段層）
- `sl_hit_k_h`（主 (1.5,24h)，網格 4 格）、`mae24`（次，連續：24h 內最大不利偏移 / σ_d；讀出改回歸 HGB，MI 以三分位化報）。
- 禁止任何以標的未來報酬為目標的 label（L-SSL01 紅線）。
### 臂與讀出
- 讀出器沿用 `wg7_p1_probe`（HGB + 時序 temperature 校準；label-roll null 20；WF K=3 expanding 同 xasset 折界）。置信度用 MSP。
- Go = MI-LB > null p95 ∧ > +0.002 ∧ 多數折；A-path 邊際 = A-path − A > +0.002。
- 多重比較：主判定只認 sl_hit(1.5,24h)；網格其餘 3 格與 mae24 只報穩健性，不得單獨觸發 P2。P2 進入條件 = sl_hit(1.5,24h) 於 A 或 A-path 過 Go。
- 正控制：P1_flat + 植入 first-passage 結構（4h 路徑加入 ≥ 2.5× 尺度 vol regime，A-path 必解）。
- 分層：段入場 |r_168h|/σ 三分位（wg8 唯一 > null 層 = 高三分位，為主要觀察層）。
### 經濟 gate（P2，僅主 label 任一過 Go）
- 五臂如 Q4，基準 W1v2_full（另報 W1v2_nokeep / W1v2），讀數同 wg7_p2_econ / wg8_p2_econ：ΔSharpe_mf 對 shuffled-multiplier null 300、四檢查、成本解耦、左尾共現、CVaR5。
- 硬條件：(a) 棄權臂 Δ > 機械止損對照臂 Δ；(b) 尾部宣稱需 worst-5% 段對 P(sl_hit) 頂端十分位集中度 ≥ 50%；(c) keep rate ≥ 0.75；(d) **立案門檻以 W1v2_full 為準**（於 W1v2 過而於 full 不過 = L-WG8-01 複現，不立案）；(e) 5 seed 讀出多數過 gate（wg8 慣例）。
### 預測（凍結，不得事後改）
- P-1 `sl_hit(1.5,24h)`：A > null，MI-LB +0.02～+0.05；A-path − A ≤ +0.005（路徑家族被 RV 支配）。
- P-2 `mae24`：A > null（幅度 = vol 聚集），A-path − A ≤ +0.005；|r_168h| 高三分位層 MI 最高（wg8 同構）。
- P-3 經濟：機械止損對照 Δ ≤ 0（L-XO01）；棄權 P(sl_hit) 於 W1v2 可能過 gate（+0.1～+0.3，wg8 y_mag 量級），**於 W1v2_full ≤ null**（L-WG8-01 吸收）；sizing / mae24 Δ ≤ +0.05；交集不優於單臂。
- P-4 診斷：corr(P(sl_hit), seg_fwd) ≈ 0 而 corr(P(sl_hit), |seg_fwd|) > +0.2；corr(P(sl_hit), σ*/σ) < −0.3（與 vol_size 高度冗餘）。
- P-5 出水條件（唯一反預測路徑）：A-path − A > +0.005 **且** A-path 棄權於 W1v2_full > null p95 且 > 機械止損對照 且 歸因線過 → 路徑資訊超出 vol 水位 = 新井。
### STOP
P0 路徑 PIT 審計 → P1 兩臂 × 五 label（sl_hit 4 格 + mae24）× 分層 + 正控制 → P2 五臂經濟 gate（基準 W1v2_full）→ 每 Phase report 後 STOP。
### 執行條件
wg8 已合併（dc1e84e）。執行期間若偵測到其他 `tools/well_gen` / `main.py` 程序在跑，暫停等待（用戶 09-07 指示：不互搶運算資源）。

## 執行結果（2026-09-07，closure.md 為準）
P0 Keep → P1 Go（Apath +0.0061，2/3 折，AUC 0.64；Apath − A 三折 > +0.002；植入只路徑臂可解）→ P2 GateFail（21/21 overlay ≤ null；機械止損零增量；P 頂十分位 = 損益最高段）。預測對照表見 [closure.md](closure.md)；報告 `reports/wg9_p{0,1,2}_*.md`。資料註記：路徑改用 W1 同源 `Datas/universal/{SYM}_4hour.npy`（OHLC），非原擬 pit_universe parquet（永續，與 W1 Close 差 1–25%）。
