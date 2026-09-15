# Design — well_sat1（W1 核心 + 段內衛星 overlay 跨 kline_freq；零訓練）

> **預登記凍結（2026-09-14；用戶裁決：衛星方案測試不同 kline_freq，不限 1min / 5min，要看結果）**。
> 零 RL、零 frozen 讀取（W1 dev 段 ts + 24h ≤ 2024-12-11，沿 wg7/wg8 `load_w1_segments` 紀律）。
> 背景：本輪對話（2026-09-12～14）裁定「方向來自慢時鐘、時點來自執行層」；用戶提問「W1 當主力、
> 短訊號做小波動」是否可行。算術先驗：1–5min 方向 IC 天花板 0.06 × σ ≈ 0.3–0.9 bps/筆 < maker 來回 4 bps。
> 本井把「衛星」定義成**固定規則 overlay**（不學習），跨 7 個 TF 一次量完，避免用單一 TF 下結論。
> 打破的共同假設：「衛星必須是獨立訊號」→ 衛星改為**核心方向已知下的段內時點規則**，量的是 **timing value**
>（實際 − 同曝險隨機時點 null），不是方向。

## 母體與座標
- **核心**：W1 dev 段（`wf1_run.build_segments_full`，U9 × 4h、sig1 = sign(r_168h)、H = 24h、ts + 24h ≤ 2024-12-11）。
  段方向 v = sig1；核心倉位固定 1（不乘 vol_size，單變因）。**約 19,978 段**；dev 順向平均漂移 ≈ +19 bps/段——
  這個正漂移使任何順向加碼在 dev 上「看起來賺」，故 null 必須同曝險。
- **段內價格路徑**：`Datas/{SYM}_1min_raw.npy`（Date/O/H/L/C，1-min open time）。段 = 4h bar ts 的收盤（wall-clock ts+4h）
  到 ts+28h 收盤；P0 以 1-min 收盤重建 `seg_fwd` 對帳，決定 1-min 標籤慣例（open-time）。
- **TF 網格（凍結）**：{1min, 5min, 15min, 30min, 1h, 2h, 4h}。TF bar = 1-min calendar floor（左閉右開，收盤 = 區內最後 1-min close）；
  段起點在 4h 格上，故 calendar floor 與段首對齊。每段 TF bar 數 n = 1440 / TF_min。
- **ATR**：TF 上 Wilder ATR(20)，取**段起點前最後一根已收盤 TF bar** 的值，段內凍結（backward-only）。門檻 k × ATR，k ∈ {0.5, 1.0, 2.0}。
- **成本**：overlay 腿 |Δa| × cost，maker 2 bps / taker 7 bps 雙報；段末強制 a = 0（收費）。核心腿不在本井會計內（W1 已計）。
- **會計**：Δgross = Σ_j a_j · (C_{j+1}/C_j − 1)，a_j 於 bar j 收盤決定、持有到 j+1 收盤；Δnet = Δgross − legs × cost。以 bps/段 報，含 a ≡ 0 的段（貢獻 0）。

## 衛星規則族（凍結 4 臂；y_j = v·(C_j − C_0)，M_j = cummax y，dd_j = M_j − y_j）
| 臂 | 狀態機 | 語意 |
|---|---|---|
| **PB+** | 自上次新高起 dd 之 episode 內 cummax ≥ k·ATR → a = +0.5；dd 回 0（新高）→ a = 0 | 回檔加碼（趨勢內均值回歸） |
| **PB−** | 同 PB+ 狀態，a = −0.5 | 回檔減碼（停損式） |
| **BO+** | off→on：自參考低點（上次停出處起 running min）run-up ≥ k·ATR → a = +0.5；on→off：自進場後 running max 回落 ≥ k·ATR（trailing）→ a = 0 並重設參考 | 突破加碼（趨勢內動量） |
| **BO−** | 同 BO+ 狀態，a = −0.5 | 延伸減碼（分批停利） |

PB− ≡ −PB+、BO− ≡ −BO+ 在 gross 上恆等（cost 相同），故實際只跑兩部狀態機、四臂讀數由符號導出；四臂同列是為了讓「加碼 / 減碼」兩種「小波動操作」都有讀數。
**格點 = 4 臂 × 7 TF × 3 k = 84 cells**。

## Null（同曝險隨機時點；主判定）
每段對 overlay 向量 a 做 **circular shift**（保留 on-bar 數與區間數、只改時點），全 n 個 shift 的 Δgross 由 FFT 交叉相關一次算出；
cost 視為 shift-invariant（取實際 legs）。Pooled null：500 次抽樣，每段獨立抽一非零 shift，取跨段平均 → mean Δnet 的 null 分佈（p50 / p95）。
**timing excess = 實際 − null p50**；顯著 = 實際 > null p95。
第二 null（報告層）：段順向漂移解析 E[Δgross_null] ≈ 0.5 · (on-bars/n) · v·seg_fwd，用來說明「加碼看起來賺」有多少是漂移。

## 讀數（每 cell）
mean Δgross / Δnet_maker / Δnet_taker（bps/段）、null p50 / p95（gross 與 net_maker）、timing excess、legs/段、on-bar share、活躍段比例、
逐年（2018–2024）符號一致數、逐幣符號一致數、**basket ΔSharpe_maker**（每日等權九幣 core+overlay vs core，wg1 口徑 core = sig1·seg_fwd − |Δpos|·maker）。

## Gate（凍結）
- **經濟 gate（cell 級）**：Δnet_maker > 0 **且** > null p95(net_maker) **且** 逐年 ≥ 5/7 年為正 **且** 逐幣 ≥ 6/9 為正 **且** basket ΔSharpe_maker ≥ +0.05。
- **統計 gate（報告層）**：timing excess(gross) > null p95 → 記「統計活」；經濟 gate 未過即「統計活 / 經濟死」。
- 多重檢定：84 cells，null p95 下期望 ~4 個假陽性；**孤立峰不立案**（同 TF 鄰 k 或同 k 鄰 TF 至少一格同過才算，沿 L-WG11-01）。

## 預測（凍結，執行前寫死）
- **P-1** 1min 與 5min 的 24 cells：Δnet_maker 全 < 0（成本算術）。
- **P-2** PB± 於全部 TF：gross timing excess 落 null p95 內（回檔資訊已內嵌於入場距離，L-AA01；趨勢內均值回歸時點零價值）。
- **P-3** BO+ 於 TF ≥ 1h 可能出現 gross timing excess > null p95 的 cell（段內動量 = W1 同源延續），但 **無 cell 過經濟 gate**。
- **P-4** 84 cells 無一 basket ΔSharpe_maker ≥ +0.05。
- **P-5** 淨值最佳 cell 落在 2h 或 4h（legs 少），即「拉長 TF 改善的是成本，不是時點價值」。
- **P-6（出水條件）**：任一 cell 過經濟 gate 且非孤立峰 → 衛星井出水，進 P2（vol_size / meta-keep 疊加、ex-2021 null）。否則 GateFail@P1，衛星軸（固定規則、價格內）關閉。

## STOP
P0（1-min ↔ 4h 段對帳、TF bar 數、ATR 覆蓋）→ P1（84 cells + null + 逐年 / 逐幣 + basket）→ report → **STOP**；P2 僅在 P-6 成立時開。
工具 `tools/well_gen/wsat1_common.py` / `wsat1_p0_audit.py` / `wsat1_p1_overlay.py`（import wf1_run / tsmom_scan；flag-gated、訓練管線不引用）。
