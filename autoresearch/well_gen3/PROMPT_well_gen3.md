# well_gen3 campaign — (b) 真獨立新井輪：E 股軸移植＋C4/C5 登記格收尾

**啟動**：用戶 2026-08-31 裁決「(a) 先跑、(b) 排後」；(a)=well_gen2 已收（W1v2 記錄件），
本輪執行 (b)。本 spec 於任何分析執行前 commit；預測 P-WG3-1..5 分析前凍結。

## §0 定位與紅線

- **L-ES-02 導向**：分散的有效邊界=資產類別。本輪主菜=把 wg1/wg2 驗證過的兩個機制
  （多尺度一致、meta 棄權）**移植到美股軸**（W4 equity sleeve，自帶正 premium、與 crypto
  對全部尾部乾淨——edge_stack D2/D3 實證）。若成立，產物=**真獨立第二軸的載體增強**。
- 窗口：dev < **2024-12-11**（與 wg1/wg2 同界；equity 軸無 frozen 協定，2024-12-11+ 一律
  不讀，保留為未來驗證窗）。零 frozen 接觸；null 實跑；過 gate ≠ 加冕。
- C4/C5 為 wg1 登記表收尾格：各給一次乾淨 gate，過/死都關格。

## §1 四格定義

| 格 | 打破/移植 | 定義 |
|---|---|---|
| **E1 equity ms-agree** | 多尺度一致→美股軸 | 載體=EQUITY_POS 20、1day、L=250/H=20、long_short、net@5bps（cae_004 凍結參數）；agree=`sign(r_250d)==sign(r_120d)` 才持倉（120/250 皆 cae_004 既有載體參數，非新掃描） |
| **E2 equity meta-abstain** | 條件棄權→美股軸 | 母體=E1 基線 rebalance 段（20 交易日）；特徵同 C1 移植（σ 比/動量強度/順勢短動量 r_20/廣度/翻轉齡；σ* per-fold train-window）；HGB walk-forward 年折 test∈{2018..2024}、τ=train p20 |
| **C4 vol-forecast sizing** | 方向→二階 | crypto 4H W1 overlay 載體；HGB 回歸預測下一 24h realized vol，sizing 改 `clip(σ*/σ̂_pred)` vs 現行 nowcast `clip(σ*/σ_EWMA)`；folds 2021–2024 |
| **C5 path-signature** | summary-stat 編碼盲區 | (t, logP) 2 維路徑 trailing 64 bars depth-2 log-signature；**新資訊項=Lévy area**（順序/時序不對稱）；控制項=增量 r_64 與 QV；universe9 4H pooled、非重疊 stride 6；IC 雙面（fwd 24h return／fwd \|return\|） |

## §2 Gate 協定（凍結）

- **G-E1**：agree dev Sharpe > 基線（等 cae_004 複現值）且 > 20× per-symbol circular-shift
  sig120 null p95。日線日報酬會計（`equity_g4.strat_net` 同口徑），basket 等權，√252。
- **G-E2**：pooled test（2018→2024-12-10）ΔSharpe（棄權後−基線）> 20× permuted-keep null p95，
  且年折 wins ≥ 5/7。
- **G-C4**：pred-sizing pooled 2021–24 Sharpe > nowcast-sizing 且年折 wins ≥ 3/4
  （弱 null 註記：無 permutation null，超越型 gate）。
- **G-C5**：Lévy-area 特徵 pooled |IC| > 24-offset circular-shift null p95，於任一面
  （方向/vol）成立，且該面控制項（r_64／QV）partial 化後仍存活（rank-OLS 殘差法，同 wg1 S2）。

## §3 預測預登記（P-WG3-1..5，分析前寫死）

- **P-WG3-1（E1）**：**PASS**——機制結構性（crypto 已證）；但 120/250 同屬慢頻、相關高於
  crypto 的 168h/720h → 增益小於 crypto 版（預測 Δ +0.1~+0.25）。
- **P-WG3-2（E2）**：**邊際**——過熱迴避載體可轉移但美股日線動量段勝率結構不同；
  預測 Δ>0 但 null p95 五五開。
- **P-WG3-3（C4）**：**FAIL**——24h horizon 上 EWMA nowcast 已近充分統計量（vol 高持續性），
  forecast 增量吃不過擬合成本。
- **P-WG3-4（C5）**：方向面 **FAIL**（根因 A 家族性——編碼再深，OHLCV 4H 方向資訊天花板不變）；
  vol 面邊際、且恐被 QV partial 吸收（residual_vol_ic 前例：vol 面被 Trailing_RV 支配）。
- **P-WG3-5**：若 E1（±E2）過 → 立「**W4v2 dev 配方**」記錄件（真獨立第二軸增強；驗證=
  未來窗，equity 軸 frozen 協定為 cross_asset_equity closure open thread #1，另立 spec）。

## §4 裁決形狀

- E1/E2 過 → W4v2 dev 配方記錄件；與 W1v2 並列為 2-sleeve live-forward 候選（L-ES-02 乾淨
  尾部對）；正式換裝/加冕待用戶裁決。
- C4 FAIL → sizing 軸 crypto 執行域關格（nowcast 充分）；PASS → 註記入 W1v2 下輪消融。
- C5 方向 FAIL＝根因 A 家族性證據 +1（新編碼不破天花板）；任一面 PASS → C5 升 Layer-1
  特徵登記（進 v6 processor 討論，另立 spec）。
- 全部讀數與預測不符照實寫。

## §5 產出

`autoresearch/well_gen3/reports/wg3_{e1,e2,c4,c5}.tsv`、`wg3_read.md`；research_tree、
baseline 一行索引、記憶同步。程式碼走 worktree；commit 分層（spec／code／report）。
