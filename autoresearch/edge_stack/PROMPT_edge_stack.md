# edge_stack campaign — 三口井獨立性與疊加（變厚槓桿二，gate 0）

**啟動**：用戶 2026-08-31 裁決執行 D（變厚路線），附加約束：**組合層交易頻率 ≥ 2–3 次/週**。
本 spec 於任何分析執行前 commit（L-S2-04 紀律）。

## §0 定位與紅線

- 目的：把「三口已知井疊加值多少」從猜想變成數字（`Sharpe_stack ≈ Sharpe_單井 × √N_eff` 的 N_eff 實測）。
- **frozen test 紀律**：D1 是對**已消費** OOS 讀數的組合層再分析——alloc（cae_alloc_012/016，test≥2024-01）、
  crypto_universal（uni_007 final OOS）、R-CT01（calib_tape E3 tape）。不引入任何新 frozen 讀取；
  **禁止回頭調整任一單井參數**（那會把已消費讀數變 in-sample 調參）。
- 重建 = 按各 closure 凍結參數逐字重放，產生日報酬序列；重建結果須先對帳（重建 Sharpe/ann 與 closure 記載
  誤差 <10% 才可進入相關性分析，否則先修重放）。

## §1 載體（凍結參數，引用不改動）

| 井 | 規則（來源） | OOS 窗 | 重建路徑 |
|---|---|---|---|
| W1 `crypto_universal` | TSMOM 4H、sig=sign(r_168h)、rebalance 24h、per-symbol vol-sizing、universe9（closure.md） | uni_007 final OOS 窗 | 1min npy → 4H resample → 規則重放 |
| W2 `cross_asset_alloc` | seqwin_tilt：w_i ∝ softmax(z_i/τ)、τ=1.5（closure.md） | 2024-01-11→2026-04-09（cae_alloc_016） | pipeline 重放（_b2_samples_v3.pkl / cae_alloc_016 工具轉接） |
| W3 `R-CT01`（calib_tape） | calib_pi0.5107 maker-chain（closure.md） | E3 tape 窗 | `results_e3_events.tsv` 逐 event 聚合為日報酬 |

共同窗 = 三井 OOS 窗交集；交集 <180 天則降級為 pairwise 各自最大重疊窗並於報告標註。

## §2 D1 讀數（gate 0）

1. **相關矩陣**：pairwise Pearson + Spearman（日報酬，共同窗）。
2. **左尾共現**：各井日報酬 q10 尾日集合的 pairwise 共現率，vs 獨立 null（邊際乘積）＋
   circular-shift null（≥200 offsets，p95）。L-PD01 護欄：左尾共現超 null = 假分散警報。
3. **N_eff 與疊加試算**：equal-risk（逐井日報酬除以自身 rolling vol 後等權）疊加之 Sharpe，
   對照 max(單井)。**不做權重優化**（那是下一階段，且需新 spec）。
4. **頻率帳（用戶約束讀數）**：per-well trades/week 與 stack 層合計；判定 ≥2–3 次/週是否由
   廣度自然達標。**約束的正解是加井數，不是回 1-min**（18/18＋L-S6-01＋L-RC01 三份陣亡證明）。

## §3 預測預登記（分析前寫死）

- **P-ES-1**：三井 pairwise 日報酬相關 < 0.3（結構不同：配置傾斜/趨勢持續/棄權過濾）；
  但 W1×W2 因同含 crypto 多頭 beta，為三對中最高。
- **P-ES-2**：左尾共現超獨立 null（crypto 系統性左尾共振，L-PD01 同型），但幅度 < BTC 組合層
  當時的 3–5×。
- **P-ES-3**：equal-risk 疊加 Sharpe > max(單井)，增益主要來自 W3（與方向載體最正交）。
- **P-ES-4**：頻率帳達標（W1 rebalance 24h × 9 symbols ＋ W2 每日調權已 ≥ 每週 2–3 次）。

## §4 裁決形狀

- 相關低 + 左尾未共振 → 疊加立案，下一階段（權重法/成本落地）另立 spec。
- 左尾共現超 null 且量級同 L-PD01 → 假分散判定，疊加降級為「單井輪動」討論，campaign 收口。
- 任一井重建對不上帳 → 該井剔出本輪，報告記載，不得改參數硬湊。

## §5 產出

`autoresearch/edge_stack/reports/es_d1_series_{W}.tsv`（日報酬）、`es_d1_corr.tsv`、
`es_d1_tail.tsv`、`es_d1_freq.tsv`、`es_d1_read.md`；research_tree 節點＋記憶同步。
程式碼走 worktree；commit 分層（spec／code／report）。

---

## §6 D2 addendum — 第四口井 W4（cross_asset_equity）擴大重疊矩陣（路線 B）

> **裁決狀態註記（如實）**：用戶 2026-08-31 指示「執行【填 A / B / A+B】」但模板空格未填。
> 依 frozen test 紀律，A（W3 補 2024+ tape）=新 frozen 消費，無明確裁決不得執行（見 §7 草案）。
> B 不引入任何新 frozen 讀取（cross_asset_equity closure 明載「無 frozen-OOS 加冕」，全序列為
> 因果 walk-forward 重放），屬 §2.4 預註記的「加井數」正解，先行執行。本節於分析前 commit。

### §6.1 W4 載體（凍結，引用 closure 不改動）

| 井 | 規則（來源） | 序列性質 | 重建路徑 |
|---|---|---|---|
| **W4 主載體** | equity sleeve：EQUITY_POS 20 檔等權 basket、TSMOM L=250/H=20、long_short、net@**5bps**（cae_004 中點；2/10bps 敏感度另報） | 因果 walk-forward；**非 frozen held-out**（L=250 由 G1 全歷史選出，輕微 selection——closure 誠實邊界 #3） | `equity_g4.basket(EQUITY_POS, 250, 20, ec)` 逐字複用 |
| W4′ 補充 | 2-basket walk-forward vol-parity（crypto9 日線 L=250 net@2bps + equity sleeve；`wf_vol_parity`） | 同上 | `equity_g4.py` 逐字複用 |

- **long_only 變體不入裁決**（cae_006 屬事後選擇，closure open thread 明載須凍結驗）。
- **W4′ 與 W1 機制性同源**（crypto sleeve=同族動量、wc̄≈0.29）：W4′×W1 讀數僅供量化「同源膨脹」，不入獨立性裁決；獨立性裁決只看 W4 主載體。
- 對帳錨（`cae_004_cost_walkforward.tsv` 記載值，誤差 <10% 才進讀數）：L=250/ec=5.0 → equity_sharpe 0.827、vp_walkfwd_sharpe 0.887、wf_wc_mean 0.29。

### §6.2 讀數（沿用 §2 全套，D1 工具數學複用）

1. 相關矩陣擴充：W4×W1、W4×W2（各自 pairwise 最大重疊窗，2024+ 同代）；W1×W2 沿用 D1 讀數。
2. 左尾共現 q10：W4×W1、W4×W2，雙 null（獨立乘積＋circular-shift ≥200 offsets p95）。
3. **三井 equal-risk 疊加（W1+W2+W4）**：三方共同窗；同 D1 疊加法（rolling 20d vol shift(1) 正規化後等權）；對照 max(單井 normed) 與 D1 的 W1+W2 疊加 0.241；ρ̄ 與 N_eff=k/(1+(k−1)ρ̄) 實測。
4. 頻率帳：W4 sign 翻轉/rebalance 事件次/週；stack 合計。
5. 補充（不入裁決）：W4×W3（W3 tape 窗 2018-07→2021-12 與 W4 序列重疊；W4 該窗屬載體選擇已見之歷史，標註 selection caveat，同 D1 的 W1dev(IS)×W3 地位）。

### §6.3 預測預登記（P-ES-5..8，分析前寫死）

- **P-ES-5**：W4×W1 與 W4×W2 相關 |ρ| < 0.15（跨資產類別，cae_003 交叉塊 ρ̄≈0.05）；
  W4′×W1 > 0.3（crypto sleeve 機制性同源膨脹）。
- **P-ES-6**：W4×W1／W4×W2 左尾共現 < 2× 獨立 null 且不超 shift-null p95（equity 左尾由股市
  驅動，弱於 D1 crypto 對內的 2.42×）。
- **P-ES-7**：三井 equal-risk 疊加 Sharpe > max(單井 normed)（W4=真正交井且 2024+ 段為其爆發
  集中期——closure「爆發集中 2021/2024/2025/2026」）；此為 P-ES-3 換上正交井後的重測。
- **P-ES-8**：W4 自身頻率 < 1 事件/週（H=20 交易日慢速）；stack 頻率約束仍全由 W1 廣度承擔、
  維持達標。

### §6.4 裁決形狀

- P-ES-5 成立＋P-ES-6 不觸假分散＋P-ES-7 成立 → **疊加立案**；下一階段（權重法／成本落地／
  W4 frozen 加冕路徑）另立 spec。
- P-ES-7 再度否證（stack ≤ max 單井）→ equal-risk 疊加軸於現有井收口；前進僅剩 §7 路線 A 或新井。
- 對帳 >10% → W4 剔出，不得改參數硬湊。
- Sharpe 級讀數一律標註 W4 非 frozen-held-out 之 selection caveat；相關/左尾讀數不受此影響
  （兩獨立策略之相關不因各自 in-sample 選擇而機制性膨脹）。

### §6.5 產出

`es_d2_series_w4.tsv`（＋w4p=W4′）、`es_d2_corr.tsv`、`es_d2_tail.tsv`、`es_d2_stack.tsv`、
`es_d2_freq.tsv`、`_es_d2_recon.tsv`、`es_d2_read.md`；research_tree 節點＋記憶同步。
程式碼走 worktree；commit 分層（spec／code／report）。

---

## §7 D3 addendum — 路線 A：W3 補 2022+ 窗（用戶裁決 2026-08-31「執行 A+B」）

### §7.1 性質修正（撰寫本節時發現，如實記載）

原草案假設 A 需一次新 frozen tape 消費。**實況**：2026-07-29 frozen test（L-FT01）消費 2022+
窗時已留存逐 trade tape `autoresearch/btcusdt_1min_frozen_test/results_ft_trades.tsv`
（R-CT01/R-DC01 × mk2/tk10，2022-01-01→2025-05-01，13,184 trades）。因此 **D3 = 消費既有
已記名讀數（與 D1 消費 results_e3_m1m4.tsv 同紀律），零新 frozen 讀取**；不重跑 tape、
不動任何未消費資料。已知前置（L-FT01，引用非新讀）：R-CT01 該窗 ≈打平（FULL sharpe +0.049、
CAGR +1.01%）——本節預測據此如實撰寫。

### §7.2 W3new 序列定義（凍結）

- 主載體 = **R-CT01 × mk2**（部署首選對應會計）；日聚合口徑同 D1 W3 主口徑：每 trade 等名目
  1 單位，日報酬 = Σ net_bps/1e4（by entry_date）。
- 敏感度（僅記錄不入裁決）：R-DC01 × mk2 同聚合（W3b）。
- 窗：2022-01-01→2025-05-01。與 W1 重疊 ≈141 天（**<180 → 沿用 §1 降級條款，pairwise 讀數
  標註低統計力**）；與 W2 重疊 ≈476 天；三井 W1∩W2∩W3new ≈141 天（campaign 首次非零）。
- 對帳錨（`results_ft.tsv` 記載值，<10% 才進讀數）：R-CT01 mk2 per-year n_trades
  [773,834,745,+2025 列] 與 ev_med/ev_mean 逐列重現。

### §7.3 讀數

1. 相關矩陣補齊：W3new×W1、W3new×W2、W3new×W4（W4 帶 selection caveat 照 §6.4）。
2. 左尾共現 q10：同上三對，雙 null（獨立乘積＋circular-shift ≥200 offsets p95）。
3. 疊加終測：三井 W1+W2+W3new（D1 原命題補齊）與四流 W1+W2+W4+W3new，equal-risk 同 D1 法；
   對照 max(單井)；ρ̄ 與 N_eff。
4. 頻率帳：W3new trades/週（已知 tape 讀數口徑）。

### §7.4 預測預登記（P-ES-9..12，分析前寫死）

- **P-ES-9**：三對相關 |ρ| < 0.2；W3new×W1 為三對中最大正值（同 BTC 標的；D1 補充讀數
  W1dev×W3 +0.17 同機制）。
- **P-ES-10**：左尾共現 W3new×W1 超獨立 null（2–4×，crypto 共同崩盤日）；W3new×W2 介於
  1.5–3×；W3new×W4 不超 shift-null p95。
- **P-ES-11**：**含 W3new 的任何疊加皆不勝 max(單井)**——W3new 自身窗內 edge≈0（L-FT01），
  零均值去相關流只稀釋不增益。此為 D1 P-ES-3「增益主來自 W3」機制的終局否證預測。
- **P-ES-12**：{W1,W2,W3new} ρ̄ < 0.1 → N_eff ≥ 2.5——**獨立性為真、疊加無增益**：瓶頸不是
  相關性而是井的當期出水量。

### §7.5 裁決形狀

- P-ES-11 確認 → **campaign 收口**：疊加軸終局（等權形式 D1/D2/D3 三輪、三種井組合皆負；
  權重法前提不成立不重開）；殘值=獨立性矩陣本身（W1×W4 真去相關屬 live-forward 監測層資訊，
  非新 spec）；前進=北極星新井生成。
- 若 stack > max(單井)（反預測）→ 權重法 spec 重開。
- 對帳 >10% → W3new 剔出，D3 記帳失敗，campaign 以 D2 態收口。

### §7.6 產出

`es_d3_series_w3new.tsv`（＋`_es_d3_w3b.tsv` 敏感度）、`es_d3_corr.tsv`、`es_d3_tail.tsv`、
`es_d3_stack.tsv`、`_es_d3_recon.tsv`、`es_d3_read.md`；research_tree＋baseline＋記憶同步。
程式碼走 worktree；commit 分層（spec／code／report）。
