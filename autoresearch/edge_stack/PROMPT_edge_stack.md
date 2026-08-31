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
