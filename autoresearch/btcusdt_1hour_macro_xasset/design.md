# Design — btcusdt_1hour macro_xasset

> **假設**：cross_asset closure 證明加密同質籃子天生只是濾波器（breadth/dispersion，gross 平）。
> 要抬 **gross** 方向 edge，需與 BTC **非同質、有資金流驅動/領先關係**的 macro 資產：
> NQ/ES（BTC=槓桿 risk-on 代理，機構流常領先）、黃金（正交避險）、DXY/EURUSD（全球流動性逆向）、
> ^TNX/^IXIC（利率/科技股 beta）。免費 yfinance 1h 概念驗證；過 gate 才考慮付費資料。

## 資料

- BTC：`Datas/BTCUSDT_1hour.npy`（2017-08 → 2025-05-02；cols 0..5 = ts,O,H,L,C,V）。
  v5 特徵在**全歷史**上計算（避免 warmup 吃掉重疊區），再切共同窗口。
- Macro：yfinance 1h，7 ticker：`NQ=F ES=F GC=F DX-Y.NYB EURUSD=X ^IXIC ^TNX`。
  intraday 硬上限 ~2 年（最早 2023-08）。落地 `Datas/external/macro/*.parquet`（P-METHO-03）。
- **共同窗口（2026-06-11 實測修正）**：2024-01-18 → 2025-05-02（BTC cache 終點），11,281 個 1h bar。
  yfinance 1h 實際硬上限 = 730 天回溯，futures/DXY 最早 2024-01-18（僅 EURUSD 到 2023-08）；
  比 prompt 預估的 2023-08-25 再短 ~5 個月。
- **時區**：yfinance 回傳 exchange-tz aware → 一律轉 UTC 對齊 BTC（UTC epoch）網格。
- **causal 保守化**：macro bar 以 open-time 戳記；對齊時統一 shift ≥1 grid bar
  （Yahoo 期貨延遲 ~15min，同戳 bar close 與 BTC bar close 同時刻屬刀鋒）。

## 方法（Phase A 離線 gate，沿用 sequence_joint_probe_wf + cross_asset 工具鏈）

- 標籤：`dp_solver` best_target（FLAT 起始），cost=0.0007、leverage=50、pratio=0.85（與 saga 同）。
  D ∈ {24, 120}（1 天 / 5 天，對應 1min 線的 D=60/240 精神但取 1h 尺度）。
- probe：GBDT（HistGB）baseline(BTC v5@1h) vs augmented(+macro)；MI_LB + balanced_acc +
  economic_ceiling（gross/net Sharpe，BARS_PER_YEAR=8766）。
- walk-forward：`walk_forward_blocks` K=3（樣本 ~14.7K，per-fold 必看；min-train 門檻降為 2000、
  min-valid 300——1h 樣本量遠小於 1min，沿用 5000/500 會丟 fold）。
- **session live-mask**（最大坑）：macro 收盤/週末 → NaN、不 ffill 跨 session；特徵附 `live` flag，
  NaN→0 fill 但 GBDT 可依 flag 分支；lead-lag 掃描只在重疊（live）時段算 IC。
- confidence gate：τ-sweep + per-fold net + `--exec-cost` 解耦（L-CA02）+ 逆選擇敏感度
  （exec-cost 掃 2/3/5bps；**breakeven 必須明顯 > 3bps** 才算過，L-CA03 刀鋒紅線）。
- 對抗驗證（P-METHO-03）：macro 特徵 time-shuffle null（circular roll，沿 cross_asset cs_null）；
  確認 lift 非 DOF artifact、非 BTC 自身 autocorr 重複（macro 特徵不含 BTC 序列本身）。

## 硬 gate（P-METHO-01；未過禁進 Phase B）

1. **gross-lift**：augmented gross Sharpe 顯著 > baseline 且超 fold noise（不是只有 net/濾波改善）。
2. cost-decoupled 下 augmented+gate 穩健 net>0：per-fold 多數正、IQR 不跨 0、breakeven 明顯 > 3bps。

## Trial 順序（單變因，每次只加 1 個 macro 資產族）

| trial | 變因 | 動機 |
|---|---|---|
| mx_000 | baseline（BTC v5@1h only）+ 共同窗口 | 錨點；確認 1h 樣本下 probe 可運作 |
| mx_001 (A1) | + NQ/ES（股指期貨族） | 首選：risk-on 資金流領先假說最強 |
| mx_002 (A2) | + GC=F（黃金） | 正交避險因子 |
| mx_003 (A3) | + DX-Y.NYB / EURUSD=X（美元族） | 全球流動性逆向驅動 |
| mx_004 (A4) | + ^TNX / ^IXIC（利率/科技股現貨） | 補充軸；指數現貨僅盤中 6.5h |
| mx_null | 最佳臂 time-shuffle null | P-METHO-03 對抗驗證 |
| mx_cost | 最佳臂 τ-sweep × exec-cost {2,3,5}bps | 成本牆 + 逆選擇緩衝裁決 |

STOP：mx_000+mx_001 後強制 STOP；每 5 trial STOP；Phase A→B STOP。

## 紅線

- FX/指數 = indicative mid → 成本建模保守；結論以 NQ/ES/GC（可交易期貨）為主。
- 樣本短（~14.7K bar，~1.7 年，單一 regime 風險）→ 別過度解讀單 fold；結論標注窗口侷限。
- 過 gate 才付費（Databento 補歷史）；未過 → closure 記錄即收。
