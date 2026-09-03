# §B — regime gate × crypto_universal TSMOM 4H 條件化 premium（dev 窗、零訓練）

**執行：2026-09-03 ｜ spec：[PROMPT_rule_exit_regime.md](../../btcusdt_1min_mcts_oracle/PROMPT_rule_exit_regime.md)
§B（預註冊 958fadc）｜ 工具 `tools/universal_probe/regime_tsmom_gate.py`（載體逐字沿
`final_oos.build`）｜ 零訓練（HGB 僅作 regime 可測性探針，不進判準）；**窗 = ts < 2022-01-01**
（載入 assert）；OOS（2024-12-11 起）**未重讀**；資料 [regime_tsmom_gate.tsv](regime_tsmom_gate.tsv)、
[summary](regime_tsmom_gate_summary.tsv)、[probe](regime_tsmom_gate_probe.tsv)。**

陳述標示：〔S〕spec 凍結／〔E〕執行中發現／〔I〕執行者推論。

**一句話總結：vol 三分位與 trend×vol 四象限共 7 個 regime，條件化 premium 超 shuffled-regime null p95
最多 2/4 folds（BullHigh），判準（≥3/4）0/7 → regime gate 軸對 TSMOM 4H 載體關閉；vol regime 由
4H obs 可測（持出 AUC 0.71–0.80）。**

## 1. 儀器記錄（判準未動）

- 〔S〕載體：4H、sig=sign(C_t−C_{t−42})、rebalance 6 bars、vol-sizing clip(σ*/σ, 0.25, 1.5)、等權
  universe9、maker 2bp/taker 7bp per-side × |Δpos|。〔E〕σ* 以本輪窗（<2022）中位重算（與 closure
  的 <2024-12-11 中位不同，屬窗定義的必然）。
- 〔S〕窗：依紅線 2 字義取 < 2022-01-01（嚴於 crypto_universal 自身 dev < 2024-12-11）。〔E〕實際
  資料 2017-08-24 → 2021-12-31；SOL/AVAX 僅 2020-08/09 起（3004/2752 bars）。**2022-01-01～2024-12-10
  段本輪未讀**（留待用戶裁決是否納入）。
- 〔S〕fold = pooled index 4 等長時段：F0 2017-08-24→2018-09-25、F1 →2019-10-28、F2 →2020-11-29、
  F3 →2021-12-31。〔E〕F0 pooled Sharpe@maker 1.15 / F1 0.42 / F2 1.63 / F3 1.96（全樣本 dev Sharpe
  與 closure 的 1.20 同階）。
- 〔S〕regime：backward-only；vol = 4H Wilder ATR(20)/Close rolling pct（540 bars=90 天）三分位；
  quad = sign(C−SMA_42) × (pct ≥ 2/3)。〔S〕null = per-symbol block shuffle（180 bars）× 99 draws；
  〔E〕vol 與 quad 用同一置換序列（保持兩軸相依）。
- 〔E〕執行 6 秒（4H 資料量小）；無儀器修正。

## 2. 主表（Sharpe@maker；premium = Sharpe(regime) − Sharpe(all, 同 fold)）

| axis | regime | F0 prem (p95) | F1 prem (p95) | F2 prem (p95) | F3 prem (p95) | folds beat | net@maker 4 折和 bps |
|---|---|---|---|---|---|---|---|
| vol | low | **+1.75 (1.31)** | −1.66 (1.06) | −0.42 (0.78) | −0.26 (0.30) | 1 | +22,708 |
| vol | mid | +0.77 (1.01) | +0.34 (1.39) | −0.16 (1.12) | −0.83 (0.57) | 0 | +32,283 |
| vol | high | −0.58 (1.29) | +0.59 (0.94) | **+1.31 (0.58)** | −1.73 (0.73) | 1 | +29,135 |
| quad | BullHigh | +0.66 (2.22) | +1.40 (1.68) | **+1.21 (1.09)** | **+1.74 (1.02)** | **2** | +47,622 |
| quad | BullLow | −0.08 (0.86) | −0.40 (1.29) | +0.10 (0.80) | **+1.04 (0.49)** | 1 | +35,247 |
| quad | BearHigh | −1.20 (2.02) | −0.61 (1.41) | −0.61 (0.87) | −2.36 (1.47) | 0 | +345 |
| quad | BearLow | **+1.74 (1.35)** | −0.58 (1.08) | −3.11 (0.77) | −2.85 (0.47) | 1 | −1,266 |

粗體 = 超 null p95。〔E〕vol 軸：三 regime 的 premium 符號逐折翻轉（low F0 +1.75 → F1 −1.66；high
F2 +1.31 → F3 −1.73），無一致方向。quad 軸：BullHigh 四折皆正（+0.66~+1.74）但僅 F2/F3 超 null
（F0/F1 之 null p95 達 1.7–2.2，因早期 universe 小、regime 段落少、shuffle 方差大）；Bear 兩象限
premium 深負（BearLow F2/F3 −3.1/−2.8）。

## 3. regime 可測性探針（不進判準）

| fold | 3-way OVR AUC | n_test |
|---|---|---|
| 0 | 0.733 | 1473 |
| 1 | 0.802 | 2458 |
| 2 | 0.768 | 2891 |
| 3 | 0.705 | 3544 |

〔E〕vol 三分位由 4H 當下特徵（ATR/C、|r1|、|r6|、r42 z）持出可測（0.71–0.80，非退化亦非平凡 1.0，
因 rolling percentile 基準隨 90 天窗漂移）。

## 4. 逐預測裁決

| 預測（凍結） | 裁決 |
|---|---|
| **P-B-1** vol regime 由 obs 可測；TSMOM 條件化 premium 若正，量級落 shuffled null p95 內，≥3/4 folds 不成立 | **兌現**：可測 ✓（AUC 0.71–0.80）；≥3/4 folds 0/7 ✓；「落 null 內」對 vol 軸 ✓（超 null 者各僅 1 折且符號翻轉）、對 quad BullHigh 部分 ✗（2/4 折超 null、四折同號）但未達判準 |

## 5. 判準套用〔S〕
「存在某 regime premium > null p95 於 ≥3/4 folds → 呈報；否則關閉」——**0/7 → regime gate 軸對
crypto_universal TSMOM 4H 載體關閉（dev < 2022 窗）**。

## 6. 執行者推論〔I〕

- BullHigh 2/4（四折同號、後兩折超 null）是唯一未被完全否決的方向：「多頭且高 vol 時 TSMOM 更強」
  與動量文獻的 trend-vol 交互一致，但本窗 null 方差大（早期 universe 3–5 檔）、且 Bear 象限的深負
  premium 說明條件化主要是「trend regime 自身（多頭市場）」而非 vol gate——在 2017–2021 牛市偏態
  樣本上，這與 L-CAA 系列「多頭 buy-and-hold 反更優」同源，不宜作為 gate 候選。
- 若用戶裁決納入 2022-01-01～2024-12-10 段（crypto_universal 自身 dev、非 OOS），null 方差會縮小、
  universe 齊全，BullHigh 的 2/4 可獲得一次非 OOS 的複測；本輪依紅線未讀。
- frozen/OOS 未觸；零訓練。
