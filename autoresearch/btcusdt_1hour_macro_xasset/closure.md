# Closure — btcusdt_1hour macro_xasset

> **Status: CLOSED（2026-06-11）— §10 early-abort, effectively NoGo（樣本受限，未否證假設本體）**。
> 承接 cross_asset closure（同質籃子=濾波器）：測「非同質 macro 資產 lead-lag 抬 BTC 1h **gross**
> edge」。3 臂（股指/黃金/美元）連續 GateFail、根因結構性 → 強制 STOP。詳述在 reports/。

## 硬 gate（P-METHO-01，未過禁進 Phase B）

gross-lift（aug gross 顯著 > base 且超 fold noise）+ cost-decoupled net>0（breakeven >3bps）。
**三臂皆未過 gate 1（gross-lift），故未進到 cost/null 階段。**

## Phase A 結果（離線 gate，單變因，每臂換 1 macro 族；WF K=3, D∈{24,120}）

| trial | macro 族 | 機制 | gross lift（D24/D120, npos） | max lead-lag \|IC\| | decision |
|---|---|---|---|---|---|
| mx_001 | NQ+ES 股指期貨 | risk-on 流領先 | −1.51(0/3) / −0.86(1/3) | 0.122（ES, 反向, ~2σ） | GateFail |
| mx_002 | GC 黃金 | 避險輪動 | −1.12(0/3) / +0.37(1/3) | 0.016（≈噪音地板） | GateFail |
| mx_003 | DXY+EURUSD 美元 | 流動性逆向 | −1.93(0/3) / −0.74(1/3) | 0.037（DXY, 反向） | GateFail |

A4（TNX/IXIC）未跑（§10 達標、先驗同質）。

## 結案 verdict（effectively NoGo — 但 caveat 重要）

1. **三臂三機制全無 gross-lift**：加 macro 衍生特徵一律 aug<base、MI_LB lift 全負、gross lift
   每臂僅 0/3 與 1/3 fold 正 → 11K bars 下純放大過擬合。
2. **根因結構性（2 層）**：(i) **樣本天花板**——yfinance 1h 730 天硬上限 → 共同窗口僅 11,281 bars /
   15.5 個月單一 regime，baseline BTC v5@1h 自身 MI_LB 已 <0（vs 1min 線 +0.013），加任何外生
   維度都惡化；(ii) **時間尺度錯配**——macro→BTC 方向關係本質低頻/事件驅動/非穩態（呼應
   [[project_fomc_macro_closure]]），1h 連續特徵 + 單 regime 抓不到。
3. **未否證假設本體（誠實邊界）**：範圍嚴格限「Close-only 淺衍生 + GBDT + 免費 1h 15.5 月」。
   未測：(a) macro 過 v2/v5 processor + IC top-k 深提取（mx_001b）；(b) tinyTF 序列 probe；
   (c) 付費長歷史補樣本。樣本受限**無法區分**「macro 真無 edge」與「edge 在但測不出」。
4. **不投 Phase B**：未過硬 gate。前進 = 補樣本（付費長歷史 1h）重跑，或外圈 L2/on-chain。

## baseline.md diff

§B 飽和軸 + §C 新增 **L-MX01**；§D 時間線新增 #17。

## 可重用資產

- `tools/macro_xasset/fetch_yfinance_1h.py`（7 ticker 1h → parquet + fetch_log；730 天上限已記錄）
- `tools/macro_xasset/macro_probe.py`：flags `--symbols`（任意 macro 族）/ `--avail-shift`（causal 緩衝）
  / `--shuffle-offset`（null）/ `--gate`+`--exec-costs`（成本解耦 τ-sweep）/ `--ds`/`--folds`。
  session live-mask + live-bar 軸 lead-lag + WF gate，重用 saga `run_gbdt`/`economic_ceiling`/`dp_solver`。
- 落地資料：`Datas/external/macro/{NQ,ES,GC,DXY,EURUSD,IXIC,TNX}_1h.parquet`（2024-01 起，gitignored）。

相關：`../btcusdt_1min_cross_asset/closure.md`（母體）、`../btcusdt_1min_mcts_oracle/`（FOMC macro）。
