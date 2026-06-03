# Research Tree — obs_edge 子專案（BTC 1MIN，observation 方向 edge 追查）

> **Status: CLOSED — NoGo（2026-06-03）。**
> 起源：`mcts_oracle` 結案（L-MO16）確立 root cause A = observation 缺方向 edge。
> 本子專案（使用者提問驅動）窮盡「**換特徵表徵**」與「**換資料模態**」兩條補 edge 路徑，**全 Layer-1、不進 RL**。
> Gate：oracle-MI(feature, argmax V*) ≥ 0.05（OHLCV baseline 0.0135）或 forward-IC > OHLCV ceiling 0.0577。
> 完整 Lesson L-MO17/18/19 見 baseline.md §C-5；本檔只留因果骨架。
> 圖例：`✓` pass · `✗` NoGo · `⟳` 修正先前結論 · `◐` 邊界。

```
root（mcts_oracle L-MO16：1MIN observation 缺 edge；嘗試換表徵 / 換模態補之）
│
├─✗ A. 頻域視窗/尺度掃描（驗證使用者「拉長視窗間接代替 kline_freq」假設）
│  ├─✗ rFFT 視窗 W 256→2048 | Spectral_Entropy 單調微升 0.0050→0.0121（最強 Centroid_1024 0.0207）| marginal：僅現於 h=240、無向、換 W 不換 target
│  ├─✗ wavelet 層級 J 4→8 | 最淺 Wavelet_D1 0.0269 反最強，深層 D5–D8 衰減至 no_power | 加深不解鎖低頻 alpha
│  └─✗ 多尺度週期 daily/weekly window + cycle-drift（新增 flag-gated）| 最強 Centroid_10080 0.0162、strong=0/no_power=76、MI≈0 | < 1MIN ceiling 0.0577
│     | 合論：三路全敗給 signed ATRNormReturn(0.038)；根因=缺方向非缺頻率解析度 | [report](../feature_diag/btcusdt_1min/window_and_version_tf_ic_mi.md) · L-MO17
│
├─✗ B. 版本 × resample TF 矩陣（首補「固定 TF 比 v2/v3/v3_mtf/v4」缺口）
│     | 1MIN 四版本全 0.0577（v3_mtf broadcast 不抬升部署 TF ceiling、v4 n_strong 27→21）；max|IC| 由 TF 軸決定非版本軸；版本增量只在高 TF MI/n_strong（1day v4 WickAsym 0.318*，warmup 截斷打折）
│     | NoGo：訊號住 TF 軸不住版本軸 | [tsv](../feature_diag/btcusdt_1min/version_x_tf_ic_mi.tsv) · L-MO18
│
└─✗ C. Tier-1 外部資料模態 gate（L-MO16 roadmap；API key 經 dotenv，值不外洩）
   ├─ 能力盤點 | Binance 可得=basis/taker-flow/mark/index/funding；不可得=OI 歷史/所有 long-short/真 L2（端點 30 天 retention + data.binance.vision 沙箱封鎖 HTTP 000 + key 不解鎖歷史）| [probe](../../tools/external_data/binance_capability_probe.py)
   ├─✗ basis（premium index, 2019-12, 2.82M rows）| oracle-MI 0.0004、fwd-IC 0.040<ceiling、跨 split 衰減 | NoGo：與 funding 冗餘 L-MO10 一致 | [tsv](../feature_diag/btcusdt_1min/basis_oracle_gate.tsv)
   └─✗ taker order-flow（klines 第9欄, spot 2017, 4.04M rows；「L2 imbalance」免費最佳替代）| oracle-MI 0.0020、fwd-IC 0.041<ceiling（netflow 三 split 穩定負 IC=流動性取用逆向，量級不足）| NoGo：免費 Binance 模態窮盡
      | 結論：免費路徑窮盡 → 突破需付費 L2/OI 檔（Tardis/Kaiko/Glassnode，使用者採購決策）| [report](reports/tier1_external_modality_gate.md) · L-MO19
```
