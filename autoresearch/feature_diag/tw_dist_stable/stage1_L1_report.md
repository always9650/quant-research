# Stage 1 — L1 池組成軸：分佈漂移診斷

> Campaign：分佈穩定資料集（誠實 Go/NoGo）。本階段只動 **L1（池組成）**，固定
> processor=v3、normalize=zscore（rolling 因果）、daily、back-adjusted canonical npy。
> 穩定性一律在 **Train 內部時間子折**（pre-2022 分 3 等時段，fold0=早 vs fold2=晚），
> Test 完全不碰。工具 `tools/feature_diagnostics/dist_stable/domain_diag.py`。

## 資料基礎（Stage 0）

- 全宇宙 1443 檔台股日線（871 `.TW` + 572 `.TWO`），materialize 為
  `Datas/{SYMBOL}_1day_OHLCV.npy`，**total-return back-adjusted**（偵測 |簡單報酬|>10.5%
  公司行為跳躍、向前比例調整；716 檔含事件、2435 事件；調整後全宇宙殘留 >10.5% bar = 0）。
- archetype（調整後 CAGR/vol）：other 535 / strong_trend 447 / choppy 283 / calm_lowvol 178。

## 結果

| 變體 | n_sym | n_rows | **domain_auc** | mean_kl | signflip h1/h5/h20 | archetype_H |
|------|------:|-------:|---------------:|--------:|--------------------|------------:|
| balanced_incl | 400 | 430k | 0.9903 | 0.110 | 0.00 / 0.04 / 0.17 | 1.386 (max) |
| balanced_excl | 400 | 443k | 0.9890 | 0.107 | 0.00 / 0.00 / 0.18 | 1.386 (max) |
| full_incl | 1443 | 1.50M | 0.9893 | 0.113 | 0.00 / 0.00 / 0.017 | 1.309 |
| full_excl | 1374 | 1.50M | 0.9893 | 0.113 | 0.00 / 0.00 / 0.017 | 1.314 |

主漂移特徵（binned KL early→late，full_incl）：
MS_Return_240 (0.79)、MS_BodyRatio_240 (0.76)、Low/Close/Open_Position_vH100 (~0.61)、
weekday (0.40)、Volume_Position_100 (0.32)、*_Position_50 (~0.27)。

## 結論：L1 不是分佈穩定的槓桿

1. **domain_auc ≈ 0.99 跨全部 4 變體** — GBDT 幾乎完美區分 Train 內部早/晚時段，
   代表 v3 特徵在 Train 內部（2012–2022）就有**極強的內生時間漂移**；改變池組成
   （大小 / 含不含晚進場）幾乎不動它（0.9890–0.9903）。
2. **late-entry 子軸對 Train 內部度量結構性失效**：晚進場標的（first_t≥2022）按定義
   在 Train 期（<2022）幾乎無資料 → `process_symbol` 因 <300 列跳過 → full_incl 與
   full_excl 的 Train 內部池**完全相同**（所有度量逐位元相等）。late-entry 的真實效應
   只在 Train→Test 邊界可見，留待 Final。
3. **漂移集中在長視窗特徵**（MS_Return_240=1 年期報酬、*_Position_100/50）——本質
   隨牛熊 regime 劇變、非穩態。mean_kl 僅 ~0.11 表示多數特徵低漂移，AUC 飽和由這
   少數長窗特徵驅動 → 指向 **L2（砍高漂移特徵）** 與 **L3（normalization 穩定化）**
   才是真正的槓桿，而非 L1。呼應 saga 核心「瓶頸是 regime 非穩態，非選哪些標的」。
4. **行為多樣性在所有變體皆未塌**：balanced=最大 archetype 熵（1.386=ln4，等權四原型）；
   full 仍覆蓋 (CAGR,vol) 25/25 格。
5. **附帶觀察（與舊 saga 對照）**：full 在 h=20 的 pooled-IC sign-flip 僅 0.017，遠低於
   balanced 的 0.17 — 更多標的讓 pooled IC 更穩（樣本平均效應）。此為 Train 內部早/晚
   pooled-IC 穩定度，與舊 saga 的「balanced 較佳」（指 Train→Test 單因子 OOS sign 穩定）
   是不同度量；且本輪已 back-adjust（舊 saga 跑未調整資料），sign-flip 行為不可直接對比。

## 對下一步的指引

- L1 結案：**池組成非槓桿**。資料集建構在 L1 上依「行為多樣性 + 樣本數」權衡選擇即可
  （balanced~400 最乾淨原型平衡；full 給長窗 pooled-IC 穩定）。
- 真正候選槓桿 = **L3 normalization**（percentile_rank / vol-scaling 設計上就為跨 regime
  穩定化，預期顯著降 domain_auc）與 **L2 特徵**（砍 MS_Return_240 等長窗高漂移特徵）。
- ⚠️ **方法論注意**：domain_auc 在 ~0.99 飽和，對 L1 鑑別力低；下一軸應同時看 mean_kl
  與逐特徵 KL（解析度較高），並考慮把純時間特徵（weekday）排除於漂移度量。
