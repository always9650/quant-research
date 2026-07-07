# BTCUSDT 1MIN × DataProcessor V3 — 特徵穩定性檢定實驗報告

> 日期：2026-07-06
> 工具：`tools/feature_diagnostics/feature_stability_tests.py`（本次新增）
> 資料：`Datas/BTCUSDT_1min_v3.npy`（本日由 `_raw` 重建，B 類 audit 後 94 特徵，4,039,629 rows 有效）
> 分割：dev = 2017-08 ～ 2021-12（2,287,228 bars，內分 early/late 各半）；frozen test = 2022-01 ～ 2025-05（1,752,401 bars）。**所有篩選判準只使用 dev 內部資訊，test 僅做最終一次性 readout。**
> 特徵規格：見 [`../v3_feature_spec.md`](../v3_feature_spec.md)

## 方法（三層協定落地）

| 層 | 檢定 | 前提假設處理 |
|----|------|-------------|
| ① 分佈穩定性 | PSI（dev早/晚、dev/test；quantile bins 固定於參照樣本）、KS 統計量、單變量 domain AUC（Mann-Whitney） | 只用**效果量**判定（PSI>0.25 或 AUC>0.60 = drift）；不用 i.i.d. p 值（1MIN 自相關使其虛低）；等量子抽樣（200k）控 KL/AUC 的 n confound |
| ② 關係穩定性 | 52 個 30 天不重疊 block 的 Spearman IC 序列 + **Newey-West HAC t**；block 符號一致性二項檢定；dev 前/後半符號一致；**circular-shift label null**（20 偏移） | 自相關→HAC + 不重疊 block（不做 pre-testing）；平穩性→不假設，主判準為 permutation null（保留自相關）+ 符號一致性；label 先算後抽格（L-FF01） |
| ③ 多重校正 | BH-FDR per horizon（94 特徵 × 4 horizons） | q ≤ 0.10 |

Verdict 規則（全部 dev-only）：`stable` = 過 null（p≤0.05）+ 前/後半同號 + block 符號一致 ≥0.70 + FDR q≤0.10；`unstable_flip` = 過 null 但符號不穩；`no_power` = 沒過 null；drift_flag 疊加為 `stable_drifted`。

## 主要結果

### Frozen-test 一次性驗證：dev-only 篩選 OOS 成立

| horizon | stable set | dev→test 符號一致率 | mean \|IC_test\| | rejected set 一致率 | rejected mean \|IC_test\| |
|---------|-----------|--------------------|-----------------|--------------------|--------------------------|
| h=1  | 36 | **0.89** | 0.0117 | 0.62 | 0.0044 |
| h=5  | 52 | **0.98** | 0.0209 | 0.71 | 0.0046 |
| h=30 | 61 | **0.98** | 0.0174 | 0.61 | 0.0049 |
| h=60 | 56 | **1.00** | 0.0167 | 0.61 | 0.0047 |

純 dev 內部統計選出的特徵，在 2022-2025 完全未見過的 test（含熊市+牛市）上符號幾乎全保、|IC| 為 rejected set 的 3–4 倍。**「分佈/關係穩定特徵篩選＝免費 OOS 改善」在 BTC 1MIN 第三次複現**（前兩次：TW 日線 stable-49、TW 1MIN stable-101）。

### ① 分佈層：唯一漂移源＝未正規化的絕對波動水位

94 特徵中僅 **3 個** drift_flag：

| 特徵 | PSI(dev,test) | AUC(dev,test) | 備註 |
|------|--------------|---------------|------|
| `BB_Width_100` | 0.390 | 0.677 | 正規化豁免（`BB_Width_` 前綴），攜帶絕對波動水位 |
| `BB_Width_50`  | 0.270 | 0.646 | 同上 |
| `BB_Width_20`  | 0.192 | 0.623 | 同上 |

與 TW dist_stable campaign 結論鏡像（**絕對波動水位＝漂移載體**），且與 `Fit_Model.yaml` 早已對 BTCUSDT 部分視窗 drop BB_Width 的既有設定互相印證。此 3 欄在關係層同時是 no_power/unstable → 可乾淨剔除，無 trade-off。

**TW 拒絕清單 `MS_BodyRatio_1/5` 在 BTC 不複現**：PSI(dev,test) 僅 0.12/0.009、AUC≈0.50，且雙雙進入 stable 核心集（h5 IC≈−0.049）。支持 L-FF01 的精修結論——TW 1MIN 漂移主源是 session/fill-order pipeline artifact 與 tick 粒度，非該特徵本身；BTC 連續市場無此結構。

### ② 關係層：訊號結構＝全面短線均值回歸

Verdict 分佈（94 特徵 × horizon）：

| horizon | stable | unstable_flip | no_power |
|---------|--------|---------------|----------|
| 1  | 36 | 31 | 27 |
| 5  | 52 | 19 | 23 |
| 30 | 61 | 9  | 24 |
| 60 | 56 | 14 | 24 |

- **h5∩h30∩h60 核心 stable 集 = 47 特徵**（h1 的 36 個中有 35 個含於其中）：RSI 家族、Momentum 家族、Regime_Trend/Quad 全家族、MS_Return 全尺度、MS_BodyRatio 全尺度、Return_N、BB_Position、`*_Position_vH{20,50}`、OC_Gap(+x_Hurst)。
- 頂部特徵 IC **一律負號**（RSI_20 h5 IC −0.061、RSI_100 h60 −0.073、Regime_Trend_100 h60 −0.062）：過去 N bar 漲多 → 未來 h bar 回落，與 tw_supervised 1MIN 的 Close_Position_vH20 負向微結構均值回歸同構。
- `unstable_flip` 類正確攔截了 dev→test 真翻號者：`MS_Range_1440/240` dev IC +0.014/+0.009 → test **−**0.003（TW 日線冠軍 MS_Range_240 在 1MIN 頻率再次不轉移，L-FF01「穩定診斷須部署頻率原生」再獲一證）。
- 四個 horizon 全 no_power（11 個）：`BB_Width_{50,100}`、`Gap_Volatility`、`Volatility_Ratio`、`MA_Distance_20`、`MS_Range_30`、`Skew/Kurt_HLC3_State_{20,50,100}` 之四、`weekday`——時間特徵經 100-bar 局部 z 化後語意失真（見 spec 陷阱 2），weekday 淪為純噪音符合預期。

## 誠實邊界（不可過度解讀）

1. **統計層 GO ≠ 經濟層 GO**。test mean |IC| 0.012–0.021（頂部單因子 0.03–0.05）幅度仍在「根因 A：缺 edge」量級；1MIN 頻率下扣除成本後不構成可交易訊號。本實驗的貢獻是**篩掉主動誤導與漂移特徵、給出穩定觀測子集**，不是發現 alpha。RL Go/NoGo 判定不因此改變。
2. circular-shift null 只有 20 偏移 → p 值下限 1/21≈0.048，「過 null」是粗篩不是精確推論；配合 NW-t + FDR 三重把關後可信度足夠，但頂部特徵的 p_null 全在下限屬解析度限制。
3. test 已做過本次 readout，**同一 test 期不可再用於後續選擇迭代**（selection leakage）。
4. dev 前/後半切分為 row-based（資料連續下近似 calendar）；本資料無 TW 的 calendar-fold 幾何 artifact 風險，但跨市場複用時需改 calendar 對齊。

## 產出物

| 檔案 | 內容 |
|------|------|
| `distribution_stability.tsv` | 94 特徵 × {PSI early/late, PSI dev/test, KS, AUC×2, drift_flag} |
| `relation_stability.tsv` | 94×4 (feature×horizon) × {block IC 統計, NW t/p, 符號一致性, null p, FDR q, ic_test, verdict} |
| `frozen_test_readout.txt` | stable vs rest 的 test 符號一致率彙總 |
| `v3_feature_spec.md`（上層目錄） | 94 特徵的計算式/用意/輸出範圍 |

## 建議後續（依「IC/MI 非主導」原則）

1. **Ablation 訓練驗證**：以 47 特徵核心 stable 集 vs 全 94 特徵各跑一次短訓對照（`Fit_Model.yaml` drop_column 或專用 npy），確認觀測空間縮減對 PPO 的實際影響——這才是主導判準。
2. `BB_Width_{20,50,100}` 可直接加入 BTCUSDT drop_column（分佈漂移 + 全 horizon no_power，零 trade-off）。
3. 若沿用本工具於 TW：`--block-days` 與 BAR_PER_DAY 需依 session 長度調整，且 dev 切分改 calendar 對齊。
