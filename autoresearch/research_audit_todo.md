# Research Audit — 修改項分類 Todo

> 來源：2026-06-05 全 repo Research Audit。依「對 reward 的影響」分 A/B/C 三類，
> 目的：在進行 feature IC/MI 與 feedback 研究時，**隔離會破壞 reward 信號可比性的改動**。
>
> **核心耦合事實**：`combined_v2` reward 只讀三樣輸入 —
> ① `RSI_20`（特徵欄，[combined_v2.py:156](../modules/feedback/combined_v2.py#L156)）
> ② `Close`（raw price）
> ③ `portfolio_history` PV（broker/account 的 PnL）。
> → 除 `RSI_20` 外的特徵都**不進 reward 公式**；任何改 PnL/成交/帳務的東西會改 reward **數值**。

---

## 邊界定義

- [x] **D1 — 已消解（2026-06-08，RSI 移除）**：原問題「RSI_20 既是特徵又是 reward 輸入，RSI 特徵研究是否算 A 類」。
      `combined_v2_use_rsi=false`（commit `fe838b5`）後 **reward 不再讀 RSI_20** → dual role 消失，
      **RSI_20 變純特徵**，RSI 家族特徵研究歸 B 類、無 reward 耦合。核心耦合事實降為兩輸入（Close + PV）。
- [x] **D2 — 已決（2026-06-08）**：PnL-dynamics 全屬 A 類、flag 預設關、另開實驗，且 OHLCV 優先：
      - **slippage（A6）**：延後但保留參數（params.py:370），現不接 broker。
      - **funding（A7/A8）**：方向性正確性綁**外部真實 funding 序列**（OHLCV 算不出；常數 rate 做方向性會生 farming 漏洞）→
        OHLCV-only 下維持現行 symmetric 保守模型，A7/A8 歸「待新資料模態 campaign」（見 A 類 funding 結論）。
- [x] **D3 — 已決**：具名 config、預設維持現值、不綁市場 → 解鎖 B10（已 live）。

---

## 🔴 A 類 — 會影響 reward（公式或數值）→ 必須 flag-gate、不與舊 baseline 直接比 reward

| # | 項目 | 檔案位置 | 類型 | 狀態 |
|---|------|---------|------|------|
| A1 | ~~RSI shaping 改 potential-based~~ | combined_v2.py / rsi.py | reward 公式 | ✅ **超越**（改為移除 RSI，非重塑；`use_rsi` 開關 `fe838b5`）|
| A2 | ~~移除 combined_v2 flat-hold 豁免~~ | modules/env/single_target_env.py:211-217 | reward 公式 | ⊘ **不做**（用戶要 flat 有 reward；豁免保留）|
| A3 | lock_in_bonus 改 magnitude-scaled | combined_v2.py:117-118 | reward 公式 | ☐（併入比例 campaign）|
| A4 | terminal/bankruptcy penalty 去重複計 | modules/env/single_target_env.py:225-235 | reward 公式 | ✅ **完成**（flag-gated 預設關，feedback-aware，commit `d38b7e7`）|
| A5 | ~~修 RSI_20 計算（窗/多TF/prefilter去噪後算）~~ | technical_indicators.py | reward 輸入耦合 | ✅ **超越**（RSI 不再進 reward → RSI_20 純特徵，窗/多TF 研究歸 B 類/data）|
| A6 | 套用 slippage（fill price） | broker.py（**params.py:370** `slippage_rate=0.0002` dead）| PnL→reward 數值 | ⏸ **延後**（用戶：保留參數、暫不接 broker；未來 slippage 研究）|
| A7 | funding 雙向永扣 → 按 side 正負 | account.py:204 / broker.py:176 | PnL→reward 數值 | ⏸ **延後 — 需外部真實 funding**（見下 funding 結論）|
| A8 | 清算時點納入 funding 侵蝕 margin | broker.py:160-180 | PnL→reward 數值 | ⏸ **延後 — 同 A7（綁外部 funding 序列）**|
| A9 | multi_target 跨標的估值 bug | multi_target_env.py:122,239 | PnL→reward（multi） | ⏸ **延後**（用戶：multi 非當前目標）|

> **2026-06-08 RSI 移除連帶更新**（commit `fe838b5`，campaign `btcusdt_1min_combined_v2_norsi`）：
> A1/A5 由「移除 RSI」超越、D1 消解、A2 確定不做；A6/A9 依用戶決策延後。
> A3（lock_in magnitude-scaled）併入未來「比例 campaign」一起調。
> ⚠️ 提醒：誠實性修正讓回測更真實（防假正），但**不破 CAGR≤0 天花板**（根因 A，baseline.md §結構性結論）。

> **2026-06-08 A7/A8 funding 結論（用戶「OHLCV 優先」）**：
> - **funding rate 本質是 OHLCV 以外資訊**——交易所依 premium index 每 8h 設定、會在正/負間波動，OHLC 算不出。
> - 現行用**常數 scalar** `funding_rate`（[params.py:428](../modules/params.py#L428)，且 `<0 raise ValueError`）近似 → symmetric 雙向永扣（A7 旗標的「問題」），但**偏悲觀=安全、無 farming 漏洞**。
> - **「按 side 正負」+ 常數 rate 是陷阱**：rate 恆 ≥0 下方向性 → 空單每結算「收」無風險 carry，在根因 A（DA≈0.5）下 agent 學「抱空收 funding」→ **假性正報酬=假正**，反違誠實性。
> - **無法同時「OHLCV-only」+「無偏方向性 funding」**：要無偏方向性，rate 必須是真實有號時變序列＝外部資料。
> - 真實序列**已存在** `Datas/external/BTCUSDT_funding_rate.parquet`（L-MO10 收集，6183 筆/5.7 年，有號）但**只用於 oracle-MI gate（funding 作特徵，L-MO10 證冗餘）、未接 broker 作成本**。
> - **決議**：OHLCV-only 下 **維持現行 symmetric 保守 funding，不做 A7/A8 方向性**；A7/A8 歸「**待新資料模態 campaign（funding 序列接 broker）**」一起做。
> - 訂正：先前「A7 最小修正零外部資料」只看公式、漏看 farming 漏洞——方向性的**正確性綁在外部 funding 序列**上。
>
> **A4 已完成（2026-06-08，commit `d38b7e7`）**：feedback 加 `reward_accumulates_pnl` 屬性
> （base False / RawPnlFeedback True）+ flag `fix_terminal_pnl_double_count`（預設關）；flag 開 且
> feedback 累積 PnL（raw_pnl）時終端略過 proportional_loss。shaping feedback（combined_v2/sortino）無作用。
> → **A 類在 OHLCV-only 約束下已無可安全執行項**；剩餘（A3 比例 campaign / A6 slippage / A7-A8 funding /
> A9 multi）皆延後至對應 campaign 或新資料模態。

## 🟢 B 類 — 不改 reward 公式（只改 observation / IC / MI）→ 本次研究目標變數

> 副作用：改特徵維度 → observation shape 變 → 舊 saved_models 失效、observation 層不可比（但 reward 公式可比）。

| # | 項目 | 檔案位置 | 影響 | 狀態 |
|---|------|---------|------|------|
| B1 | Autocorr_State 改用 Returns（修死特徵 ≡+1） | statistical_features.py:97 / _hlc3.py:66 | IC/MI | ☑ |
| B2 | 移除/修 Hurst_State（死特徵 ≡+1） | statistical_features.py:5-18,103 | IC/MI | ☑ |
| B3 | drop / one-hot Regime_Quadrant（nominal-as-float） | regime_features.py:79 | IC/MI | ☑ |
| B4 | Spectral entropy/centroid/dominant 降級（**v4 專屬**） | spectral_features.py | IC/MI | ☑ v4 |
| B5 | HLC3 共線家族精簡 | technical_indicators_hlc3.py / _stat | IC/MI | ☑ v3 |
| B6 | Returns 保留符號（去 `.abs()`） | price_features.py:11,14 | IC/MI | ☑ |
| B7 | Gap_Volatility 正規化（非穩態） | price_features.py:27 | IC/MI | ☑ |
| B8 | BB_Position_Momentum 去 hard-code 100（修 KeyError） | technical_indicators.py:26 | bug + IC | ☑ |
| B9 | 資料缺口 reindex / train-test embargo gap | load_data.py / params.py:17-22 | 資料衛生/IC | ☑ |
| B10 | `technical_indicators` 252 窗改具名 config（Momentum/Vol_Ratio/HLC3） | technical_indicators.py:31,98 / _hlc3.py:31 | IC/MI（見 D3） | ☑ |

### 跨版本傳播與版本專屬待辦（2026-06-06 架構分析）

**共用 core 已自動傳播**：B1/B2/B3/B6/B7/B8/B10 全改在共用 feature group 類別，v2/v3/v4 共用、v3_mtf 繼承 v3 → 已 live 於三版本（但 IC 只在 **v2** 量測；要認列 v3/v4 需各自重跑 ic_dump）。

**版本專屬「平行版」缺陷（獨立檔、未隨共用 core 修到）**：

| 項 | 版本 | 缺陷 | 狀態 |
|----|------|------|------|
| B1-HLC3 | v3 | `statistical_features_hlc3.py:71` `Autocorr_HLC3_State` 同 B1 bug：用 `df["HLC3"]`（價格）算 autocorr 非 `Returns_HLC3`（docstring 還寫錯）→ autocorr≈+1 no-power | ☑ 完成（見下）|
| B4 | v4 | spectral entropy/centroid/dominant 降級 | ☑ 完成（見下）|
| B5 | v3 | HLC3 共線家族精簡 | ☑ 完成（見下）|

> 紀律：版本專屬項須在**該版本**上量 IC（固定 PV、單變因），不混入 v2 對比。

✅ **B4 完成（v4 spectral 降級三項、留 band_ratio）**：
- v4 IC baseline 建立（111 特徵）。spectral 四項在所有 horizon×split |IC| < 0.02，且 **MI ≈ 0**（0.0006~0.0008 nats，用戶要求補測）→ IC no-power 被 MI 證實、非漏掉非線性。
- 跨窗查證（256/1440/10080）一致：週級窗 max IC 0.0162 仍 <0.02；本次 256 與過去 window-sweep 完全吻合。
- 落地：`spectral_features.py` `get_feature_definitions()` 移除 Spectral_Entropy/Spectral_Centroid/Dominant_Period，留 Band_Power_Ratio（compute 不動，保 drift 選項）。v4 111→108。報告 `bclass/B4_spectral_demote.md`。
- SpectralFeatures 為 v4 專屬，不影響 v2 主體。

✅ **B1-HLC3 完成（v3 Autocorr_HLC3_State no-power → 移除，鏡像 B1）**：
- bug：`statistical_features_hlc3.py` `_calc_autocorr_state` 用 `df["HLC3"]`（價格，docstring 寫錯成 returns）→ autocorr≈+1。
- v3 量測（鏡像 B1 兩輸入）：HLC3 價格版 max|IC| 0.015、修正 Returns_HLC3 版 max|IC| 0.010，**皆 <0.02 no-power**。
- 落地：移除 emit（107→104）、func 保留+NO-POWER 註記、修 docstring；Skew/Kurt_HLC3 不動。報告 `bclass/B1_hlc3_autocorr_nopower.md`。
- v3/v3_mtf observation −3；v2/v4 不含 HLC3 不受影響。⚠️ mcts_oracle 工具 hardcode `Autocorr_HLC3_State_{50,100}`（讀 cache，follow-up）。

✅ **B5 完成（v3 HLC3 共線精簡，只砍 10 共線）**：
- 新工具 `collinearity_hlc3.py` 量 corr(HLC3, Close版)。結果乾淨雙峰：BB/RSI/Momentum_HLC3（10）|spearman| 0.95–0.999 高共線；Skew/Kurt_HLC3（6）r 0.30–0.46 非共線。
- 用戶拍板「只砍 10 共線」：移除整個 `TechnicalIndicatorsHLC3` 輸出（compute no-op + definitions []），保留 6 個 Skew/Kurt_HLC3（雖 no-power，非共線）。v3 104→94。
- RSI_HLC3 雖 strong_test 但 = RSI(Close) 同訊號，砍不丟 alpha。報告 `bclass/B5_hlc3_collinear.md`。
- ⚠️ mcts_oracle 工具 hardcode `RSI_HLC3_100` 等（讀 cache，follow-up）。

## ⚪ C 類 — reward 與 feature 都不碰（infra / eval / metric / 可重現性）→ 詳見下方討論

> ⚠️ 內部再分兩層：**C-pure**（純 infra，完全安全）vs **C-metric**（改 best-model 選擇/KPI，
> reward 不變但「報告的 KPI」跨 trial 不可直接比，需重訂 KPI baseline）。

| # | 項目 | 檔案位置 | 子層 | 狀態 |
|---|------|---------|------|------|
| C1 | train.py:225 `model.load` classmethod 誤用 → eval 載入無效 | train.py:225 | C-pure | ☐ |
| C2 | Sortino/Calmar 回 `inf` → best-model 選擇凍結 | performance_metrics.py:83,86,144 | C-metric | ☐ |
| C3 | callback `current_mean > best` 無方向感知 + inf-freeze | callback.py:361 | C-metric | ☐ |
| C4a | valid 隨機選窗 → **由 W1 取代**（不單獨修，改用 walk-forward 固定 fold 窗） | single_target_env.py:91 | 併入 W1 | ☐ |
| C4b | train 段起點隨機改用 `self.np_random`（殘留小修） | single_target_env.py:91 | C-pure | ☐ |
| C5 | network feature extractor 無 NaN/inf guard | network.py | C-pure | ☐ |
| C6 | DataFrame 每次 reset 全量 `.copy()` / npy 無 mmap | single_target_env.py:75 / load_data.py:76 | C-pure | ☑ |
| C7 | `_analyze_trades` 只配 Buy→Sell，忽略 short → WinRate/min_trades 盲半邊 | performance_metrics.py:89-122 | C-metric | ☐ |
| C8 | 年化因子參數化 `periods_per_year`（台股252/虛幣365），`:53` 365.25 保留 | performance_metrics.py:71,74,79,87 | C-metric（排名不變） | ☐ |

## 🔵 設計議題（討論中，與 C4 連動）

| # | 議題 | 關聯 | 狀態 |
|---|------|------|------|
| W1 | 固定分割 → Rolling walk-forward（僅 pre-2022 開發集；test 不動） | C4a, B9, load_data.py:457-492 | 設計定案中 |

### W1 設計定案（2026-06-05）
- **範圍**：僅 pre-2022-01-01 開發集做 walk-forward；**test（≥2022）固定不動**，最終一次性 OOS。
- **TF 分流**：`kline_freq ≥ 1Day` 維持現狀固定 70/30（資料不足）；`< 1Day` 走 Rolling walk-forward。
- **層級**：(b) walk-forward RL（每 fold 一次完整訓練）。
- **窗口**：Rolling 固定長；每 fold `train:valid = 7:3`，valid 不重疊鋪滿。
- **幾何**：`V = L/(K+7/3)`、`T=(7/3)V`、`T+K·V=L`。
- **fold 數**：`wf_n_folds` 參數化；routine 預設 **K=3（3×）**，確認/結案 **K=5（5×）**。
- **purge**：每 fold 內 train-end↔valid-start 挖 ≥ `max(feature_window+horizon)` gap（併解 B9）。
- **聚合**：報跨 fold valid metric 的 median + IQR（補單分割/無 CI 弱點）。
- **最終 test 模型產生方式**：✅ OPEN-1 (i) — walk-forward valid 只選特徵/超參，winner 用全 pre-2022 重訓一個 final model，test 只評一次（test 最純）。
- **新 config**：`split_mode`、`wf_scheme`、`wf_n_folds`、`wf_purge_bars`、`wf_train_valid_ratio=0.7`。
- **分類**：改「資料切分 + eval 定義」，不碰 reward 公式/特徵計算；但改 best-model 選擇基礎 → KPI 與舊單分割不可直接比，需重訂 baseline。

#### OPEN（已拍板 2026-06-05）
- ✅ **OPEN-1 = (i)**：walk-forward valid 只選特徵/超參 → winner 全 pre-2022 重訓 final model → test 評一次。
- ✅ **OPEN-2 = 只做 per-fold purge**，fold 間不 embargo。
- ✅ **執行方式 = 開新 branch（非 /worktree）**。

> 成本提醒：每 fold = 一次完整訓練，且「禁止並行訓練」→ K× 為順序 wall-clock。
> winner 另加 final 重訓 = `K+1` 次（僅確認時付）。routine K=3、結案 K=5。

---

## 執行狀態（branch `feat/walkforward-eval-hygiene`，2026-06-05）

✅ **批次 1（C-pure）+ 批次 2（W1 + C-metric）已實作並單元驗證：**
C1 ✅ / C2 ✅ / C3 ✅ / C4a ✅(由 W1 取代) / C4b ✅ / C5 ✅ / C6 ✅ / C7 ✅ / C8 ✅ / W1 ✅
- 已驗證：fold 幾何(7:3/不重疊/purge/TF gate)、C8 auto 365/252+override、C2 finite cap、
  C7 short 往返、C5 nan guard、C3 方向、CLI 自動產生、全模組 import OK。
- ✅ **W1 fold-loop runtime 已真跑驗證**（2026-06-05，`autoresearch` branch）：
  BTC 1MIN、開發集縮至 2017-08-17→2017-09-20（≈49K bar）、K=2、n_steps=2048、
  total_timesteps=4096、wf_evaluation_interval=1。結果 exit 0，逐項 PASS：
  派發進 `_run_walkforward`、fold 幾何（train=25895/valid=11141，與 7:3 估算吻合）、
  每 fold train+eval 完成、`eval_ctx.best_metric` 有限回讀、跨 fold median/IQR 聚合 +
  `logs/w1_smoke/walkforward_summary.txt`、per-fold 目錄隔離（fold_0/fold_1）、
  C3 -inf sentinel 方向感知。metric 全 0 為預期（4096 steps 不收斂，只驗 wiring）。
- ✅ **final-on-test 路徑（`wf_final_on_test=True`）已真跑驗證**（2026-06-05，指令 B：
  加 `--data.test_start_date 2025-04-01 --run.wf_final_on_test true`）。exit 0，PASS：
  `[W1] === FINAL：全開發集重訓 → test 一次性 OOS ===` → 全開發集重訓 final model
  （`saved_models/.../final/`）→ test 僅此一次 deterministic+masked 評估 →
  `logs/.../final/test_oos_metrics.txt` 落盤；fold_0/fold_1/final/checkpoints 目錄隔離正確。
- 🎯 **W1 + C 類 runtime 全數驗證完畢，研究前置結案。** 程式碼（C1–C8/C4a-b/W1/C6 mmap）
  + runtime（fold-loop + final-on-test）皆 PASS，可進入 B 類 IC/MI 研究主體。
- B10（technical_indicators 252）**未動**：屬批次 3 且 D3 語意未定，刻意延後。

### C6 補完（branch `autoresearch`，2026-06-05）
- 先前 C6 ✅ 僅涵蓋「single_target_env 移除每次 reset 全量 `.copy()`」一半；
  audit 指定的另一半「load_data.py:76 npy 無 mmap」當時未做。
- 本次補上：`_load_multi_target_npy` 改 `np.load(..., mmap_mode='r')`，刪 eager `.astype`，
  float32 轉型延後到 `_split_npy_by_date` 切片後逐段 `astype(copy=False)`，
  multi-target 載入峰值記憶體 ~2× → ~1×。已 smoke 驗證（float64/float32 兩種磁碟 dtype
  數值等價、切片脫離 memmap、module import OK）。
- single_target `_load_from_npy`（load_data.py:306）刻意**不**改 mmap：`allow_pickle=True`
  可能含 object（Date 字串）欄無法 mmap，且後續 `pd.DataFrame()` 本就全量複製，無實益。

## B 類執行狀態（branch `feat/bclass-ic-mi-features`，2026-06-05）

決策邊界（用戶拍板 2026-06-05）：
- **D3** = 具名 config、預設維持現值、不綁市場 → 解鎖 B10（後續批次）。
- **B2** = 砍連續 `Hurst_100`、保留 Hurst 互動特徵；**B3** = Regime_Quadrant 改 one-hot 重測。
- **B 類只做到 Layer 1 IC/MI 對比就收**（不接 Phase B 短訓）。
- 落地形式 = **直接改共用 core processor、不 flag-gate**（接受 V1 baseline 數值一併修正）。

✅ **第一批 B6 + B8 完成**（修正後 IC baseline 已建立）：
- 新工具 `tools/feature_diagnostics/ic_dump.py`：dump 完整 per-feature IC → CSV（補標準工具只印 Top-20 的不足）。
- 報告 `autoresearch/feature_diag/btcusdt_1min/bclass/B6_B8_ic_comparison.md`（PRE/POST 全表同目錄）。
- **B6**：去 `.abs()` 後 Return_10/20 Test \|IC\| 0.002→0.025，跨 strong_test 門檻（均值回歸訊號，三 split 同號）→ Keep。
- **B8**：三欄 `BB_Position_Momentum_{20,50,100}` 由完全相同 → 分化為獨立 per-window 訊號 + 消除 KeyError → Keep。
✅ **B1 完成（結果 = no-power 移除，否決 audit 原文「改 Returns 修好」）**：
- 實測 Autocorr 家族在 raw-Close 與 Returns **兩種輸入皆 no-power**（BTC 1MIN, Test |IC| h=30 < 0.005）；
  1-min 報酬 lag-1 autocorr ≈ 0（efficient market）→ 換輸入救不起來。報告 `bclass/B1_autocorr_nopower.md`。
- 落地（用戶拍板「移除+註記」）：`statistical_features.py` 源頭不再 emit `Autocorr_State_{w}`/`Autocorr_20_Stability`
  （num_columns 74→70），`_calc_autocorr_state` **保留但加 NO-POWER 註記、不被呼叫**；
  `Fit_Model.yaml` BTCUSDT 同步刪 4 個冗餘 Autocorr drop 項（避免 make_env.py:60 重複扣維度）。
- BTCUSDT 訓練淨維度不變（原本就 drop）；V3 `Autocorr_HLC3_State` 未動，未來 V3 campaign 另測。
✅ **B2 完成（連續 Hurst_100 移出輸出、保留 Hurst 互動）**：
- audit 措辭修正：`_calc_hurst_state`（≡+1）是 dead code 從未進輸出；真正 emit 的是連續 `Hurst_100`（no-power, Test |IC| h=30 ≈0.003）。
- 互動 `Momentum_x_Hurst`（Test |IC| 0.021, strong）/ `OC_Gap_x_Hurst` 讀 `Hurst_100` 欄 → 不能盲砍。
- 落地（外科手術）：`statistical_features.py` `compute()` **保留** `Hurst_100` 計算（互動輸入），僅 `get_feature_definitions()` 移除其輸出（70→69）。互動三欄不動。
- 驗證 `ic_full_b2.csv`：僅 Hurst_100 移除，三個 x_Hurst IC 與 PRE 完全一致。報告 `bclass/B2_hurst.md`。
- 下一步：B3（見下）。

✅ **B3 完成（Regime_Quadrant float → one-hot；訊號真實，Keep）**：
- 拆 one-hot 後符號完全連貫：多頭象限 IC 負、空頭象限 IC 正（趨勢均值回歸，與 B6 同向）；四象限 h=30 多數跨 strong_test（Test）。
- 判定：float IC **非純序數假象**（0,1=bull/2,3=bear 編碼恰與 trend 軸單調而撞對），但 one-hot 更穩健（不依賴標籤排序）→ Keep one-hot。
- 落地：`regime_features.py` `Regime_Quadrant_{w}` float → `Regime_Quad_{w}_{4 labels}` binary（num_columns 69→78，+9）；`compute_regime_metadata` 與 V1 不動（RegimeFeatures 僅 V2/V3/V4）。報告 `bclass/B3_quadrant_onehot.md`。
- ⚠️ Follow-up：`tools/mcts_oracle/*`（已結案）hardcode 讀 `Regime_Quadrant_100` 欄；讀 cache npy 故無立即破壞，未來重建 cache / 重啟 MCTS 需改欄名。
✅ **B7 完成（Gap_Volatility 正規化；穩態修好、IC 仍 no-power → 保留正規化版）**：
- 裸 `(H-L).std()` 絕對價格單位、隨 BTC 價位 ×2.8 機械漂移；改 `((H-L)/Close).std()` scale-free。
- IC 兩形式皆 no-power（Spearman rank 在 rolling 窗內除常數不改排序）→ IC 抓不到，改以跨時期分布漂移實證：raw ×2.8（價位污染）vs rel ×0.44（真實 vol regime）。
- 用戶拍板「保留正規化版（衛生修正）」。shape 不變（78）。報告 `bclass/B7_gap_volatility.md`。
✅ **B10 完成（長窗具名 config，behavior-preserving）**：
- 編號撞號釐清：字面 252 窗（Momentum/Vol_Ratio/HLC3）早由 magic-audit `refactor(B10)` 抽成 `long_rank_window`(default 252)，D3 語意已在 metadata；本 campaign B6-B7 全程即此狀態，**無 code 可改、已 live**。
- 本次順手：唯一殘留 hardcoded 長窗 200（Momentum_Bull/Bear_Regime 趨勢 MA）→ 具名 `momentum_regime_ma_window`(default 200，市場無關)。
- 驗證：B7 vs B10 全 1170 項 IC **零差異** → 純參數化、零行為變化；run 未 crash → field 正確接線。報告 `bclass/B10_named_long_windows.md`。
- 下一步：B4（Spectral 降級）、B5（HLC3 共線，僅 v3，本 v2 campaign 範圍外）、B9（資料缺口/embargo，與 W1 連動）。對照起點 = `ic_full_b10.csv`（78 特徵，= b7 等價）。

## 執行原則

1. **C-pure（C1,C5,C6）** 最安全，可立即在當前 feature 分支動，提升 eval 正確性與穩定性。
2. **C-metric（C2,C3,C4,C7）** 不改 reward，但改 best-model 選擇/KPI → 需在一個乾淨點一次補齊並重訂 KPI baseline。
3. **B 類** 是研究主體，依單變因原則逐項做 IC/MI 前後對比。

> ✅ **B 類全數完成（2026-06-06）**：v2 主體 B1/B2/B3/B6/B7/B8/B10 + 版本專屬 B1-HLC3(v3)/B4(v4)/B5(v3) + B9(資料衛生)。
> **B9 結論**：①fixed-split purge 補上（config `fixed_purge_bars` 預設 0 behavior-preserving）；②35 缺口經 Binance 公開 API 實證**全為真停機、0% 可補**（`gap_fill_report.tsv`），無動作；③dev/test embargo 純 config、依 W1 不預設啟用。報告 `bclass/B9_data_hygiene.md`。
4. **A 類** 一律 flag-gated 預設關，另開實驗，不污染 B 類的 reward 觀測。
