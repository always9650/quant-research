# Playbook：DataProcessor 版本特徵研究

> 由 `autoresearch/data_program.md` 引用。共用規則見 [_common.md](../_common.md)；曲線分析原則 1-5 見 [_curve_analysis.md](_curve_analysis.md)。

`{PV}` = 本次 campaign 的 processor 版本（`v2` / `v3`），啟動時固定。

## ⚠️ Scope：僅在 Phase A 使用

本 playbook 只在 `data_program.md` 的 **Phase A（Steps 1, 3, 3.5）** 被引用：
- **Step 1**：依「預設探索順序」與「原則 6」選下一個 Δ
- **Step 3**：依「Pre-Training Layer 1 Gate」三條件決定是否進入 cache 轉檔
- **Step 3.5**：把本 trial 的探索參數 materialize 到 `Datas/{SYMBOL}_{FREQ}_{PV}.npy`

**Phase B（訓練）不引用本 playbook**。訓練命令只透過 `--data.processor_version {PV}` 引用 cache。

## 固定參數

| 參數 | 值 |
|------|----|
| `--run.seed` | 42 |
| `--ppo.total_timesteps` | Phase B 短訓 5e5；正式 3e6~6e7 |
| `--run.enable_earlystop` | true |
| `--data.processor_version` | **`{PV}`**（campaign 啟動時固定，campaign 內不切換版本） |
| `--data.enable_data_process` | Phase A Step 3.5: **true**；Phase B: **false** |
| `--data.enable_data_volume` | Phase A: 本次探索值；Phase B: 與 Step 3.5 一致 |

## 可探索維度

> 維度 A / B / C 為 v2、v3 共用；維度 D 僅 v3 有效（v2 campaign 跳過）。
> 參數預設值與語意以 `modules/params.py` 的 `DataConfig` 為唯一事實來源。

### A. Normalization 策略

| 參數 | 範圍 / 選項 | 備註 |
|------|------------|------|
| `--data.normalize_method` | `zscore`, `minmax`, `tanh`, `percentile_rank` | `percentile_rank` = 長視窗 rolling rank，跨 regime 穩定 |
| `--data.clip_strategy` | `hard`, `soft`, `winsorize`, `none` | `hard`=V1 等價；`soft`=`3·tanh(x/3)` 保留排序 |
| `--data.long_window_rank` | 1000, 2500, 5000, 10000 | 僅 `percentile_rank` 用；1MIN 推薦 ≥ 5000 |

### B. 特徵組開關

| 參數 | 範圍 | 備註 |
|------|------|------|
| `--data.enable_regime_features` | true / false | per-window 4 象限 regime 標籤 |
| `--data.enable_multi_scale_returns` | true / false | MS_Return_{1,5,30,240,1440} 有號 log return |
| `--data.enable_data_volume` | false / true | Volume 欄位閘控；先跑 false 基準 |
| `--data.enable_microstructure_features` | true / false | Volume_Burst_Z / OFI_Proxy / Kyle_Lambda；**需 `enable_data_volume=true`** |
| `--data.multi_scale_return_periods` | 例如 `1 5 30 240 1440` | 多選空白分隔 |

### C. Window 結構

| 參數 | 範圍 | 備註 |
|------|------|------|
| `--data.window_sizes` | 例如 `20 50 100`、`5 20 100 500` | 與 Network 共用，改動同時影響 V1/V2/V3 |
| `--data.regime_atr_high_quantile` | 0.55, 0.66, 0.75 | regime_features 用 |

### D. HLC3 平行通道（僅 v3）

| 參數 | 範圍 | 備註 |
|------|------|------|
| `--data.enable_hlc3_indicators` | true / false | HLC3 typical price 版 BB_Width / BB_Position / RSI |
| `--data.enable_hlc3_statistical` | true / false | HLC3 報酬版 Skew / Kurt / Autocorr 狀態特徵 |
| `--data.enable_hl_range_returns` | true / false | MultiScaleRange（HL range / body ratio）通道，補 Close-only 局限 |

## Step 3.5 — Cache 轉檔指令範本

```bash
uv run python tools/process2npy.py \
  --config configs/{CONFIG}.yaml \
  --data.enable_data_process true \
  --data.processor_version {PV} \
  --data.enable_data_volume {enable_data_volume} \
  {本次其他探索參數}
```

**輸出 suffix 對應**（`tools/process2npy.py` 與 `load_data._resolve_npy_suffix()`）：

| `enable_data_process` | `enable_data_volume` | 輸出 | 用途 |
|---|---|---|---|
| false | false | `_raw.npy` | Layer 1 標準輸入（無 Volume 欄） |
| false | true | `_OHLCV.npy` | Layer 1 with Volume（診斷 Volume 相關特徵） |
| true（v1）| — | `.npy`（無 suffix） | V1 processed cache（既有檔名相容） |
| true（{PV}）| false | `_{PV}.npy` | Phase B 訓練 cache（無 Volume 特徵） |
| true（{PV}）| true | `_{PV}.npy` | Phase B 訓練 cache（含 Volume；suffix 同、內容不同） |

> `enable_data_volume=true` 時，Step 2 Layer 1 需要 `_OHLCV.npy`——若尚未產出，先執行一次 `enable_data_process=false --data.enable_data_volume true` 的 process2npy（見 `data_program.md` Step 2）。
> **不要在訓練命令裡帶 data 探索參數**。Phase B 範本見 `data_program.md` Step 4/5。

## 結果記錄（data_{PV}_results.tsv）

固定欄位見 [_common.md §0.2](../_common.md)；本 playbook 可變欄位（v3 才會用到 hlc3 欄）：

```
trial | project_name | sharpe | sortino | cagr | max_dd | win_rate | total_trades | \
  processor_version | normalize_method | clip_strategy | long_window_rank | \
  enable_data_volume | enable_regime | enable_multi_scale | enable_micro | multi_scale_periods | \
  window_sizes | regime_atr_q | \
  enable_hlc3_indicators | enable_hlc3_statistical | enable_hl_range_returns | \
  decision | report_link
```

> **無 `diagnosis` 欄**——詳細診斷搬至 `reports/data_{PV}_{TRIAL_ID}.md`「完整診斷」段。

## 對齊 RL 設計要領

Data / observation 改動觸發 P-RL-02（observation 必須包含 position / unrealized_pnl / entry_price / holding_duration）。
切換 processor 版本或啟用/關閉特徵組時，報告 Section 3 須驗證上述四欄存在且維度正確。

## 預設探索順序（每 trial 只動 1 個 Δ）

依預期 alpha 由大至小：

1. **clip_strategy**：hard → soft → winsorize → none
2. **normalize_method**：zscore → percentile_rank（跨 regime 穩定）
3. **enable_regime_features**：在已選好 normalize 後加上
4. **enable_multi_scale_returns**：在 regime 後加上
5. **enable_data_volume**：false（基準）→ true（比較 alpha 差距）
6. **enable_microstructure_features**：需 volume=true；在步驟 5 確認 volume 有效後加上
7. **（v3）HLC3 維度**：`enable_hl_range_returns` → `enable_hlc3_indicators` → `enable_hlc3_statistical`，逐一 on/off 比較
8. **multi_scale_return_periods** / **long_window_rank** / **regime_atr_high_quantile**：細調

## Pre-Training Layer 1 Gate

```bash
uv run python tools/feature_diagnostics/run_all.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version {PV} \
  {本次探索的參數}
```

報告位置：`autoresearch/feature_diag/{CONFIG}/feature_diag_report.md`

**通過條件**（任一 fail 即跳過此 trial、回 Step 1 換另一 Δ）：
- mean |IC| (test split, horizon=30) ≥ baseline + 0.005
- regime_split unstable feature 數 ≤ baseline + 5
- info_loss clip_ratio > 5% 的 feature 數 ≤ baseline

## 階段門檻

| 階段 | 3-seed mean Sharpe | 行動 |
|------|-------------------|------|
| 第一 | ≥ 6.0 | 寫 `closure_{PV}_phase1.md`，升級 baseline |
| 第二 | ≥ 20.0 | 寫 `closure_{PV}_phase2.md` |
| 第三 | ≥ 60.0 | 寫 `closure_{PV}_phase3.md`，子專案完成 |

跨階段未達標時迴圈持續；連續 5 trial 無 Keep → 回 Layer 1 重新分析。

## Per-Config 推薦值

| 項目 | btcusdt_1min | tw_stock |
|------|-------------|---------|
| 推薦 `long_window_rank` | 5000（≈3.5 天） | 1000（≈4 年） |
| 推薦 `multi_scale_return_periods` | 1 5 30 240 1440 | 1 5 20 60 |
| `microstructure_features` | 視 volume 結果 | 不建議啟用（1DAY 無 minute 訊號） |
| HLC3 維度（v3） | 全可探索 | `enable_hl_range_returns` 仍有效；hlc3 indicators/statistical 視資料品質 |

## 原則 6 — 特徵觀察力（資料研究特有）

| 觀察 | 推理 | 行動 |
|------|------|------|
| explained_variance 偏低 + entropy 不收斂 | 特徵噪音過多 | 回 Layer 1 砍 IC≈0 的 feature；試 `clip_strategy=soft` |
| train Sharpe 高但 valid 低 | 跨 regime 特徵不穩 | 加 `enable_regime_features=true` |
| valid Sharpe 高但 test 低 | 訓練/測試分布漂移 | 切 `normalize_method=percentile_rank` 並提高 `long_window_rank` |
| （v3）加 HLC3 維度後 IC 未升、欄數暴增 | intrabar 訊息對此資料無增量 alpha | 關閉該 hlc3 flag，回 v2 等價設定 |
| 同一參數連續 3 次 Refine 無改善 | 此維度飽和 | 標記飽和；移到下一維度 |
