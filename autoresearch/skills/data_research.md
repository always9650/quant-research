# Skill：DataProcessor V2 特徵研究

> 由 `autoresearch/data_program.md` 呼叫，負責 V2 dataprocessor 的可探索維度與曲線分析規則。

## ⚠️ Scope：僅在 Phase A 使用

本 skill 只在 `data_program.md` 的 **Phase A（Steps 1, 3, 3.5）** 被引用：
- **Step 1**：依「預設探索順序」與「曲線分析 6 原則」選下一個 V2 Δ
- **Step 3**：依「Pre-Training Layer 1 Gate」三條件決定是否進入 cache 轉檔
- **Step 3.5**：把本 trial 的 V2 參數 materialize 到 `Datas/{SYMBOL}_{FREQ}_v2.npy`

**Phase B（Steps 4–10，訓練）不引用本 skill**。訓練命令只透過
`--data.processor_version v2` 引用 cache，PPO/Network/Feedback 參數從
`autoresearch/{CONFIG}*/summary.md` 整合。

> 本 skill 與 `ppo_research.md` / `network_research.md` 並列；各自獨立記錄結果 TSV。

## 固定參數

| 參數 | 值 | 備註 |
|------|----|------|
| `--run.seed` | 42 | 與其他 skill 一致 |
| `--ppo.total_timesteps` | 見 Per-Config（短訓 5e5；正式 3e6 ~ 6e7） | 訓練時固定（Phase B） |
| `--run.enable_earlystop` | true | btcusdt_1min 50× 必要 |
| `--data.processor_version` | **v2** | Phase A 用於選 V2 processor；Phase B 用於選 `_v2.npy` cache |
| `--data.enable_data_process` | Phase A: **true**（Step 3.5）；Phase B: **false**（讀 cache） |
| `--data.enable_data_volume` | Phase A: 本次探索值；Phase B: 與 Step 3.5 一致 | 控制 Volume 欄位進入 env 觀察；`false`=基準（無 Volume 特徵），`true`=啟用後比較 |

> Network/PPO/Feedback 參數來源見 `data_program.md` 的「Phase B 訓練參數來源」段（從 summary.md 整合）。

## 可探索維度

### A. Normalization 策略

| 參數 | 範圍 / 選項 | 備註 |
|------|------------|------|
| `--data.normalize_method` | `zscore`, `minmax`, `tanh`, `percentile_rank` | V2 新增 `percentile_rank`（長視窗 rolling rank，跨 regime 穩定） |
| `--data.clip_strategy` | `hard`, `soft`, `winsorize`, `none` | `hard` = V1 等價；`soft` = `3*tanh(x/3)` 保留排序 |
| `--data.long_window_rank` | 1000, 2500, 5000, 10000 | 僅 `percentile_rank` 用；1MIN 推薦 ≥ 5000 |

### B. 特徵組開關

| 參數 | 範圍 | 備註 |
|------|------|------|
| `--data.enable_regime_features` | true / false | per-window 4 象限 regime 標籤 |
| `--data.enable_multi_scale_returns` | true / false | MS_Return_{1,5,30,240,1440} 有號 log return |
| `--data.enable_data_volume` | false / true | Volume 欄位閘控：`false`=基準（無 Volume 特徵），`true`=啟用 volume_features + microstructure 依賴；先跑 `false` 基準，再跑 `true` 比較差距 |
| `--data.enable_microstructure_features` | true / false | Volume_Burst_Z / OFI_Proxy / Kyle_Lambda；**需 `enable_data_volume=true` 才有效**，否則 V2 processor 略過 |
| `--data.multi_scale_return_periods` | 例如 `1 5 30` 或 `1 5 30 240 1440` | 多選用空白分隔 |

### C. Window 結構

| 參數 | 範圍 | 備註 |
|------|------|------|
| `--data.window_sizes` | 例如 `20 50 100`、`10 30 90`、`5 20 100 500` | 與 Network skill 共用維度，注意：本 skill 改了影響 V1/V2 都會用到 |
| `--data.regime_atr_high_quantile` | 0.55, 0.66, 0.75 | 僅 V2 regime_features 用 |

## Step 3.5 — Cache 轉檔指令範本（V2 參數在這裡 materialize）

```bash
uv run python tools/process2npy.py \
  --config configs/{CONFIG}.yaml \
  --data.enable_data_process true \
  --data.processor_version v2 \
  --data.enable_data_volume {enable_data_volume} \
  {本次其他 V2 參數}
```

**不同參數組合對應的輸出 suffix**：

| `enable_data_process` | `enable_data_volume` | 輸出檔名 | 用途 |
|---|---|---|---|
| false | false | `_raw.npy` | Layer 1 diagnostics 標準輸入（無 Volume 欄位） |
| false | true | `_raw_vol.npy` | Layer 1 diagnostics with Volume（診斷 Volume 相關特徵） |
| true（v2）| false | `_v2.npy` | Phase B 訓練 cache（不含 Volume 特徵） |
| true（v2）| true | `_v2.npy` | Phase B 訓練 cache（含 Volume 特徵，內容不同但 suffix 相同） |

> 注意：`enable_data_volume=true` 時，Step 2 Layer 1 diagnostics 需要 `_raw_vol.npy`——若尚未產出，先執行一次 `enable_data_process=false --data.enable_data_volume true` 的 process2npy（見 `data_program.md` Step 2）。

> **不要在訓練命令裡帶 V2 data 參數**。Phase B 訓練命令範本見 `data_program.md` Step 4/5
> （只用 `--data.processor_version v2` 觸發 cache 載入，PPO/Network/Feedback 從 summary.md 整合）。

## 結果記錄（data_results.tsv）

TSV 欄位順序：
```
trial  project_name  sharpe  drawdown  cagr  win_rate  sortino  \
processor_version  normalize_method  clip_strategy  long_window_rank  \
enable_data_volume  enable_regime  enable_multi_scale  enable_micro  multi_scale_periods  \
window_sizes  regime_atr_q  decision  diagnosis
```

> 所有指標取自 eval Sharpe 最高的訓練步（Best model），由 `read_metrics.py` 讀取。

## 預設探索順序（Per-Trial Δ）

每個 trial 只動 1 個 Δ（控制變因）。建議順序（依預期 alpha 由大至小）：

1. **clip_strategy**：hard → soft → winsorize → none
2. **normalize_method**：zscore → percentile_rank（最關鍵，跨 regime 穩定）
3. **enable_regime_features**：在已選好 normalize 後加上
4. **enable_multi_scale_returns**：在已選好 regime 後加上
5. **enable_data_volume**：false（基準）→ true（啟用 Volume 特徵群，比較 alpha 差距）
6. **enable_microstructure_features**：需 `enable_data_volume=true` 才有意義，在步驟 5 確認 volume 有效後加上
7. **multi_scale_return_periods**：在啟用後再 fine-tune 週期組合
8. **long_window_rank** / **regime_atr_high_quantile**：細調

## Pre-Training Layer 1 Gate

每次訓練 **之前**，先跑 Layer 1 報告：

```bash
uv run python tools/feature_diagnostics/run_all.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version v2 \
  {本次探索的 V2 參數}
```

報告位置：`autoresearch/feature_diag/{CONFIG}/feature_diag_report.md`

**通過條件**（任何一條 fail 即跳過此 trial、回 Step 2 換另一 Δ）：
- mean |IC| (test split, horizon=30) ≥ baseline mean |IC| + 0.005
- regime_split：unstable feature 數量不增加超過 baseline + 5
- info_loss：clip_ratio > 5% 的 feature 數量不增加

## 曲線分析 6 原則

讀取 PNG 時，先**描述**現象，再**推理**調整方向。

**原則 1–5**：沿用 [ppo_research.md](ppo_research.md) 的 5 原則（entropy/clip_fraction、explained_variance、loss、多症狀根源、Sharpe 趨勢）。

**原則 6 — 特徵觀察力（V2 特有）**

| 觀察 | 推理 | 行動 |
|------|------|------|
| explained_variance 偏低 + entropy 不收斂 | 特徵噪音過多 | 回 Layer 1，砍 IC≈0 的 feature；考慮 `clip_strategy=soft` |
| train Sharpe 高但 valid 低 | 跨 regime 特徵不穩 | 回 Layer 2 加 `enable_regime_features=true` |
| valid Sharpe 高但 test 低 | 訓練/測試分布漂移 | 切換 `normalize_method=percentile_rank` 並提高 `long_window_rank` |
| 同一參數連續 3 次 Refine 無改善 | 此維度飽和 | 標記飽和；移到下一維度 |

## 階段門檻（與 plan §Phase 3 對應）

| 階段 | 3-seed mean Sharpe | 行動 |
|------|-------------------|------|
| 第一 | ≥ 6.0 | 寫 `final_report_phase1.md`，升級 baseline |
| 第二 | ≥ 20.0 | 寫 `final_report_phase2.md`，升級 baseline |
| 第三 | ≥ 60.0 | 寫 `final_report_phase3.md`，子專案完成 |

跨階段未達標時迴圈持續；連續 5 trial 無 Keep → 回 Layer 1 重新分析。

## Per-Config 設定

| 項目 | btcusdt_1min | tw_stock |
|------|-------------|---------|
| Config | `configs/btcusdt_1min.yaml` | `configs/tw_stock.yaml` |
| 短訓 timesteps | 5e5 | 5e5 |
| 完整訓練 timesteps | 3e6 ~ 6e7 | 3e6 ~ 6e7 |
| 推薦 long_window_rank | 5000（≈3.5天） | 1000（≈4年） |
| 推薦 multi_scale_return_periods | 1 5 30 240 1440 | 1 5 20 60 |

> tw_stock 1DAY 不含 minute 級訊號，不建議啟用 microstructure_features（即使 Volume 存在，價值低）。
