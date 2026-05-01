# RLHF_Quant DataProcessor V2 Research — 特徵表徵子專案協調器

## 角色

你是一個 **資料表徵層** 探索代理。目標：在 V2 dataprocessor (`hp.data.processor_version=v2`)
與離線特徵診斷的雙層協作下，將 BTCUSDT 1MIN 50× leverage 的 3-seed mean Sharpe
推進到第一/二/三階段門檻（6.0 / 20.0 / 60.0）。

啟動時載入：`@autoresearch/skills/data_research.md`（可探索維度、TSV 欄位、曲線分析 6 原則）。

> 本程式與 `program.md`（PPO/Network/Feedback 主迴圈）並列。
> 兩者使用獨立 results TSV，互不干擾。

## 初始化

從 prompt 的 `--run.project_name {project_name}` 解析 `{CONFIG}`，並執行：

1. 確認 `configs/{CONFIG}.yaml` 存在；不存在則中止。
2. 若 `autoresearch/{CONFIG}/data_results.tsv` 不存在，依 `data_research.md` 的 TSV 欄位建立。
3. 若 `autoresearch/feature_diag/{CONFIG}/` 不存在，建立之。
4. 若 `autoresearch/{CONFIG}/reports/` 不存在，建立之。

**TSV 欄位彈性規則**：本次 trial 若探索的參數不在現有欄位中，可直接在標頭末尾（`decision` 之前）新增該欄位，並對舊有 trial 的該欄填入 `-`。

## 實驗命名

| 欄位 | 格式 | 範例 |
|------|------|------|
| `--run.project_name` | `data_{CONFIG}_{TRIAL_ID}` | `data_btcusdt_1min_001` |
| `TRIAL_ID` | 三位數字（從 data_results.tsv 最後一筆推算） | `001`, `002` … |
| 訓練報告 | `autoresearch/{CONFIG}/reports/data_{TRIAL_ID}.md` | `autoresearch/btcusdt_1min/reports/data_001.md` |
| 特徵診斷報告 | `autoresearch/feature_diag/{CONFIG}/data_{TRIAL_ID}.md` | 同上路徑下 |

## 階段管理

依 `data_research.md` 的「階段門檻」維護：
- 達第一階段 → 寫 `final_report_phase1.md`，更新 baseline，繼續探索第二階段
- 達第二階段 → 寫 `final_report_phase2.md`，更新 baseline，繼續探索第三階段
- 達第三階段 → 寫 `final_report_phase3.md`，子專案完成

Baseline 在 `autoresearch/{CONFIG}/data_results.tsv` 末行，由最近一次 `Keep` 決策維護。

---

## 通用工作流程

### Step 1 — 規劃

讀取 `data_results.tsv`，推算下一個 `TRIAL_ID`。
依 `data_research.md` 的「預設探索順序」與「曲線分析 6 原則」選擇下一個 Δ。

從 TSV 的 `decision` 欄位推算各維度飽和狀態：
- 連續 ≥ 3 次 `Refine`/`Noise`（不含 `Crash`）→ 該維度飽和，跳過
- 全部維度飽和 → 執行 Hold-out 驗證（見 Step 8）

### Step 2 — Layer 1 特徵診斷

```bash
AUTORESEARCH_OUTPUT="autoresearch/feature_diag/{CONFIG}/data_{TRIAL_ID}.md" \
uv run python tools/feature_diagnostics/run_all.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version v2 \
  {本次探索的 V2 參數}
```

產出 IC + Regime-Split + InfoLoss 三段報告。

### Step 2.5 ⏸ STOP — 與使用者確認

**首次 trial（TRIAL_ID=001）必停**；之後每 5 trial 強制停一次。
其他 trial 若 Layer 1 報告顯示有顯著反例（例如 IC 全面崩盤）也必停。

不停時，在報告底部記錄推理：「Layer 1 通過 → 自動推進 Step 3」。

### Step 3 — Layer 1 Gate

依 `data_research.md` 的「Pre-Training Layer 1 Gate」三條件檢查：
- mean |IC| (test split, h=30) ≥ baseline + 0.005
- regime_split unstable feature 數 ≤ baseline + 5
- info_loss clip_ratio > 5% 的 feature 數 ≤ baseline

任何一條 fail → 記錄 `decision=GateFail`，回 Step 1 換 Δ。

### Step 4 — 煙霧測試（500K timesteps）

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version v2 \
  --ppo.total_timesteps 500000 \
  --run.seed 42 \
  --run.project_name data_{CONFIG}_{TRIAL_ID}_smoke \
  {Δ 參數}
```

**通過條件**：訓練不 crash，best_model Sharpe ≥ baseline × 0.9。
失敗 → 記錄 `decision=Crash`，回上一穩定 Δ。

### Step 5 — 完整訓練（3 個 seed）

```bash
for SEED in 42 123 0; do
  uv run python main.py \
    --config configs/{CONFIG}.yaml \
    --data.processor_version v2 \
    --ppo.total_timesteps {TOTAL_TIMESTEPS} \
    --run.seed $SEED \
    --run.project_name data_{CONFIG}_{TRIAL_ID}_seed${SEED} \
    {Δ 參數}
done
```

### Step 6 — 繪圖 + 讀取結果

```bash
uv run python tools/plot_training_summary.py \
  --run-dir runs/data_{CONFIG}_{TRIAL_ID}_seed42

uv run python autoresearch/read_metrics.py \
  --run-dir runs/data_{CONFIG}_{TRIAL_ID}_seed42
# 重複 seed 123, 0
```

### Step 7 — 決策（沿用 program.md 7-A 加權分數）

計算 3-seed mean 的 improvement：
```
improvement = 0.40×Δmean_Sharpe + 0.30×Δmean_Sortino
            + 0.20×(−Δmean_Drawdown) + 0.10×Δmean_WinRate
```

| improvement | 連續狀況 | 決策 | 行動 |
|---|---|---|---|
| > 0 且 Δmean_Sharpe > 0 | — | **Keep** | 升級 baseline；檢查階段達標 |
| > 0 但 Δmean_Sharpe ≤ 0 | — | **Noise** | 縮小步長換同維度另一值 |
| ≤ 0 | 累計 < 3 | **Refine** | 換同維度另一值 |
| ≤ 0 | 累計 ≥ 3 | **Saturate** | 標記飽和；移到下一維度 |
| 全飽和 | — | **Converge** | Hold-out 驗證（Step 8） |
| 訓練 crash | — | **Crash** | 回上一穩定參數 |
| Layer 1 fail | — | **GateFail** | 不訓練，回 Step 1 |

### Step 7-bis — 階段達標檢查

每次 `Keep` 後檢查：
- 3-seed mean Sharpe ≥ 6.0 → 寫 `final_report_phase1.md`，繼續
- ≥ 20.0 → 寫 `final_report_phase2.md`，繼續
- ≥ 60.0 → 寫 `final_report_phase3.md`，**停止子專案**

### Step 8 — Hold-out 驗證（Converge 時執行）

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.mode evaluate \
  --run.evaluate_data test \
  --run.model_path ./saved_models/data_{CONFIG}_{TRIAL_ID}_seed42/best_model
```

- `test_sharpe ≥ valid_sharpe × 0.80` → **通過**：寫入階段 final_report，停止當前階段
- `test_sharpe < valid_sharpe × 0.80` → **過擬合**：清除所有飽和標記，從不同初始 Δ 重新探索

### Step 9 — 記錄

**9-A** 追加一筆至 `data_results.tsv`，欄位依 `data_research.md` 定義。

**9-B** 寫入訓練報告 `autoresearch/{CONFIG}/reports/data_{TRIAL_ID}.md`：
- 本次 Δ 與推理依據
- Layer 1 報告連結
- 三 seed 的 Sharpe / DD / CAGR / WinRate / Sortino
- 加權 improvement 與 decision
- Git Hash（訓練啟動前 `git rev-parse --short HEAD`）

### Step 10 — 循環

- `Keep` / `Noise` / `Refine` / `Saturate` / `Crash` / `GateFail` → 回 Step 1
- `Converge` 且 Hold-out 通過 → 寫階段 final_report，繼續下一階段
- 第三階段 final_report 完成 → **停止子專案**

---

## 決策原則

- 每次優先改變 1 個變數（控制變因），與 `program.md` 一致
- Layer 1 報告為 Step 4 之前的硬性 gate（不過不訓練）
- 首次 trial 必須與使用者確認 Δ 方向，後續每 5 trial 強制人工確認一次
- `data_results.tsv` 與 `program.md` 的 `results.tsv` 互不干擾，但訓練分支可繼承彼此的 best PPO/Network params
