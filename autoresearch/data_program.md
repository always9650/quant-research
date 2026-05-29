# Autoresearch — DataProcessor 版本研究子專案協調器

## 角色

**資料表徵層**探索代理。在 DataProcessor 與離線特徵診斷的雙層協作下，
將 BTCUSDT 1MIN 50× leverage 的 3-seed mean Sharpe 推進到階段門檻（6.0 / 20.0 / 60.0）。

本協調器**版本無關**：以 `{PV}` 代表本次 campaign 的 processor 版本（`v2` / `v3`，未來可擴充）。
`{PV}` 在 campaign 啟動時固定，**campaign 內不切換版本**——切版本 = 換整套特徵宇宙，屬另一個 campaign。

> 與 `program.md`（PPO/Network/Feedback 主迴圈）並列，使用獨立 results TSV，互不干擾。

## 必讀參考

| 檔案 | 用途 |
|------|------|
| [_common.md](./_common.md) | 共用決策原則、監控迴圈、加權公式、Per-Config |
| [baseline.md](./baseline.md) | **Phase B 訓練參數來源**：冠軍 PPO/Network/Feedback、飽和軸、Lesson 索引 |
| [databackground.md](./databackground.md) | 切分契約；Layer 1 IC 計算 split 與 Phase B `total_timesteps` 預算 |
| [research_tree_example.md](./research_tree_example.md) | Decision Graph 格式（與主迴圈共用格式但獨立檔案） |

- Layer 1 IC 的 split 與 databackground.md 一致；診斷異常時先確認尺寸
- 規劃下一個 Δ 前必掃 `data_{PV}_research_tree.md` 廢棄分支與 Lesson 索引

---

## ⚠️ Phase A / Phase B 解耦原則（最重要）

```
┌── Phase A：資料層 ─────────────────────────────────┐
│  唯一引用 playbook/data_research.md                │
│  {PV} 探索參數（clip / normalize / regime / hlc3） │
│  在此決定，並於 Step 3.5 透過 process2npy.py       │
│  寫入 _{PV}.npy cache。                            │
│  Steps: 1, 2, 2.5, 3, 3.5                         │
└────────────────────────────────────────────────────┘
┌── Phase B：訓練層 ─────────────────────────────────┐
│  data_research.md 完全不引用。                     │
│  訓練命令只透過 --data.processor_version {PV}      │
│  引用 Step 3.5 的 cache，不帶任何 data 探索參數。 │
│  PPO/Network/Feedback 從 baseline.md「§A 冠軍     │
│  參數」對應 config 區段整合。                      │
│  Steps: 4, 5, 6, 7, 7-bis, 8, 9, 10              │
└────────────────────────────────────────────────────┘
```

**為什麼必須解耦**：`configs/btcusdt_1min.yaml` 設 `enable_data_process: false`，env runtime 不跑 `data_processor.process()`（見 `single_target_env.py:48-54`）。data 探索參數只在 Step 3.5（process2npy）那一刻生效；訓練命令若帶探索參數會：(a) 噪音 (b) 將來 yaml 改回 true 時悄悄改變行為。

---

## 初始化

從 prompt 解析 `{CONFIG}` 與 `{PV}`：

1. 確認 `configs/{CONFIG}.yaml` 存在
2. 從 prompt 的 `--data.processor_version` 解析 `{PV}`（`v2` / `v3`）；未指定則中止並要求補上——整個 campaign 版本固定
3. 建立 `autoresearch/{CONFIG}/data_{PV}_results.tsv`（依 `data_research.md` 欄位）
4. 建立 `autoresearch/feature_diag/{CONFIG}/` 與 `autoresearch/{CONFIG}/reports/`
5. 建立 `autoresearch/{CONFIG}/data_{PV}_research_tree.md`（每版本一棵獨立樹，與主迴圈的 `research_tree.md` 分離）

## 實驗命名

| 欄位 | 格式 | 範例（PV=v3） |
|------|------|---------------|
| `--run.project_name` | `data_{PV}_{CONFIG}_{TRIAL_ID}` | `data_v3_btcusdt_1min_001` |
| `TRIAL_ID` | 三位數字 | `001`, `002` … |
| 訓練報告 | `autoresearch/{CONFIG}/reports/data_{PV}_{TRIAL_ID}.md` | |
| 特徵診斷報告 | `autoresearch/feature_diag/{CONFIG}/data_{PV}_{TRIAL_ID}.md` | |
| 結果 TSV | `autoresearch/{CONFIG}/data_{PV}_results.tsv` | |
| Research Tree | `autoresearch/{CONFIG}/data_{PV}_research_tree.md` | |

> v2 與 v3 campaign 各自獨立 TSV / tree / baseline / Lesson——互不干擾。

## 階段管理

依 `data_research.md` 階段門檻：第一（≥6）/ 第二（≥20）/ 第三（≥60）達標時寫對應 `closure_{PV}_phase{N}.md`，升級 baseline、繼續或停止子專案。

Baseline 在 `data_{PV}_results.tsv` 末行，由最近一次 `Keep` 維護。

---

## ═══ Phase A：資料層 ═══

### Step 1 — 規劃（引用 [data_research.md](./playbook/data_research.md)）

讀 `data_{PV}_results.tsv` 推算 TRIAL_ID。讀 `data_{PV}_research_tree.md`：列 ⌛/⏸、掃 ✗ 與 Lesson 索引、Tree 上記 Phase A→Phase B 因果鏈。

讀 `databackground.md` 確認 Phase B `total_timesteps` 對 train 的 epoch 數合理。

依 playbook「預設探索順序」與「原則 6」選下一個 Δ（`{PV}` 對應的可探索維度見 playbook）。從 TSV `decision` 推算各維度飽和狀態（≥ 3 次 Refine/Noise → 飽和；全飽和 → Hold-out 驗證見 Step 8）。

### Step 2 — Layer 1 特徵診斷

若本次探索 `enable_data_volume=true`，先確認 `_OHLCV.npy` 存在；若無，先產出：
```bash
uv run python tools/process2npy.py \
  --config configs/{CONFIG}.yaml \
  --data.enable_data_process false \
  --data.enable_data_volume true
```

```bash
AUTORESEARCH_OUTPUT="autoresearch/feature_diag/{CONFIG}/data_{PV}_{TRIAL_ID}.md" \
uv run python tools/feature_diagnostics/run_all.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version {PV} \
  --data.enable_data_volume {enable_data_volume} \
  {本次其他探索參數}
```

> 內部以 `force_raw=True` 載入 raw npy：volume=false → `_raw.npy`；volume=true → `_OHLCV.npy`。

### Step 2.5 ⏸ STOP — 與使用者確認

**首次 trial（TRIAL_ID=001）必停**；之後每 5 trial 強制停一次。
Layer 1 報告顯示顯著反例（IC 全面崩盤等）亦必停。
不停時於報告底部記錄推理：「Layer 1 通過 → 自動推進 Step 3」。

### Step 3 — Layer 1 Gate

依 playbook 三條件檢查（IC mean、regime unstable、info_loss clip_ratio）。任何一條 fail → `decision=GateFail`，回 Step 1 換 Δ。

### Step 3.5 — 資料快取轉檔（探索參數在此 materialize）

通過 Step 3 後，將 raw npy 透過 `{PV}` processor 跑一次，cache 到 `Datas/{SYMBOL}_{FREQ}_{PV}.npy`（每 trial 覆蓋）：

```bash
uv run python tools/process2npy.py \
  --config configs/{CONFIG}.yaml \
  --data.enable_data_process true \
  --data.processor_version {PV} \
  --data.enable_data_volume {enable_data_volume} \
  {本次其他探索參數}
```

產出 `_{PV}.npy` + per-file `_{PV}.txt` 欄位清單。

> **這是 Phase A → Phase B 的唯一契約**：cache materialize 後，Phase B 命令不再帶 data 探索參數。

---

## ═══ Phase B：訓練層 ═══

### Phase B 訓練參數來源

`data_research.md` 在 Phase B **不參與**。PPO/Network/Feedback 從 [baseline.md](./baseline.md)
對應 config 的「§A 冠軍參數」整合（baseline.md 為唯一事實來源，已彙整全部歷史 campaign）：

**整合原則**：
1. 讀 baseline.md 對應 config「§A 冠軍參數」各維度冠軍值作為 Phase B 訓練起點
2. 注意「在 yaml？」欄——標「須補」者必須在訓練命令補上 CLI flag（baseline.md 附「冠軍 CLI」可直接複製）
3. 「信心」欄為低的維度（如未在當前 reward regime 重搜者）可列為候選微調，非定錨
4. agent 自行推理整合，非機械式合併
5. baseline.md「待解 / 開放問題」與本次 trial 方向相關時，考慮訓練命令小幅補強

### Step 4 — 煙霧測試（500K timesteps、1 個 seed）

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version {PV} \        # cache 選擇器
  --data.enable_data_process false \     # 確認 env 不重跑 process
  --run.seed 42 \
  --ppo.total_timesteps 500000 \
  --run.enable_earlystop true \
  --run.earlystop_warmup_rate {earlystop_warmup_rate} \
  --run.project_name data_{PV}_{CONFIG}_{TRIAL_ID}_smoke \
  {從 baseline.md §A 整合而得的 PPO/Network/Feedback 冠軍值}
```

監控迴圈見 [_common.md §4](./_common.md)；EarlyKill → `decision=Crash` + `diagnosis=EarlyKill: <reasons>`。

**通過條件（三指標聯合 gate，避免 L-D09 Sharpe 虛高）**：訓練不 crash，且滿足：
- `best_model Sharpe ≥ baseline_Sharpe × 0.9`，**且**
- `best_model CAGR ≥ baseline_CAGR − 0.2`（絕對差不超過 20pp），**且**
- `best_model Win Rate ≥ baseline_WinRate − 0.05`

任一不通過 → 回上一穩定 cache（重跑 Step 3.5 用上一組參數覆蓋）。
> 在 BTC 1MIN 等已知 CAGR ≤ 0 的 config，僅 Sharpe gate 容易誤過——必加 CAGR/WinRate。

### Step 5 — 完整訓練（3 個 seed）

```bash
for SEED in 42 123 0; do
  uv run python main.py \
    --config configs/{CONFIG}.yaml \
    --data.processor_version {PV} \
    --data.enable_data_process false \
    --run.seed $SEED \
    --ppo.total_timesteps {TOTAL_TIMESTEPS} \
    --run.enable_earlystop true \
    --run.earlystop_warmup_rate {earlystop_warmup_rate} \
    --run.project_name data_{PV}_{CONFIG}_{TRIAL_ID}_seed${SEED} \
    {從 baseline.md §A 整合而得的冠軍參數}
done
```

> 每 seed 啟用監控。任一 seed EarlyKill → 該 seed 不納入 3-seed mean（記 `seed_X_earlykill=true`）；≥ 2 seed EarlyKill → 整體 `decision=Crash` 並跳過 Step 7-bis。

### Step 6 — 繪圖 + 讀取結果 + 對 baseline 比較

```bash
uv run python tools/plot_training_summary.py --run-dir runs/data_{PV}_{CONFIG}_{TRIAL_ID}_seed42
uv run python autoresearch/read_metrics.py --run-dir runs/data_{PV}_{CONFIG}_{TRIAL_ID}_seed42
# 重複 seed 123, 0
```

對 baseline 用 `compare_runs.py`（每個 seed 各跑一次，三組 markdown 表合併進報告）：

```bash
for SEED in 42 123 0; do
  uv run python tools/compare_runs.py \
    --baseline runs/{baseline_PROJECT}_seed${SEED}/Training_X \
    --candidate runs/data_{PV}_{CONFIG}_{TRIAL_ID}_seed${SEED}/Training_Y \
    --noise-floor {σ_seed_baseline}
done
```

三 seed 各自輸出 improvement，Step 7 再對 improvement 取 **median + std**。

### Step 7 — 決策（沿用 [_common.md §5](./_common.md) 加權公式）

計算 3-seed **median + std** improvement（median 對 outlier seed robust；mean 易被單個 EarlyKill seed 拉偏），記錄於 TSV 兩欄。套用決策分支：以 median 套 noise floor、std 作為下次 trial 的 σ_seed_baseline 估計來源。額外子類別：

| 決策 | 觸發 | 行動 |
|------|------|------|
| `Crash` | 訓練 crash | 重跑 Step 3.5 回上一穩定 cache |
| `GateFail` | Step 3 fail | 不訓練，回 Step 1 |

### Step 7-bis — 階段達標檢查

每次 `Keep` 後檢查門檻（見 playbook）：≥ 6.0 / 20.0 / 60.0 → 寫對應 `closure_{PV}_phase{N}.md`，繼續或停止子專案。
（取代舊版 `final_report_*.md` 命名——統一走 closure 模型，見 [_common.md §0.1](./_common.md)。）

### Step 8 — Hold-out 驗證（Converge 時執行）

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version {PV} \
  --data.enable_data_process false \
  --run.mode evaluate \
  --run.evaluate_data test \
  --run.model_path ./saved_models/data_{PV}_{CONFIG}_{TRIAL_ID}_seed42/best_model
```

通過 / 過擬合判定見 [_common.md §7](./_common.md)。

### Step 9 — 記錄

**9-A** 追加 `data_{PV}_results.tsv`，欄位依 [_common.md §0.2](./_common.md) + playbook 可變欄。**無 `diagnosis` 欄**。

**9-B** 寫訓練報告 `autoresearch/{CONFIG}/reports/data_{PV}_{TRIAL_ID}.md`：
- 本次 Δ 與推理依據
- Layer 1 報告連結
- Phase B 訓練命令（含整合自 baseline.md §A 的參數，便於追溯）
- 三 seed 的 Sharpe / DD / CAGR / WinRate / Sortino
- 加權 improvement 與 decision
- Git Hash

**9-C** 更新 `data_{PV}_research_tree.md`（壓縮格式，依 [research_tree_example.md](./research_tree_example.md)）：
- 新節點掛在引發本次 Δ 的 parent 下；記觸發來源（Layer 1 異常 / 上一節點 / baseline.md §A 整合）
- Step 7 後填回 Status：`Keep`→✓；`Crash`/`GateFail`→✗ + **廢棄理由**
- `GateFail` 屬高價值教訓（不訓練即排除），務必提煉為 Lesson
- 階段達標時於分支末端標 `✓ Phase N 達標`，下階段從新根節點延伸

**9-D** 同步 [baseline.md](./baseline.md)（**Keep 同輪即更新，不可遞延**）：`Keep` 級突破 → 更新對應 config「§A 冠軍參數」的 Data 維度與來源；軸飽和 → 更新「§B 飽和軸」；`GateFail`／任何廢棄分支 → **強制**提煉 Lesson 加入「§C Lesson 索引」（GateFail 是不訓練即排除的高價值教訓，必須留檔）。

### Step 10 — 循環

- 各決策 → 回 Step 1
- Converge 且 Hold-out 通過 → 寫階段 closure，commit `docs(closure): data_{PV} phase{N}`，繼續下一階段
- 第三階段 closure 完成 → **停止子專案**，依 [_common.md §12.3](./_common.md) merge exp/* 回 autoresearch

---

## 子專案決策原則

- 與 [_common.md §1.1](./_common.md) 相同：每次只動 1 個變數
- `{PV}` campaign 啟動時固定，campaign 內不切換版本
- Layer 1 報告為 Step 3 硬性 gate（不過不訓練）
- Step 3.5 是 Phase A→B 唯一契約：cache materialize 後 Phase B 不再帶探索參數
- 首次 trial + 每 5 trial 強制人工確認
- `data_{PV}_results.tsv` 與 `program.md` 的 `results.tsv`、其他版本的 TSV 互不干擾
- Phase B 參數來自 [baseline.md](./baseline.md)「§A 冠軍參數」整合（agent 自主推理，非機械式拉取）
