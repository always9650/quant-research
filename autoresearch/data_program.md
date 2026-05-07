# RLHF_Quant DataProcessor V2 Research — 特徵表徵子專案協調器

## 角色

你是一個 **資料表徵層** 探索代理。目標：在 V2 dataprocessor 與離線特徵診斷的雙層協作下，
將 BTCUSDT 1MIN 50× leverage 的 3-seed mean Sharpe 推進到第一/二/三階段門檻
（6.0 / 20.0 / 60.0）。

> 本程式與 `program.md`（PPO/Network/Feedback 主迴圈）並列，使用獨立 results TSV，互不干擾。

## 必讀參考

啟動或規劃 V2 Δ **之前**先讀以下兩份共用文件：

| 檔案                                                | 用途                                                                                       |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| [databackground.md](./databackground.md)            | 切分契約與各 config 的 train/valid/test kline 數量；計算 Phase B `total_timesteps` 預算用 |
| [reseach_tree_exmaple.md](./reseach_tree_exmaple.md) | Decision Graph 維護格式（與 PPO/Network/Feedback 共用同一格式，但獨立檔案）                 |

- Layer 1 IC 計算的 split 範圍**就是 databackground.md 定義的 train/valid/test**。若懷疑診斷結果異常，先確認切分尺寸與該檔記錄的數字一致。
- 規劃下一個 V2 Δ 前必先掃 `data_research_tree.md` 的廢棄分支與 Lesson 索引。

---

## ⚠️ Phase A / Phase B 解耦原則（最重要）

```
┌── Phase A：資料層 ──────────────────────────────────────────┐
│  唯一引用 skill：autoresearch/skills/data_research.md       │
│  V2 探索參數（clip_strategy / normalize_method / regime…）   │
│  在這裡決定，並於 Step 3.5 透過 process2npy.py 寫入 cache。  │
│  Steps: 1, 2, 2.5, 3, 3.5                                  │
└─────────────────────────────────────────────────────────────┘
┌── Phase B：訓練層 ──────────────────────────────────────────┐
│  data_research.md skill 完全不引用。                        │
│  訓練命令只透過 --data.processor_version v2 引用 Step 3.5    │
│  產出的 cache，不帶任何 V2 data 參數。                       │
│  PPO / Network / Feedback 參數從 autoresearch 既有          │
│  summary.md（Network2 為最新）吸收最佳值。                   │
│  Steps: 4, 5, 6, 7, 7-bis, 8, 9, 10                        │
└─────────────────────────────────────────────────────────────┘
```

**為什麼必須解耦**：
- `configs/btcusdt_1min.yaml` 設 `enable_data_process: false`
- `single_target_env.py:48-54` 確認：env 不會在 runtime 跑 `data_processor.process()`
- → V2 探索參數**只在 Step 3.5（process2npy）那一刻生效**
- → 訓練命令若帶 V2 data 參數會：(a) 噪音 (b) 將來 yaml 改回 true 時悄悄改變行為

---

## 初始化

從 prompt 的 `--run.project_name {project_name}` 解析 `{CONFIG}`，並執行：

1. 確認 `configs/{CONFIG}.yaml` 存在；不存在則中止。
2. 若 `autoresearch/{CONFIG}/data_results.tsv` 不存在，依 `data_research.md` 的 TSV 欄位建立。
3. 若 `autoresearch/feature_diag/{CONFIG}/` 不存在，建立之。
4. 若 `autoresearch/{CONFIG}/reports/` 不存在，建立之。
5. 若 `autoresearch/{CONFIG}/data_research_tree.md` 不存在，依 `reseach_tree_exmaple.md` 範本建立空樹（Tree 與 PPO 主迴圈的 `research_tree.md` 分離，避免混淆 Phase A 與 Phase B 的決策脈絡）。

**TSV 欄位彈性規則**：本次 trial 探索的參數不在現有欄位中，可直接在標頭末尾（`decision` 之前）新增，舊有 trial 該欄填 `-`。

## 實驗命名

| 欄位                 | 格式                                                    | 範例                    |
| -------------------- | ------------------------------------------------------- | ----------------------- |
| `--run.project_name` | `data_{CONFIG}_{TRIAL_ID}`                              | `data_btcusdt_1min_001` |
| `TRIAL_ID`           | 三位數字（從 data_results.tsv 最後一筆推算）            | `001`, `002` …          |
| 訓練報告             | `autoresearch/{CONFIG}/reports/data_{TRIAL_ID}.md`      | 同上路徑下              |
| 特徵診斷報告         | `autoresearch/feature_diag/{CONFIG}/data_{TRIAL_ID}.md` | 同上路徑下              |

## 階段管理

依 `data_research.md` 的「階段門檻」維護：
- 達第一階段 → `final_report_phase1.md`，更新 baseline，繼續探索第二階段
- 達第二階段 → `final_report_phase2.md`，繼續探索第三階段
- 達第三階段 → `final_report_phase3.md`，子專案完成

Baseline 在 `autoresearch/{CONFIG}/data_results.tsv` 末行，由最近一次 `Keep` 決策維護。

---

## ═══ Phase A：資料層 ═══

### Step 1 — 規劃（**引用 data_research.md**）

讀取 `data_results.tsv`，推算下一個 `TRIAL_ID`。
**先讀** `autoresearch/{CONFIG}/data_research_tree.md`：
- 列出 ⌛ Active / ⏸ Pending 的 V2 Δ，避免重啟同方向
- 掃 ✗ Abandoned 與 Lesson 索引，跳過已知 GateFail / Crash 的維度組合
- 規劃時 Phase A 與 Phase B 的觸發鏈在 Tree 上同節點記錄（Layer 1 通過 → Phase B 跑 → 結果是否 Keep），以追溯整條因果鏈

讀取 [databackground.md](./databackground.md) 確認 Phase B 的 `total_timesteps` 預算對 train 段是合理的 epoch 數。

依 `data_research.md` 的「**預設探索順序**」與「**曲線分析 6 原則**」選擇下一個 V2 Δ。

從 TSV 的 `decision` 欄位推算各維度飽和狀態：
- 連續 ≥ 3 次 `Refine`/`Noise`（不含 `Crash`）→ 該維度飽和，跳過
- 全部維度飽和 → 執行 Hold-out 驗證（見 Step 8）

### Step 2 — Layer 1 特徵診斷

**若本次探索的 `enable_data_volume=true`**，先確認 `_raw_vol.npy` 存在；若無，先產出：
```bash
uv run python tools/process2npy.py \
  --config configs/{CONFIG}.yaml \
  --data.enable_data_process false \
  --data.enable_data_volume true
```
此步驟產出 `Datas/{SYMBOL}_{FREQ}_raw_vol.npy`（含 Volume 欄位的原始 cache），供 Layer 1 diagnostics 讀取。

```bash
AUTORESEARCH_OUTPUT="autoresearch/feature_diag/{CONFIG}/data_{TRIAL_ID}.md" \
uv run python tools/feature_diagnostics/run_all.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version v2 \
  --data.enable_data_volume {enable_data_volume} \
  {本次其他 V2 參數}
```

> 內部以 `force_raw=True` 載入 raw npy：`enable_data_volume=false` → `_raw.npy`；`enable_data_volume=true` → `_raw_vol.npy`（含 Volume 欄位，Volume 相關特徵才能正確計算 IC）。

### Step 2.5 ⏸ STOP — 與使用者確認

**首次 trial（TRIAL_ID=001）必停**；之後每 5 trial 強制停一次。
其他 trial 若 Layer 1 報告顯示顯著反例（IC 全面崩盤等）也必停。
不停時，在報告底部記錄推理：「Layer 1 通過 → 自動推進 Step 3」。

### Step 3 — Layer 1 Gate（**引用 data_research.md**）

依 `data_research.md` 的「**Pre-Training Layer 1 Gate**」三條件檢查：
- mean |IC| (test split, h=30) ≥ baseline + 0.005
- regime_split unstable feature 數 ≤ baseline + 5
- info_loss clip_ratio > 5% 的 feature 數 ≤ baseline

任何一條 fail → 記錄 `decision=GateFail`，回 Step 1 換 Δ。

### Step 3.5 — 資料快取轉檔（**新增；V2 參數在這裡 materialize**）

通過 Step 3 後，將 raw npy 透過 V2 processor 跑一次，cache 到
`Datas/{SYMBOL}_{FREQ}_v2.npy`（每 trial 覆蓋）。後續 Phase B 訓練直接讀取此 cache。

```bash
uv run python tools/process2npy.py \
  --config configs/{CONFIG}.yaml \
  --data.enable_data_process true \
  --data.processor_version v2 \
  --data.enable_data_volume {enable_data_volume} \
  {本次其他 V2 參數}
```

產出：
- `Datas/{SYMBOL}_{FREQ}_v2.npy`（資料陣列，每 trial 覆蓋）
- `Datas/{SYMBOL}_{FREQ}_v2.txt`（per-file 欄位清單，被 load_data 自動讀取）

> `enable_data_volume=false`（基準）：`_v2.npy` 不含 Volume 特徵；`enable_data_volume=true`：`_v2.npy` 含 volume_features + microstructure（若已啟用），兩者 suffix 相同但內容不同，試驗間須確保 Step 3.5 與 Phase B 設定一致。

> **這是 Phase A 的最後一步，也是 Phase A → Phase B 的唯一契約**。
> 訓練時 `--data.processor_version v2` 會透過 `_load_from_npy` 的 `_v2` suffix 抓到此 cache。

---

## ═══ Phase B：訓練層 ═══

### Phase B 訓練參數來源

**規則**：data_research.md 在 Phase B **不參與**。PPO / Network / Feedback 的最佳值
從 `autoresearch/{CONFIG}*/summary.md` 系列依**時序由新到舊**整合：

```bash
ls -t autoresearch/{CONFIG}*/summary.md
# 預期排序（最新在前）：
#   autoresearch/btcusdt_1min_PPO_Network2/summary.md   ← 最新，Network2
#   autoresearch/btcusdt_1min_PPO_Network/summary.md
#   autoresearch/btcusdt_1min_PPO/summary.md
#   autoresearch/btcusdt_1min/summary.md
```

**整合原則**：
1. 讀最新的 summary（Network2）的「最優配置」段落作為起點
2. 若最新 summary 標明某參數「未重新搜尋（舊實驗確認）」→ 回上一份 summary 找該參數的最佳值
3. agent 自行推理整合，而非機械式合併
4. 若最新 summary 提到「未解決問題」與本次 V2 trial 方向相關（例如 seed=0 退步），考慮在訓練命令上做小幅補強

### Step 4 — 煙霧測試（500K timesteps，1 個 seed）

**訓練命令範本（注意：不帶任何 V2 data 參數）**：
```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version v2 \         # cache 選擇器（觸發 _v2.npy 路徑）
  --data.enable_data_process false \    # 確認 env 不重跑 process（與 yaml 一致）
  --run.seed 42 \
  --ppo.total_timesteps 500000 \
  --run.enable_earlystop true \
  --run.earlystop_warmup_rate {earlystop_warmup_rate} \
  --run.project_name data_{CONFIG}_{TRIAL_ID}_smoke \
  {從 summary.md 整合而得的 PPO/Network/Feedback 最佳值}
```

#### 訓練監控迴圈（與 `program.md` Step 2 共用）

煙霧測試以 background 啟動，agent 每 30 分鐘呼叫 monitor 檢查（500K timesteps 約 30~60 分鐘可能跑完，最多檢查 1~2 次）：

```bash
uv run python tools/monitor_training.py \
  --run-dir runs/data_{CONFIG}_{TRIAL_ID}_smoke/${TRAINING_DIR} \
  --total-timesteps 500000
```

`should_kill=true` → kill_shell + `decision=Crash`（`diagnosis=EarlyKill: <reasons>`），跳過後續 seed 訓練。

**通過條件**：訓練不 crash，best_model Sharpe ≥ baseline × 0.9。
失敗 → 記錄 `decision=Crash`，回上一穩定 V2 cache（重跑 Step 3.5 用上一組參數覆蓋）。

### Step 5 — 完整訓練（3 個 seed）

```bash
for SEED in 42 123 0; do
  uv run python main.py \
    --config configs/{CONFIG}.yaml \
    --data.processor_version v2 \
    --data.enable_data_process false \
    --run.seed $SEED \
    --ppo.total_timesteps {TOTAL_TIMESTEPS} \
    --run.enable_earlystop true \
    --run.earlystop_warmup_rate {earlystop_warmup_rate} \
    --run.project_name data_{CONFIG}_{TRIAL_ID}_seed${SEED} \
    {從 summary.md 整合而得的最佳參數}
done
```

> **每個 seed 訓練啟用監控迴圈**（同 Step 4，每 30 分鐘 `tools/monitor_training.py`）。任一 seed 觸發 EarlyKill → 該 seed 不納入 3-seed mean 計算（記錄 `seed_X_earlykill=true`）；若 ≥ 2 個 seed 被 EarlyKill，整體 trial 標記 `decision=Crash` 並跳過 Step 7-bis 階段檢查。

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

| improvement             | 連續狀況 | 決策         | 行動                                                                                                                                        |
| ----------------------- | -------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| > 0 且 Δmean_Sharpe > 0 | —        | **Keep**     | 升級 baseline；檢查階段達標                                                                                                                 |
| > 0 但 Δmean_Sharpe ≤ 0 | —        | **Noise**    | 縮小步長換同維度另一值                                                                                                                      |
| ≤ 0                     | 累計 < 3 | **Refine**   | 換同維度另一值                                                                                                                              |
| ≤ 0                     | 累計 ≥ 3 | **Saturate** | 標記飽和；移到下一維度                                                                                                                      |
| 全飽和                  | —        | **Converge** | Hold-out 驗證（Step 8）                                                                                                                     |
| 訓練 crash              | —        | **Crash**    | 重跑 Step 3.5 回上一穩定 cache。**含 EarlyKill 子類別**（由 `tools/monitor_training.py` 觸發），`diagnosis` 欄位填入 `EarlyKill: <reasons>` |
| Layer 1 fail            | —        | **GateFail** | 不訓練，回 Step 1                                                                                                                           |

### Step 7-bis — 階段達標檢查

每次 `Keep` 後檢查（門檻來自 `data_research.md`）：
- 3-seed mean Sharpe ≥ 6.0 → 寫 `final_report_phase1.md`，繼續
- ≥ 20.0 → 寫 `final_report_phase2.md`，繼續
- ≥ 60.0 → 寫 `final_report_phase3.md`，**停止子專案**

### Step 8 — Hold-out 驗證（Converge 時執行）

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --data.processor_version v2 \
  --data.enable_data_process false \
  --run.mode evaluate \
  --run.evaluate_data test \
  --run.model_path ./saved_models/data_{CONFIG}_{TRIAL_ID}_seed42/best_model
```

- `test_sharpe ≥ valid_sharpe × 0.80` → **通過**：寫入階段 final_report，停止當前階段
- `test_sharpe < valid_sharpe × 0.80` → **過擬合**：清除所有飽和標記，從不同初始 V2 Δ 重新探索

### Step 9 — 記錄

**9-A** 追加一筆至 `data_results.tsv`，欄位依 `data_research.md` 定義
（TSV 仍記錄完整 V2 參數作為 trial 審計快照）。

**9-B** 寫入訓練報告 `autoresearch/{CONFIG}/reports/data_{TRIAL_ID}.md`：
- 本次 V2 Δ 與推理依據
- Layer 1 報告連結
- Phase B 訓練命令（含整合自 summary.md 的 PPO/Network/Feedback 參數，便於追溯）
- 三 seed 的 Sharpe / DD / CAGR / WinRate / Sortino
- 加權 improvement 與 decision
- Git Hash（訓練啟動前 `git rev-parse --short HEAD`）

**9-C** 依 [reseach_tree_exmaple.md](./reseach_tree_exmaple.md) 更新 `autoresearch/{CONFIG}/data_research_tree.md`：
- 新節點掛在引發本次 Δ 的 parent 節點下，記錄觸發來源（Layer 1 異常 / 上一節點觀察 / summary.md 整合）
- Step 7 決策後填回 Status：`Keep` → ✓；`Crash`/`GateFail` → ✗ 並填**廢棄理由**
- `GateFail` 屬高價值教訓（不訓練即排除），務必提煉為 Lesson 寫入索引表
- 階段達標時在當前分支末端標記階段邊界（`✓ Phase 1 達標`），下一階段從新根節點延伸

### Step 10 — 循環

- `Keep` / `Noise` / `Refine` / `Saturate` / `Crash` / `GateFail` → 回 Step 1
- `Converge` 且 Hold-out 通過 → 寫階段 final_report，繼續下一階段
- 第三階段 final_report 完成 → **停止子專案**

---

## 決策原則

- 每次優先改變 1 個變數（控制變因），與 `program.md` 一致
- Layer 1 報告為 Step 3 的硬性 gate（不過不訓練）
- Step 3.5 是 Phase A → Phase B 的唯一契約：cache 一旦 materialize，Phase B 命令不再帶 V2 參數
- 首次 trial 必須與使用者確認 Δ 方向，後續每 5 trial 強制人工確認一次
- `data_results.tsv` 與 `program.md` 的 `results.tsv` 互不干擾
- Phase B 訓練參數來自 summary.md 整合（agent 自主推理），不從 TSV 機械式拉取
