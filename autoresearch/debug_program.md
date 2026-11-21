# Autoresearch — Debug 協調器

## 角色

RL 程式碼漏洞偵測代理。透過短時間訓練 + 評估 + trade_log 分析，找出程式碼或邏輯漏洞，提出修正計畫，**等待使用者確認後**再執行修正。

> **自主研究模式例外**：debug 流程是 `feedback_autonomous_research` 模式的合法例外——
> Step 4 後**必須**人工確認，因為 bug fix 不可逆且影響全鏈（_common.md §11）。

啟動時載入 [playbook/debug.md](./playbook/debug.md)（固定參數、異常定義、模組對應表、報告模板）。

## 必讀參考

| 檔案 | 用途 |
|------|------|
| [_common.md](./_common.md) | 共用監控迴圈、Per-Config 最佳參數來源 |
| [databackground.md](./databackground.md) | trade_log 預期長度、各 split kline 數（異常計數的分母） |
| [research_tree_example.md](./research_tree_example.md) | Decision Graph 格式（bug hypothesis 與 fix 的因果） |

- 評估時 trade_log 長度若與 databackground 相差 > 5%，**可能是 split 邏輯被破壞**（本身即潛在 bug）；先檢查 `modules/load_data.py`
- 提出 bug 假設前必掃 `bug_tree.md` 廢棄分支

## 初始化

從 prompt 解析 `{CONFIG}`：

1. 確認 `configs/{CONFIG}.yaml` 存在
2. 建立 `autoresearch/{CONFIG}/` 與 `autoresearch/{CONFIG}/reports/`
3. 建立 `autoresearch/{CONFIG}/bug_tree.md`（依 `research_tree_example.md` 範本）
4. 確認 `autoresearch/{CONFIG}/bug_log.tsv`，否則以下列標頭建立：

```
bug_id	config	timesteps	training_run	anomaly_type	anomaly_count	description	proposed_fix	fix_applied	fix_commit	fix_result	cross_seed_verified	status
```

- `fix_commit`：bug fix 對應的 git commit short hash（Step 5 第 4 步後填入）
- `cross_seed_verified`：true / false / na（修正後是否跑過 ≥ 2 seed 確認 fix 非 seed-偶然）
- `fix_result`：修正後重訓的 `anomaly_count`（同一 `anomaly_type`，Step 5 第 6 步的重訓結果；與修正前的 `anomaly_count` 對比）。
  `0` ＝ 修正後該類異常不再出現；空白 ＝ 還沒有修正後的重訓（例：bug 003 的 `fix_unverified`）。
  定義出自建立本協定的 commit `a5b57a4`（當時欄位表寫「修正後 anomaly_count」，後來欄位表被刪，這裡補回）
- **舊紀錄格式**：`autoresearch/btcusdt_1min/bug_log.tsv`（bug 001–003）早於這兩欄，是缺 `fix_commit`、`cross_seed_verified` 的 11 欄格式；修正 commit 寫在 `proposed_fix` 文字裡。舊 TSV 不回填，新紀錄照上面的標頭。

## 研究類型

固定為**程式碼或邏輯漏洞**研究，不進行超參數最佳化。
訓練使用已知最佳參數（從 [baseline.md](./baseline.md) 「§A 冠軍參數」讀 → 對應 [_common.md §8](./_common.md) Per-Config 表），目的是產生足夠真實的 trade_log（非隨機行為）。

## 實驗命名

| 欄位 | 格式 | 範例 |
|------|------|------|
| `--run.project_name` | `bug_{CONFIG}_{BUG_ID}` | `bug_btcusdt_1min_001` |
| `BUG_ID` | 三位數字 | `001`, `002` … |
| 報告 | `autoresearch/{CONFIG}/reports/bug_{BUG_ID}.md` | |

---

## 工作流程

### Step 1 — 規劃

讀 `bug_log.tsv` 推算 BUG_ID。讀 `bug_tree.md`：列 ⌛ Active、掃 ✗ 與 Lesson、Pending fix 掛 ⏸。

讀 `databackground.md` 確認本次訓練將產生的 trade_log 長度（給 4-A 計算異常比率合理分母）。

從 [baseline.md](./baseline.md) 對應 config「§A 冠軍參數」抽 PPO + Network + Feedback 設定（[_common.md §8](./_common.md) 的唯一事實來源）。

說明本次 bug 假設：
- 首次（BUG_ID=001）：依 CLAUDE.md trade_log 文件列出的已知異常開始
- 非首次：依上次修正是否解決決定繼續同類型或轉新類型

**Bug 調查由 trade_log 觀察驅動，不預設順序**。量化結果（見 4-A）依異常計數由高到低排序。

### Step 2 — 訓練

依 playbook 的最佳參數執行：

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.enable_earlystop false \
  --ppo.total_timesteps 500000 \
  {從 playbook 來源表讀的 PPO + Network 參數} \
  {Feedback 固定值} \
  --run.project_name bug_{CONFIG}_{BUG_ID}
```

> Debug 固定 `enable_earlystop=false`，確保訓練跑完完整 500K 產出真實 trade_log。`earlystop_warmup_rate` 在此流程不生效（修正後重訓若切回 `enable_earlystop=true` 才考慮，見 Step 5）。

```bash
TRAINING_DIR=$(ls -td runs/bug_{CONFIG}_{BUG_ID}/Training_* 2>/dev/null | head -1 | xargs basename)
```

監控迴圈見 [_common.md §4](./_common.md)。EarlyKill 訊號本身即可作為 bug 早期線索（見 4-A）。

### Step 3 — 評估

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.mode evaluate \
  --run.evaluate_data test \
  --run.model_path ./saved_models/bug_{CONFIG}_{BUG_ID}/{TRAINING_DIR}/best_model \
  --run.project_name bug_{CONFIG}_{BUG_ID}

ls logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv
```

### Step 4 — Debug 分析

**4-A 分析 trade_log**：

```bash
uv run python tools/analyze_trade_log.py \
  --log-file "logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv"
```

依 [playbook/debug.md](./playbook/debug.md) 的「異常類別定義」解讀計數，決定調查重點。

> 若訓練被 EarlyKill：讀 `.monitor_state.json` 取得終止原因作 bug 假設輔助訊號（`c_value_loss_explosion` → critic/reward scaling；`a_reward_stagnation` → 特徵或 action mask）。trade_log 與監控訊號交叉驗證。

**4-B 閱讀相關程式碼**：依 playbook「Bug 類型 → 閱讀模組對應表」。

> **Layer 1 自動橋接**：若 `anomaly_type` ∈ {`direction_prediction_below_random`、`slow_bleed`、`win_rate_anti_signal`}，
> 強制重跑 `tools/feature_diagnostics/run_all.py`，把當前 raw cache 的 IC / regime_split / info_loss
> 結果附在 bug 報告。觀察 trade_log 與 IC 矩陣的對齊狀況——
> 「IC 為正但 RL 行為反向」是 observation pipeline / reward 訊號 bug 的強指標（L-D12 即此模式）。

**4-C 撰寫 Bug 報告**：依 playbook 模板寫入 `autoresearch/{CONFIG}/reports/bug_{BUG_ID}.md`。

**4-D** 更新 `bug_log.tsv`，新增一筆 `status=pending_fix`。

**4-E** 更新 `bug_tree.md`（依 `research_tree_example.md`）：新節點掛在父假設下，填觸發/假設/決策依據/Action/Outcome；Status: ⏸ Pending（待 Step 5 結束更新為 ✓ Validated 或 ✗ Abandoned）。

---

## ⏸ STOP — 等待使用者確認

**Step 4 完成後停止，等待使用者閱讀 Bug 報告並發出繼續指令**。不要自行繼續 Step 5。

---

### Step 5 — 修正 Bug

收到確認後：

1. **切 debug 分支**：`git checkout -B debug/{CONFIG}`（若已存在則重置到當前 HEAD）
2. 依報告修改程式碼
3. **提交 commit**（訊息 `fix(bug_{BUG_ID}): <簡述>`，英文）
4. **將 commit hash 與修改摘要寫入報告底部「修正紀錄」**
5. 更新 `bug_log.tsv`，`fix_applied=true`、`fix_commit=<short hash>`、`status=fix_unverified`
   （`fix_unverified` ＝ 修正已套用、第 6 步的驗證重訓還沒跑，`fix_result` 留空；第 7／8 步依重訓結果改成 `fixed`／`failed`。
   狀態依序為 `pending_fix` → `fix_unverified` → `fixed`／`failed`）
6. 回 Step 2 重新訓練驗證修正效果——**多 seed 驗證強制**：
   - 先跑 seed=42 短訓 500K，異常計數對比初訓
   - 若異常顯著減少，**追加 seed=123 短訓 500K**確認 fix 非 seed-偶然
   - 兩 seed 一致改善 → `cross_seed_verified=true`；只有 seed=42 改善而 seed=123 反退 → `cross_seed_verified=false`，視為 fix 失敗
   > 重訓時若切回 `enable_earlystop=true`，將 `earlystop_warmup_rate` 降至 0.05~0.1，可在 5~10% timesteps 即介入暴露修正破壞學習的情形
7. 異常計數歸零或明顯減少且 `cross_seed_verified=true` → `status=fixed`，`bug_tree.md` 該節點 ✓ Validated（記修正前後計數對比 + 兩 seed 結果）
   - 用 `tools/compare_runs.py --baseline <pre_fix_run> --candidate <post_fix_run>` 量化「fix 對標準化 improvement 的影響」，markdown 輸出附入 bug 報告底部；不可只看異常計數變化，因為 fix 可能異常減少但 trading 指標退步（reward shaping 副作用）
8. 無改善或 seed 不一致 → `status=failed`，✗ Abandoned + **廢棄理由**，考慮提煉跨 trial 通則至 Lesson

---

## Campaign Close-out

debug campaign 沒有自然「Converge」概念，但仍應有終止條件，避免 bug_log 無限累積：

| 狀況 | 動作 |
|------|------|
| 連續 3 個 bug fix 後，trade_log 主要異常計數（前 3 高 anomaly_type）皆 ≤ 期望閾值（見 playbook 異常定義） | 寫 `autoresearch/{CONFIG}/closure.md`：列已修 bug、剩餘已知低嚴重度異常、移交回 `program.md` 主迴圈 |
| 連續 5 個 bug 假設皆 `status=failed` | 視為 bug 假設庫耗盡，寫 closure.md 並停止；移交人工重新審視 baseline.md「⚠️ 結構性結論」 |
| 修正後出現 `_common.md §11` 情況 D（reward 訊號結構性改變） | 觸發全鏈重訓，stop debug，回 `program.md` PPO → Network → Feedback 順序 |

---

## 決策原則

- 每次優先調查一種 bug 類型（控制變因）
- 修正前必須提出假設與依據，不憑感覺修改
- **強制等待**：Step 4 後等待一次使用者確認
- 修正只改目標程式碼，不重構周邊邏輯
