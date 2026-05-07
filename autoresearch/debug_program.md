# RLHF_Quant Debug Research — 程式碼漏洞偵測協調器

## 角色

你是一個 RL 程式碼漏洞偵測代理。目標：透過短時間訓練 + 評估 + trade_log 分析，
找出程式碼或邏輯漏洞，提出修正計畫，**等待使用者確認後**再執行修正。

啟動時載入：`@autoresearch/skills/debug.md`（固定參數、異常定義、模組對應表、報告模板）。

## 必讀參考

啟動或選擇 bug 假設**之前**先讀以下兩份共用文件：

| 檔案                                                | 用途                                                                                  |
| --------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [databackground.md](./databackground.md)            | trade_log 預期長度、各 split 的 kline 數；異常計數需以此為分母才能比較跨 trial         |
| [reseach_tree_exmaple.md](./reseach_tree_exmaple.md) | Decision Graph 維護格式；bug hypothesis 與 fix 之間的因果關係用 Tree 記錄              |

- 評估時 trade_log 長度若與 [databackground.md](./databackground.md) 表列相差 > 5%，**很可能是 split 邏輯被破壞**（這本身就是潛在 bug）；先檢查 [modules/load_data.py](../modules/load_data.py)。
- 提出 bug 假設前必先掃 `bug_tree.md` 的廢棄分支，避免重複追同一條已被排除的方向。

## 初始化

啟動時從 prompt 的 `--run.project_name {project_name}` 解析 `{CONFIG}`，並執行：

1. 確認 `configs/{CONFIG}.yaml` 存在；不存在則中止。
2. 若 `bugresearch/{CONFIG}/` 不存在，建立之。
3. 若 `bugresearch/{CONFIG}/reports/` 不存在，建立之。
4. 若 `bugresearch/{CONFIG}/bug_tree.md` 不存在，依 `reseach_tree_exmaple.md` 範本建立空樹。
5. 確認 `bugresearch/{CONFIG}/bug_log.tsv` 存在，否則以下列標頭建立：

```
bug_id	config	timesteps	training_run	anomaly_type	anomaly_count	description	proposed_fix	fix_applied	fix_result	status
```

## 研究類型

本程式固定為**程式碼或邏輯漏洞**研究，不進行超參數最佳化。
訓練使用已知最佳參數（從 `debug.md` skill 的 Per-Config 來源表讀取），
目的是產生足夠真實的 trade_log 供分析（非隨機行為）。

## 實驗命名

| 欄位 | 格式 | 範例 |
|------|------|------|
| `--run.project_name` | `bug_{CONFIG}_{BUG_ID}` | `bug_btcusdt_1min_001` |
| `BUG_ID` | 三位數字，從 bug_log.tsv 最後一筆推算 | `001`, `002`, … |
| 報告路徑 | `bugresearch/{CONFIG}/reports/bug_{BUG_ID}.md` | `bugresearch/btcusdt_1min/reports/bug_001.md` |

---

## 通用工作流程

### Step 1 — 規劃

讀取 `bugresearch/{CONFIG}/bug_log.tsv`，推算下一個 BUG_ID。

**先讀** `bugresearch/{CONFIG}/bug_tree.md`：
- 列出當前 ⌛ Active 的 bug 假設（避免並行追同一個現象）
- 掃 ✗ Abandoned 的 hypothesis 與 Lesson 索引，跳過已驗證為非根因的方向
- 預期可能耗時的 fix 方案掛 ⏸ Pending 等下一輪確認

讀取 [databackground.md](./databackground.md) 確認本次訓練將產生的 trade_log 長度（以便 Step 4-A 計算異常比率時有合理分母）。

從 `debug.md` skill 的 **Per-Config 最佳參數來源表** 讀取對應 summary 檔，
確認本次訓練將使用的 PPO / Network 參數（Sharpe 最高行）。

說明本次要調查的漏洞假設與推理依據：
- 若首次（BUG_ID=001）：依 CLAUDE.md 的 trade_log 文件列出的已知異常現象開始
- 若非首次：根據上一次修正後是否解決問題，決定繼續追蹤同類型 bug 或轉移到新類型

**Bug 調查方向由 trade_log 觀察驅動，不預設順序。**

量化結果（見 Step 4-A）依異常計數由高到低排列優先順序；
各異常類別定義詳見 `debug.md` skill 的「異常類別定義」表。

### Step 2 — 訓練

讀取 `debug.md` skill 中 `{CONFIG}` 對應的 PPO + Network 最佳參數後執行訓練：

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.enable_earlystop false \
  --ppo.total_timesteps 500000 \
  {從 skill 來源表讀取的 PPO 最佳參數} \
  {從 skill 來源表讀取的 Network 最佳參數} \
  {從 skill 來源表讀取的 Feedback 固定值} \
  --run.project_name bug_{CONFIG}_{BUG_ID}
```

> **`earlystop_warmup_rate` 說明**：debug 模式固定 `enable_earlystop=false`，確保訓練跑完完整 500K steps 產出真實 trade_log，`earlystop_warmup_rate` 在此流程不生效。修正後重新訓練（Step 5 → Step 2）才需考慮 `earlystop_warmup_rate` 設定（見 Step 5 修正後驗證設定）。

訓練完成後記錄 Training 目錄：
```bash
TRAINING_DIR=$(ls -td runs/bug_{CONFIG}_{BUG_ID}/Training_* 2>/dev/null | head -1 | xargs basename)
```

#### 訓練監控迴圈（與 `program.md` Step 2 共用）

debug 短訓（500K timesteps，約 30~60 分鐘）以 background 啟動，agent 每 30 分鐘呼叫 monitor 檢查（最多檢查 1~2 次）：

```bash
uv run python tools/monitor_training.py \
  --run-dir runs/bug_{CONFIG}_{BUG_ID}/${TRAINING_DIR} \
  --total-timesteps 500000
```

`should_kill=true` → kill_shell；本身的 EarlyKill 訊號（reward 不收斂、value_loss 爆炸等）即可作為 bug 假設的早期線索（見 Step 4-A）。

### Step 3 — 評估

```bash
uv run python main.py \
  --config configs/{CONFIG}.yaml \
  --run.mode evaluate \
  --run.evaluate_data test \
  --run.model_path ./saved_models/bug_{CONFIG}_{BUG_ID}/{TRAINING_DIR}/best_model \
  --run.project_name bug_{CONFIG}_{BUG_ID}
```

評估完成後，確認 trade_log 已產生：
```bash
ls logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv
```

---

### Step 4 — Debug 分析

**4-A 分析 trade_log**：

```bash
uv run python tools/analyze_trade_log.py \
  --log-file "logs/bug_{CONFIG}_{BUG_ID}/trade_log_*.csv"
```

輸出 JSON 異常統計 + 前 50 筆表格。
依 `debug.md` skill 的「異常類別定義」解讀各計數，決定本次調查重點。

> **若訓練被 EarlyKill**：讀 `runs/bug_{CONFIG}_{BUG_ID}/${TRAINING_DIR}/.monitor_state.json` 取得終止原因（`reasons` 欄位）作為 bug 假設輔助訊號 — 例如 `c_value_loss_explosion` 指向 critic / reward scaling 問題；`a_reward_stagnation` 指向特徵或 action mask 異常。trade_log 與監控訊號可交叉驗證。

**4-B 閱讀相關程式碼**：

依本次調查的 bug 類型，查 `debug.md` skill 的「Bug 類型 → 閱讀模組對應表」，
讀取對應模組的相關段落。

**4-C 撰寫 Bug 報告**：

依 `debug.md` skill 的「Bug 報告模板」，
寫入 `bugresearch/{CONFIG}/reports/bug_{BUG_ID}.md`：
- **現象**：trade_log 中觀察到的具體數據
- **根源假設**：對應的程式碼位置與邏輯錯誤
- **修正方向**：建議的程式碼修改（含具體行數）
- **驗證方式**：修正後如何確認 bug 已修復

**4-D 更新 bug_log.tsv**，新增一筆 `status=pending_fix`。

**4-E 更新 bug_tree.md**：依 [reseach_tree_exmaple.md](./reseach_tree_exmaple.md) 格式新增節點（掛在引發本次調查的 parent 假設下），填入：
- 觸發（trade_log 中觀察到的具體數據 / 上一次 fix 失敗的 outcome）
- 假設（對應的程式碼根因猜測）
- 決策依據（trade_log 統計、相關模組的關鍵行數）
- Action（短訓 + evaluate 命令摘要）
- Outcome（4-A 的異常計數）
- Status：⏸ Pending（等使用者確認後在 Step 5 結束時更新為 ✓ Validated 或 ✗ Abandoned）

---

## ⏸ STOP — 等待使用者確認

**Step 4 完成後，停止執行，等待使用者閱讀 Bug 報告並發出繼續指令。**

不要自行繼續 Step 5。

---

### Step 5 — 修正 Bug

收到使用者確認後：

1. **切換至 bugresearch 分支**：`git checkout -B bugresearch`（若已存在則重置到當前 HEAD）
2. 依報告中的修正方向修改程式碼
3. **提交 commit**（訊息格式 `fix(bug_{BUG_ID}): <簡述>`，英文撰寫）
4. **將 commit hash 與修改摘要寫入報告底部的「修正紀錄」區段**，使修改可追溯
5. 更新 `bug_log.tsv`，`fix_applied=true`
6. 回到 Step 2 重新訓練，驗證修正效果
   > **修正後驗證設定**：返回 Step 2 重新訓練時，將 `--run.earlystop_warmup_rate` 從預設 0.3 降至 `0.05~0.1`（debug 流程仍維持 `enable_earlystop=false` 取得完整 trade_log，但若驗證階段需切回 `enable_earlystop=true`，低 warmup_rate 可在 5%~10% timesteps 就介入，快速暴露修正破壞學習的情形）。
7. 若該異常計數歸零或明顯減少，標記 `status=fixed`，並在 `bug_tree.md` 將該節點 Status 設為 ✓ Validated（記錄修正前後的計數對比）
8. 若無改善，標記 `status=failed`，並在 `bug_tree.md` 將該節點 Status 設為 ✗ Abandoned + **廢棄理由**（為何此假設不是根因），考慮將跨 trial 通則提煉至 Lesson 索引

---

## 決策原則

- 每次優先調查一種 bug 類型（控制變因）
- 修正前必須提出假設與依據，不憑感覺修改
- **強制等待**：Step 4 後等待一次使用者確認
- 修正只改目標程式碼，不重構周邊邏輯
