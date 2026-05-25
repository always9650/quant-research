# Autoresearch 共用規範

被 `program.md` / `data_program.md` / `debug_program.md` 共同引用。
變動本檔等同變動所有協調器行為。

---

## 1. 決策原則（所有研究類型適用）

- 選參數前先讀 TSV、Research Tree、Lesson 索引，明確說明推理依據
- 不向使用者請求許可，獨立執行直到被中斷或工作流程要求 STOP

> Debug 研究流程於 Step 4 後**強制 STOP** 等待人工確認；資料研究於首次 trial 與每 5 trial 強制 STOP。

### 1.1 單變因原則

**「每次只動 1 個變數」= 相對當前 baseline 只新增/改動 1 個探索變數，不是「命令列只能出現 1 個 flag」。**

- **參數繼承**：前序 trial 已驗證並採納（Keep）的最佳值，會保留在後續 trial 的命令列。它屬於 baseline 的一部分，**不計為新變因**。
  - 例：trial n 確認 `hidden_dim=256` 有效 → trial n+1 命令列保留 `--network.transformer_hidden_dim 256`，只新調 `--ppo.learning_rate`。相對 baseline 仍只動 lr 一個 → 合法單變因。
- **跨 campaign 繼承**：PPO / Network / Feedback 各為獨立 campaign（見 `program.md` 分派規則）。新 campaign 的 baseline trial 應繼承 [baseline.md](./baseline.md)「§A 冠軍參數」對應維度的最佳值作為固定背景，再只探索自己的維度。

### 1.2 關聯變更例外（需論點支撐）

多個參數之間有**硬性約束**或**已驗證的耦合教訓**時，可單次同時調整、視為 1 個邏輯變更。報告須寫明論點：

| 類型 | 範例 | 論點來源 |
|------|------|---------|
| 硬性約束 | `hidden_dim` 與 `num_heads` 必須整除 | 程式直接報錯 |
| 已驗證耦合 | `lr↑` 必須配 `batch↓`（維持 effective step） | research_tree Lesson（如 L02） |
| 對稱參數對 | RSI `oversold` + `overbought` 對稱放寬／收緊（共同決定 band 寬度）；entry/exit 對稱閾值 | 參數語意上構成**單一邏輯維度**（band 寬度），不報就直接同調無意義 |

無論點支撐的多參數同調**不允許**——會破壞 Research Tree 的因果歸因（無法判斷哪個參數造成改善/退步），且容易無效探索或不收斂。

> **與 Optuna 式多維搜尋的分界**：本框架是「可解釋的逐步單變因探索 + Decision Graph 歸因」。真正的多維聯合搜尋（如 Optuna TPE）會讓 Research Tree 的因果鏈崩潰，不屬本框架；需要時改用 `main.py --mode tune`（Optuna MedianPruner）。

---

## 2. TSV 欄位彈性規則

本次 trial 探索的參數若不在 TSV 現有欄位，可直接在標頭末尾（`decision` 之前）新增該欄位，並對舊有 trial 該欄位填 `-`。無需事先定義，探索到即新增。

所有指標取自 eval Sharpe 最高的訓練步（Best model），由 `read_metrics.py` 讀取。

---

## 3. 訓練監控迴圈

訓練以 background 模式啟動，每 30 分鐘呼叫 `tools/monitor_training.py` 檢查狀態。

```bash
TRAINING_DIR=$(ls -td runs/{PROJECT}/Training_* 2>/dev/null | head -1 | xargs basename)

uv run python tools/monitor_training.py \
  --run-dir runs/{PROJECT}/${TRAINING_DIR} \
  --total-timesteps {TOTAL_TIMESTEPS}
```

判斷監控輸出 JSON：
- `should_kill=false` → 排程 `ScheduleWakeup delaySeconds=1800`，下輪再檢查
- `should_kill=true` → 透過 BashOutput 的 `kill_shell` 終止；記錄 `decision=Crash`，`diagnosis=EarlyKill: <reasons>`（從 JSON 的 `reasons` 欄位帶入）

> 30 分鐘間隔符合 Claude Code 每小時 wake-up 限制，且能讓 monitor 4 條件（連續 3 次 = 90 分鐘）的判斷邏輯運作。

Monitor 工具的 4 條件詳見 `tools/monitor_training.py` docstring。

---

## 4. 7-A 加權決策分數

### 4.1 標準化 Δ（避免單位不齊）

各指標量級不同（Sharpe ∈ 0.1–10、Drawdown ∈ [0,1]、WinRate ∈ [0,1]），原始 Δ 加權無意義。
**所有 Δ 必須先除以 baseline 同指標的絕對值，再進入公式**：

```
Δ̂(metric) = (metric_trial − metric_baseline) / max(|metric_baseline|, ε)
ε = 0.05（避免 baseline 近 0 時爆炸）
```

### 4.2 公式

```
improvement = 0.40×Δ̂Sharpe + 0.30×Δ̂Sortino + 0.20×(−Δ̂Drawdown) + 0.10×Δ̂WinRate
```

- Δ̂Drawdown 取負號：回撤縮小為正向改善
- Trial 數 < 3 時僅以 Δ̂Sharpe 決策
- 切 `sortino_ratio` 為 best metric 時，公式不變

**強制使用工具**（不可手算/目視判斷）：

```bash
uv run python tools/compare_runs.py \
  --baseline runs/{baseline_run}/Training_X \
  --candidate runs/{candidate_run}/Training_Y \
  --noise-floor {σ_seed_baseline}
```

工具輸出含 baseline / candidate 雙欄、各 metric Δ̂ 標準化值、權重貢獻、決策建議。
報告中**附 markdown 表格 + decision 字串原文**，不重新人工複算（避免算錯或選擇性引用）。

### 4.3 Noise floor / seed-variance gate（防 single-seed 假訊號）

單一 seed 跑出 improvement > 0 **不直接視為 Keep**。必須滿足：

```
improvement > max(σ_seed_baseline, 0.05)
```

- `σ_seed_baseline` = 該 config 當前 baseline 跨 seed 的 improvement std；
  尚無 cross-seed 估計時，預設 σ_seed_baseline = 0.10（保守）
- 未過 noise floor 但 improvement > 0 → 強制改判 **Noise**（不可 Keep）
- 任何 Keep trial **必須補 1 個 seed sanity-check**（≤500K 短訓即可）；
  sanity-check 同向（improvement 同號）才完成 Keep；反向 → 回 Noise

### 4.4 決策分支

| improvement (標準化後)     | 連續狀況    | 決策         | 行動                                                              |
| -------------------------- | ----------- | ------------ | ----------------------------------------------------------------- |
| > noise_floor 且 Δ̂Sharpe > 0 | —           | **Keep**     | 更新最佳參數；補 seed sanity；同向則執行合成輪（見 §5）            |
| > 0 但未過 noise_floor     | —           | **Noise**    | 縮小步長繼續探索同參數；no_improve_count +1                       |
| > 0 但 Δ̂Sharpe ≤ 0          | —           | **Noise**    | 同上                                                              |
| ≤ 0                        | 累計 < 3 次 | **Refine**   | 換同區段另一個參數；no_improve_count +1                           |
| ≤ 0                        | 累計 ≥ 3 次 | **Saturate** | 標記區段飽和；移到下一未飽和區段；重置 no_improve_count           |
| 所有區段皆飽和             | —           | **Converge** | 執行 Hold-out 驗證後停止循環                                      |
| crash / 異常               | —           | **Crash**    | 回到上一組穩定參數；`diagnosis` 區分自然 crash 與 `EarlyKill: ...` |

---

## 5. 合成輪（Synthesize Round）

決策為 **Keep** 且 improvement > 0.05 時，立刻追加一次合成試驗 AB：
- AB 參數 = 勝出 B 與前一最佳 A 的算術平均（取最近有效離散值）
- 若 AB improvement > B → `Keep(synth)`，否則 `Keep(direct)`
- 合成輪不計入 no_improve_count；improvement ≤ 0.05 時跳過

---

## 6. Hold-out 驗證

**必須使用 test split**（非 validation 重訓）。Converge 宣告前未跑此步 = campaign 未完成。

```bash
python main.py --mode evaluate --model_path ./saved_models/best_model \
  --run.evaluate_data test
```

雙向 gate（test 過高也可疑，可能 test split 太簡單或有 leak）：

| `test_sharpe / valid_sharpe` 範圍 | 判定 | 行動 |
|---|---|---|
| `[0.7, 1.3]` | **通過** | 寫 final report，停止循環 |
| `< 0.7` | **過擬合** | 清除所有飽和標記，從不同初始參數重新探索 |
| `> 1.3` | **異常** | 檢查 split 邏輯 / data leak；不通過、不過擬合，需 debug |

---

## 7. Per-Config 設定

| 項目 | btcusdt_1min | tw_stock | tw_stock_swing | tw_stock_daytrading |
| ---- | ------------ | -------- | -------------- | ------------------- |
| Config | `configs/btcusdt_1min.yaml` | `configs/tw_stock.yaml` | `configs/tw_stock_swing.yaml` | `configs/tw_stock_daytrading.yaml` |
| 短訓 timesteps（debug / smoke） | 5e5 | 5e5 | 5e5 | 5e5 |
| 完整訓練 timesteps | 3e6 ~ 6e7 | 3e6 ~ 6e7 | 3e6 ~ 6e7 | 3e6 ~ 6e7 |
| `enable_earlystop` | true（50× 槓桿必要） | true | true | true |
| `earlystop_warmup_rate` | 0.3（預設）；程式碼修改後降至 0.05~0.1 | 同左 | 同左 | 同左 |

> 程式碼修改後首次訓練建議將 `earlystop_warmup_rate` 降至 0.05~0.1，讓 earlystop 在訓練前 5~10% timesteps 即可介入，加速驗證。

### Per-Config 最佳參數來源（debug / data Phase B / 新 campaign 繼承用）

所有 config 的冠軍參數、飽和軸、Lesson 索引統一彙整於 [baseline.md](./baseline.md)——**唯一事實來源**。

- 新 campaign 的 baseline trial、`debug_program.md`、`data_program.md` Phase B
  一律從 `baseline.md` 對應 config 的「§A 冠軍參數」套用，不再逐一翻歷史 campaign 資料夾
- 規劃 trial 前必掃 `baseline.md` 的「§B 飽和軸」與「§C Lesson 索引」
- 出現 `Keep` 級突破、軸飽和判定或新 Lesson 時，**同步更新 `baseline.md`** 對應區段
- 歷史 campaign 資料夾（`{CONFIG}_PPO*` 等）保留為審計存檔，僅作細節追溯
- 新增 Config 時於 `baseline.md` 補一個 config 區段即可，不需修改任一協調器

---

## 8. 優化指標

- **Primary**：sharpe_ratio
- **參考**：max_drawdown（不作為決策依據；僅進入加權公式 §4）

當 trial 設 `--run.metric_for_best_model sortino_ratio` 時，best model 選擇與 EarlyStop 改以 Sortino 為主；§4 公式不變。

---

## 9. Campaign-level early-abort（避免在不可贏的設定下耗算力）

任何 campaign 若連續 ≥ 3 個 trial 對 **primary objective**（依 §8，預設 sharpe / 必要時加看 CAGR）
與 baseline 無顯著差異（|Δ̂metric| < noise_floor），且**根因已被前序診斷歸納至 baseline.md 的結構性結論**——
強制 STOP 並重新定義 campaign 目標，不可繼續累積同質 trial。

例：BTC 1MIN 在 L-D12（direction-prediction collapse）未解前，feedback / weights 探索的
CAGR 必然 ≤ 0；繼續跑 weight axis trials 只會產出大量同質 Lesson，對解 bug 無幫助。
此時應切到 `debug_program.md` 流程或調整 leverage / position_ratio。

---

## 10. 程式碼修改的失效傳播

改動程式碼後，判斷哪些既有 `summary.md` 失效、需要重訓哪些 campaign。

### 核心原則

> **一份 `summary.md` 只在「它當初最佳化所對應的 reward 訊號」不變時才有效。**

PPO 的 `lr / batch / gamma` 是針對當時的 reward 數值分布調出來的（reward scale 直接影響 value_loss、梯度量級、effective learning）。判斷關鍵：**上游 campaign 當作固定背景的設定（如 feedback 的 FB_bg），它產生的 reward 有沒有被本次改動波及？**

> FB_bg = PPO/Network campaign 當時用的 feedback 設定（見 [playbook/debug.md](./playbook/debug.md) 最佳參數來源段）。
> `combined` 走 `risk_adjusted` 路徑、`risk_adjusted` 走 `_BaseRiskAdjusted` 基類——改基類即波及 `combined`。

### 判斷樹

| 情況 | 改動波及上游背景的 reward？ | 重訓範圍 |
|------|---------------------------|---------|
| **A. 純重構** — reward 數值前後逐點相同 | 否 | 全部不用重訓 |
| **B. 改動鎖在背景用不到的路徑** — 例如背景 feedback=`combined`，只改 `risk_adjusted_sortino.py` | 否 | 只重跑受影響的下游 campaign；上游 summary 照用 |
| **C. 波及背景但幅度小** — reward 僅小幅 scale 偏移（< ~10%、無變號、無結構變化） | 是（輕微） | 重跑下游 campaign；對上游 best 做 1 seed smoke test 確認 Sharpe 未退步，退步才往上重訓 |
| **D. 波及背景且幅度大** — 改 reward 的 scale/年化因子、變號、新增 reward 項、改觸發時機 | 是（重大） | 全鏈重訓（見下方順序） |

### 落格判斷（便宜的檢查）

不用猜——取上游背景設定，在固定一段資料上用舊程式 vs 新程式各算一次 reward 序列：逐點相同→A；背景路徑完全沒動到→B；有差但小→C；差大/變號/結構不同→D。
或更直接：用上游 best 參數 + 新程式碼跑一個 500K smoke test，Sharpe 對得上舊 summary 即 B/C，明顯退步即 D。

### 全鏈重訓順序

依賴鏈 **PPO → Network → Feedback**，重訓必須由上游往下游：先 PPO（產生新 summary）→ Network 繼承新 PPO best → Feedback 繼承新 PPO+Net best。跳過上游直接重跑下游 = 拿過時背景參數調下游，結果不可信。

> PPO 的 `lr` 對 reward scale 最敏感、Network 架構相對穩健。情況 C 實務上常是「PPO re-validate、Network 沿用」。

> 重訓首個 trial 建議將 `earlystop_warmup_rate` 降至 0.05~0.1（見 §7），讓破壞性改動能提早觸發終止。

> 重訓產生新 summary 後，**同步更新 [baseline.md](./baseline.md)** 對應 config 的「§A 冠軍參數」與來源欄——
> baseline.md 引用的冠軍值與失效的歷史 summary 同源時亦一併失效。
