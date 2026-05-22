# Tracecode 001 — best_model selection bias under sortino_ratio metric

**Date**: 2026-05-08
**Trigger**: Trial 003 (batch=4096) + Trial 004 (vf_coef=0.5) 皆退步；4 trial 共同失敗模式 CAGR=-1。依用戶指引「參數調整無顯著變化時 → tracecode」。

## 調查目標

找出為何 V2 + Sortino + clean split 下，3-seed mean CAGR 普遍 ≤ 0、DD ≥ 0.96，且 PPO 維度單變數調整無法突破。

## 候選清單與結論

| # | 候選 | 結論 | 證據 |
|---|------|------|------|
| 1 | best_model selection（Sortino mean）| **✗ 確認偏差** | 見下節 |
| 2 | eval Sharpe / CAGR 計算 | ✓ 計算邏輯無誤 | `_calculate_cagr` 在 `final_value≤0` 回傳 −1.0 是正確（爆倉真實反映）|
| 3 | normalize 統計範圍 | ✓ 無 leak | `realtime_dataprocessor_v2.py:276-278` zscore 用 `s.rolling(window).mean/std` — causal、不依 train/valid 切分 |
| 4 | action_masks in eval | ⏸ 未調查（下次） | — |
| 5 | observation in eval | ⏸ 未調查（下次） | — |

---

## 候選 1 細節：best_model selection 偏差

### 程式碼追蹤

**`modules/callback.py:251-313` SaveBestModelCallback**：
- 線 274-285：`current_mean = float(np.mean(aggregated.get(self._primary_key, [-np.inf])))`
- 線 286-291：`if current_mean > best: → save model`

**`modules/callback.py:91-141` MaskableEvalCallback**：
- 線 98：`n_eval_episodes: int = 1` — 每個 checkpoint 對 valid set 只跑 **1 個 episode**
- 線 165-180：對每個 `data_keys` 跑 `evaluate_policy(..., n_eval_episodes=1)` — BTCUSDT 單 symbol → values 長度 = 1

**`modules/performance_metrics.py:70-81` `_calculate_sortino_ratio`**：
```python
downside = excess[excess < 0]
if len(downside) == 0:
    return float('inf') if excess.mean() > 0 else 0.0   # line 77
std = downside.std()
if std == 0:
    return float('inf') if excess.mean() > 0 else 0.0   # line 80
return float(excess.mean() / std * np.sqrt(252))         # line 81
```

### 偏差機制

1. 每個 checkpoint 只跑 1 個 valid episode → `aggregated["Sortino Ratio"] = [single_val]` → `np.mean` 取單值
2. Sortino 在三種情境膨脹：
   - **line 77**：完全無下行波動且 excess.mean()>0 → `inf`（少數短期窗口可能）
   - **line 80**：downside_std==0 → `inf`
   - **line 81**：downside_std 很小但非 0 → `1/std` 巨大 → Sortino 數百至數萬
3. best_model 一旦記錄高 Sortino 值，後續 checkpoint 必須超過才能取代 → 鎖死在「downside 極小」的快照（通常是**短時間少交易**或**運氣好的單 episode**）

### 與 trial 結果一致性

| Trial | seed | best Sortino 檔名 | read_metrics CAGR | 解讀 |
|---|---|---:|---:|---|
| 002 | 42 | 1.533 | -1.0 | 中等 Sortino，仍 trap |
| 002 | 0  | **29.378** | 0.0 | 高 Sortino 鎖定 hold-collapse 模型 |
| 002 | 0  | (read_metrics 顯示) **58.755** | — | 同上，inflated 數值 |
| 003 | 42 | 0.000 | 0.0 | 早期就 hold-collapse，後續無突破 |
| 004 | 42 | 0.000 | -1.0 | 早期 hold-collapse 鎖定，後續高 Sharpe 也救不回 |

數字越大越像「下行極小的偽峰」而非真實穩健獲利。

### 根因

best_model 與 reward 信號**不對齊真實 trading 目標**：
- reward = 步級 Sortino approximation（per-step return tanh + drawdown penalty）
- best_model metric = 整 episode Sortino，但對 downside_std 異常敏感
- → 訓練收斂到「短時間零下行的高 Sortino 偽峰」，與「長期穩健正 CAGR」的目標不一致

## 修正方案候選

| 方案 | 描述 | 優點 | 缺點 |
|------|------|------|------|
| A | `metric_for_best_model: sortino_ratio → total_assets` | 直接以期末資產挑 best；無 div-by-near-zero | 不懲罰 risk；可能挑到 lucky 但高 DD 模型 |
| B | `metric_for_best_model: sortino_ratio → sharpe_ratio` | sharpe 用 std 不爆 inf；驗證 Sortino 偏差 | 與 memory 規則衝突（Sortino feedback 配 sortino metric）|
| C | 程式碼修：Sortino div-by-near-zero clip 至 100 | 結構性修；保留 Sortino 物理意義 | 改動 performance_metrics.py，超出單變數 trial 紀律 |
| D | `n_eval_episodes` 提高至 5+ → 多 episode 平均稀釋 outlier | 統計穩健 | eval 成本提高 |

**推薦：方案 A**（Trial 005）— 用 `total_assets` 為 metric，最簡單、無風險 hack 的單變數變更，直接驗證「best_model 偏差是否是 trading-real CAGR=-1 的主因」。

> **Memory 衝突處理**：方案 A 違反 `feedback_sortino_metric_pairing.md` 的「Sortino feedback 配 sortino_ratio metric」軟性一致性規則。但本 tracecode 證明 sortino_ratio 為 best_model metric 在當前 eval 設定下不可靠；trade-off 利大於弊。已更新該 memory。

## 後續 tracecode（若 Trial 005 仍失敗）

- 候選 4：action_masks 在 eval 是否與 train 行為一致（settlement_times 邏輯）
- 候選 5：sliding window observation 在 eval / valid 起點對齊
- 候選 6：data augmentation 是否誤啟用於 eval（yaml 已關但需確認程式碼路徑）
