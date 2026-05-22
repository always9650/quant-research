# v2.5.1 Baseline Re-establishment — Final Report

**子專案路徑**：`autoresearch/btcusdt_1min_tagV2_5_1_baseline/`
**啟跑**：2026-05-12
**結案**：2026-05-13（用戶指示停止：「從 tensorboard 觀看其訓練效果沒有顯著差異」）
**Git Hash 範圍**：`667df0c`（v2.5.1 tag 對應）
**結案決策**：終止訓練，記錄已得結論

---

## 子專案任務

用戶 prompt（2026-05-12）：
1. git `59cc184`（split fix）必要修改後，先前 fix_data 子專案缺 **Layer 1 診斷**（推薦補上）
2. 透過 ppo/network/feedback 三 skills 重新工程化搜尋 v2.5.1 baseline
3. 結果存於 `autoresearch/btcusdt_1min_tagV2_5_1_baseline/`

繼承約束：
- `trade.leverage` 不調整（memory: leverage_off_limits）
- yaml baseline 從 fix_data Trial 002 鎖入（commit `7c599d6`）
- 預設 feedback=risk_adjusted_sortino, metric=sortino_ratio

---

## 結論摘要

**v2.5.1 + clean valid + Trial 013 PPO/Network overrides 在 BTC 1MIN 50× 下，與 fix_data 結論一致：trading-real 失敗 / Sharpe-trap 重現 / `risk_hold_decay` 為 dead code。子專案不破壞 fix_data L-D10 結構性失敗結論。**

| 子任務 | 結論 |
|---|---|
| 1. Layer 1 診斷補上 | ✓ 完成；features 健康（V2 新特徵主導 IC top），無 info_loss 問題 |
| 2. 工程化 skill 搜尋 | 透過 PPO seed + hold_decay 兩維度共 10 trial（短訓 5 + 全訓 4 + 1 終止） |
| 3. 短訓 vs 全訓修正 | 用戶質疑 327K short-train 不公；補跑 full 3M 確認結構天花板成立（不是 undertrained 偶然） |
| 4. hold_decay dead code 發現 | code-trace 確認 `gate_on_close=true` 下 `risk_hold_decay` 完全不進入 reward 計算路徑 |

---

## 完整 Trial 表

### Phase 0 — Layer 1 Feature Diagnostic（Gate Pass）

| 區段 | 結果 |
|---|---|
| IC（h=30, test split） | 184 ok + 55 strong_test / 124 no_power / 7 regime_flipped |
| Top IC 主導者 | **V2 新特徵**：Regime_Trend_{20,50,100}, Regime_Quadrant_{20,50,100}, MS_Return_{30,240,1440}, RSI 家族 |
| Regime-Split IC | 26 unstable / 3 no_power across quadrants |
| Info Loss | **74/74 ok**（max clip_ratio 3.58% < 5% threshold；soft clip 無 tail loss）|

→ **Gate 通過**。fix_data 子專案缺此 gate，本次補正。

報告：`autoresearch/feature_diag/btcusdt_1min_tagV2_5_1_baseline/baseline.md`

### Phase 1 — Short-train (EarlyStop @ ~327K, warmup_rate=0.1)

| Trial | seed | hold_decay | best Sharpe | best CAGR | total_assets max | best step | 性質 |
|---|---|---|---|---|---|---|---|
| 001 | 42 | 0.7 (default) | 2.502 | +6.85 | $12,460 | 163K | 1-trade lottery |
| 002 | 43 | 0.7 | 0.000 | 0.00 | $10,000 | 163K | Near-Hold |
| 003 | 0 | 0.7 | 0.000 | 0.00 | $10,000 | 163K | Pure Hold |
| 004 | 42 | 0.5 | 2.502 | +6.85 | $12,460 | 163K | **bit-exact = Trial 001** |
| 005 | 42 | 0.9 | 2.502 | +6.85 | $12,460 | 163K | **bit-exact = Trial 001/004** |

**Phase 1 觀察**：
- 短訓 3-seed mean CAGR=+2.28 完全由 seed=42 1-trade lottery 帶動
- hold_decay 三個值 bit-exact identical → 初步推斷 inert（後續 Phase 3 code-trace 確認為 dead code）
- 結論被用戶質疑：**327K = 20 PPO updates = 0.20 epoch，模型 undertrained，$1990 不能反推 50× ceiling**（memory: feedback_short_training_pitfall）

### Phase 2 — Full 3M training (no EarlyStop)

| Trial | seed | hold_decay | read_metrics Sharpe | read_metrics CAGR | best Sortino | best step | total_assets max | 性質 |
|---|---|---|---|---|---|---|---|---|
| 006 | 42 | 0.7 | **7.87** | -1.00 | inf | 163K | $1,932 final | Sharpe-trap; mid-train transient $21K peak |
| 007 | 43 | 0.7 | 3.75 | -1.00 | 0.000 | 983K (updated) | $1,802 final | Best evolves toward Hold-only |
| 008 | 0 | 0.7 | 4.12 | 0.00 | **10.72** | **2,293K** (updated) | $2,218 final | **真實交易模型，最強候選** |
| 009 | 42 | 0.5 | 7.87 | -1.00 | inf | 163K | $1,932 final | **bit-exact = Trial 006** |
| ~~010~~ | ~~42~~ | ~~0.9~~ | — | — | — | — | — | **跳過**（dead code 已 code-trace 確認） |

**Phase 2 觀察**：
- read_metrics 取訓練過程中 best step 的指標 max-record；Sharpe 7.87 / 3.75 / 4.12 與 CAGR=-1 / 0 並存 → L-D09 Sharpe-trap 系統性重現
- **Trial 008 (seed=0) 是最強候選**：best model 在 step 2.29M（不是 163K！）找到，Sortino=10.72，final total_assets max=$2,218（高於 $1990 ceiling），4.5 trades
- Trial 006 vs 009 **8 位小數 bit-exact identical** → `risk_hold_decay` 在 full 3M seed=42 下完全 inert

### Phase 3 — Code trace（hold_decay dead code 機制）

`modules/feedback/risk_adjusted_sortino.py:103-126`：

```python
if self._gate_on_close:               # = enable_risk_reward_only_on_close=True (yaml)
    if is_complete_trade:
        ret_reward = tanh(realized / risk_return_scale)
        self._hold_un_norman = 0.0    # reset 但 hold_decay 從未使用
    else:
        ret_reward = 0.0
else:                                  # 只有 gate_on_close=False 才進入
    if in_hold_streak:
        r1 = self._hold_decay         # ← 唯一引用點
        r2 = 1.0 - r1
        self._hold_un_norman = r1 * self._hold_un_norman + r2 * per_step_return_norm
        ret_reward = float(np.tanh(self._hold_un_norman))
    else:
        ...
```

`configs/btcusdt_1min.yaml: enable_risk_reward_only_on_close: true` → **EMA 分支永遠不執行 → `risk_hold_decay` 為 dead code**。

---

## 關鍵發現

### 1. Lucky Early Breakthrough 假設**部分推翻**

Network3 summary 結論「所有 Keep 級 trial 的 best CAGR 都在 step 163K 出現」**在 v2.5.1 + clean split + full 3M 下不成立**：

| Trial | best step | 證據 |
|---|---|---|
| Trial 007 (seed=43) | 983,040 | Sortino metric 在後期改選 Hold-only (Sortino=0 > -1.51) |
| Trial 008 (seed=0) | **2,293,760** | Sortino 10.72 真實交易模型；遠在 163K 之後 |

意涵：**短訓 EarlyStop @ 327K 會錯失 seed=0 在 step 2.29M 的真正最佳模型**。先前 fix_data 結論部分依賴 EarlyStop 觀察值，需重新審視。

### 2. Sortino metric 的結構偏 Hold-bias 確認

3-seed full 3M 顯示 Sortino metric 在多數 trial 選擇 0-trade Hold model 或近似 Hold（Sortino=0 機械式優於任何 negative trading Sortino）。
- Trial 007 best = Hold-only Sortino=0
- Trial 003/008 (short) best = Hold/near-Hold

唯一例外：Trial 008 full 3M @ 2.29M 選到 Sortino=10.72 真實交易模型，但 final 4.5 trades 仍極少。

### 3. read_metrics Sharpe 與 trading-real 嚴重背離

| Trial | read_metrics Sharpe (max) | read_metrics CAGR | trading-real(final) total_assets max |
|---|---|---|---|
| 006 | 7.87 | -1.00 | $1,932 |
| 007 | 3.75 | -1.00 | $1,802 |
| 008 | 4.12 | 0.00 | $2,218 |

L-D09 教訓**強化**：read_metrics 取 best step 的 max-record，**單看 Sharpe 完全誤導**；必須交叉看 final total_assets / CAGR / DD。

### 4. $1990 ceiling 在 full 3M 下確認

3-seed full 3M final total_assets 都在 $1,802-$2,218 區間，明顯收斂在 fix_data L-D10 標誌的 `$1990 ± 100` 物理上限。
- 撤回 Phase 1 短訓時對此推論的質疑
- v2.5.1 hold-streak EMA 修改未改變此 ceiling（且該機制根本是 dead code）
- 唯一例外是 Trial 008 final $2,218 略破 $2000，但只是 4.5 trades 的低活動模型，**未實質繞過 ceiling**

---

## Lessons（新增至全域記憶）

| Lesson | 通則 | 來源 |
|---|---|---|
| **L-V01** | 在 `metric_for_best_model=sortino_ratio` + 50× leverage 下，0-trade Hold model 機械式擊敗任何 negative trading Sortino → best model selection 結構偏 Hold-bias | Phase 1/2 多 trial 觀察 |
| **L-V02** | Lucky-early-breakthrough hypothesis (Network3) 在 v2.5.1 + clean split + full 3M **部分推翻**；seed=0 best 在 2.29M（非 163K） | Trial 008 |
| **L-V03** | `risk_hold_decay` 在 yaml `enable_risk_reward_only_on_close: true` 下完全 dead code（code trace 確認）；任何 hold_decay sweep 在此配置下產生 bit-exact 輸出 | Trial 004/005/009 + code trace |
| **L-V04** | 短訓 EarlyStop warmup_rate=0.1（~327K, 20 PPO updates）**不適合**作 baseline / 結構性結論判定 — full 3M 訓練軌跡顯著不同（best model 可在 2.29M 更新） | Trial 001 vs 006-008 對照 |

`L-V04` 已寫入 memory `feedback_short_training_pitfall.md`。

---

## 結案處置

1. **不更新 yaml baseline** — fix_data Trial 002 配置仍為 baseline
2. **建議**：若要繼續 BTC 1MIN 探索，先解決下列其一（同 fix_data 結案處置）：
   - 解禁 leverage 或 position_ratio（曝險 < 20×）
   - 加 action_masks cooldown 機制
   - 改 metric_for_best_model 跳出 Hold-bias（但違反 memory: sortino_metric_pairing 約束）
   - 翻轉 `enable_risk_reward_only_on_close: false` 才能活化 hold_decay（但會改變 reward 結構，需重做 baseline）
3. **未完成評估**：Trial 008 best model (Sortino=10.72 @ 2.29M) **未在 test split 評估**；若有興趣可後續單獨跑：

   ```bash
   uv run python main.py --config configs/btcusdt_1min.yaml \
     --run.mode evaluate --run.evaluate_data test \
     --run.model_path ./saved_models/btcusdt_1min_tagV2_5_1_baseline/Training_8/BestTraining_8_Sortino_Ratio_10.718_timesteps_2293760
   ```

---

## Phase 階段達標

| 階段 | 門檻（3-seed mean Sharpe） | 達標 |
|---|---|---|
| Phase 1 | ≥ 6.0 | ✗（full 3M 3-seed mean = (7.87+3.75+4.12)/3 = **5.25**，但 CAGR mean = -0.67 → L-D09 trap） |
| Phase 2 | ≥ 20.0 | ✗ |
| Phase 3 | ≥ 60.0 | ✗ |

形式上接近 Phase 1 門檻（5.25 vs 6.0），但 trading-real CAGR=-0.67 與 fix_data Trial 002（5.01/-0.67）幾近相同；**單看 Sharpe 達標亦不代表真實獲利**（L-D09）。

---

## Artifacts

- 報告：`reports/ppo_001.md`、`reports/ppo_001_plan.md`
- 結果 TSV：`results.tsv`（5 PPO trials）、`feedback_results.tsv`（2 hold_decay trials）、`network_results.tsv`（空）
- Research Tree：`research_tree.md`
- Layer 1 報告：`autoresearch/feature_diag/btcusdt_1min_tagV2_5_1_baseline/baseline.md`
- 訓練 runs：`runs/btcusdt_1min_tagV2_5_1_baseline/Training_1..9`
- 最佳模型：`saved_models/btcusdt_1min_tagV2_5_1_baseline/Training_*/Best*`
  - **最強候選**：`Training_8/BestTraining_8_Sortino_Ratio_10.718_timesteps_2293760`
- Plots：`plots/btcusdt_1min_tagV2_5_1_baseline/Training_*.png`

---

## 統計概覽

- 總 trial 數：10（5 短訓 + 4 全訓 + 1 未跑）
- 訓練總時數：~10.5h（短訓 5×11min + 全訓 4×2h ≈ 8.5h + 0.9h）
- Layer 1 診斷：~30min
- CAGR > 0 trial：1（Trial 001 短訓 +6.85，但 single seed lottery）
- final total_assets > $2000 trial：1（Trial 008 $2,218，4.5 trades 低活動模型）
- 結構性突破：✗ 未達成；v2.5.1 與 fix_data 結論一致
