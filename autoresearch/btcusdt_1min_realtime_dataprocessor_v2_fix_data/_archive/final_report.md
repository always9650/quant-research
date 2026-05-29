# V2 fix_data 子專案 — Final Report（結構性失敗結案）

**子專案路徑**: `autoresearch/btcusdt_1min_realtime_dataprocessor_v2_fix_data/`
**啟跑日**: 2026-05-07
**結案日**: 2026-05-10
**Git 起點**: v2.4.1 → 結案 commit `2191da3`
**結案決策**: 用戶選 D — 停止探索，標記「現配置 trading-real 不可行」

---

## 子專案任務（用戶 prompt 2026-05-07）

兩個重大 commit 改變舊 V2 子專案可比性，需重新評估：

1. `59cc184` fix(data): correct train/valid/test split — 量化 split fix 影響
2. `4a75c42` feat(feedback): add Sortino — A/B 測 Sortino 是否取代 Sharpe

接續任務（2026-05-08 用戶補充）：
- `trade.leverage` 不調整（不允許）
- 透過 ppo_research / network_research skills 工程化搜尋
- 參數無變化時 → tracecode

---

## 結論摘要

**所有 trial 的 trading-real outcome 為 CAGR ≤ 0、DD ≥ 0.83**，root cause 為 `trade.leverage=50 × trade.position_ratio=0.85` = 有效曝險 42.5×，BTC 1MIN 任何 2.35% 反向 move 即 liquidation。已耗盡用戶允許的可動參數空間。

| 子任務 | 結論 |
|---|---|
| 1. Split fix 影響 | 重大 — 舊子專案 Trial 002 「mean CAGR +1020」全靠 valid leak；clean valid 下無 trading-real positive |
| 2. Sortino vs Sharpe | Sortino marginally 勝（訓練穩定度 +；trading-real 持平）。已 yaml 鎖入 |
| 3. 工程化 PPO/Network 搜尋 | 4 維度（batch/vf_coef/metric/drawdown_weight）皆無法突破 42.5× 結構天花板 |
| 4. Tracecode | tracecode_001 假設（best_model 偏差）被 Trial 005 否決；揭露 root cause 為物理曝險 |

---

## 完整 Trial 表

| Trial | Δ | mean Sharpe | mean CAGR | mean DD | Decision | 關鍵觀察 |
|---|---|---:|---:|---:|---|---|
| 001 | sharpe baseline + fixed split | 4.168 (3 seeds) | **-0.667** | 1.033 | Crash | 舊 Trial 002 Keep 結論為 leak；clean valid 下 universal Sharpe-trap |
| 002 | feedback Sortino | 5.011 (3 seeds) | **-0.667** | 1.040 | Refine（鎖入 yaml） | 訓練穩定度勝；trading-real 持平 |
| 003 | ppo.batch 2048→4096 | 0.000 (1 seed) | 0.000 | 0.000 | Crash | skill 推薦不轉移；hold-collapse |
| 004 | ppo.vf_coef 0.3→0.5 | 3.199 (1 seed) | -1.000 | 0.972 | Refine | critic 略改善但 actor 被壓制 |
| 005 | metric: sortino→total_assets | 8.076 (1 seed) | -1.000 | 1.004 | Refine | tracecode 假設否決，揭露 root cause |
| 006 | feedback.drawdown_weight 1→3 | 0.000 (1 seed) | -1.000 | 0.836 | Crash | reward 介入破壞 critic（value_loss 711） |

**baseline 鎖定**：Trial 002 配置 = V2 cache (zscore + soft + regime + multi_scale, vol off) + Sortino feedback + sortino_ratio metric。已寫入 `configs/btcusdt_1min.yaml`（commit `7c599d6`）。

---

## Root Cause（Trial 005 tensorboard 直查證實）

### 物理機制

```
trade.leverage = 50.0
trade.position_ratio = 0.85
有效曝險 = 50 × 0.85 = 42.5×
margin call 邊界 = 1 / 42.5 = 2.35% 反向移動
```

BTC 1MIN K 線在 1-3 分鐘內出現 ±2% 移動為**高頻事件**。Agent 一旦開倉，eval 起步分鐘內必然撞上 → 100% 保證金損失 → liquidation → 殘餘現金 ~$1990 → 後續 478 天 valid 期持有不動 → final total_assets ≈ $1990。

### Tensorboard 證據（Trial 005 / 006 同模式）

```
eval_on_valid_set/total_assets_max:
  step  163K: 10000 (hold model, no trade)
  step  327K: 1990
  step  491K: 1993
  step  655K: 1976
  step  ... : 1990 ± 100
  step 2.78M: 1992
```

5 個 trial 跨不同 reward / PPO 配置，total_assets_max 都在 $1990 ± 100 — **物理上限**，非訓練問題。

### read_metrics 誤導性

read_metrics 取「best Sharpe step」回填全部 metrics。post-liquidation 後 daily_returns 序列稀疏，Sharpe 公式（mean/std）在小樣本下虛高（例 8.08）。但 CAGR=-1 仍如實反映爆倉。

→ **L-D09**：判斷 trial 真實表現必須交叉看 `eval_on_valid_set/total_assets_max` 時序，不能單看 read_metrics Sharpe。

---

## Lessons（沿用於後續所有 V2 / BTC 1MIN 50× 子專案）

| Lesson | 通則 | 來源 |
|---|---|---|
| L-D05 | 任何 commit < 59cc184 的 V2 baseline 必須丟棄；舊 valid 100% 是 train 子集 | Trial 001 |
| L-D06 | clean valid 下 V2 + 50× + Sharpe reward 是 universal Sharpe-trap（3/3 seeds），非 seed sensitivity | Trial 001 |
| L-D07 | Sortino feedback 修訓練動態（穩定度、entropy 衰減）但**不修 trading-real CAGR=-1**；reward 形式飽和 | Trial 002 |
| L-D08 | ppo_research.md「batch=4096 > 2048」結論不轉移到 V2+Sortino+clean split；skill 推薦需在新 context 重新驗證 | Trial 003 |
| L-D09 | read_metrics 取 best Sharpe step 回填全部，post-liquidation Sharpe 虛高；**真實表現必須交叉看 total_assets_max** | Trial 005 |
| L-D10 | BTC 1MIN 50× × position_ratio 0.85 = 42.5× 曝險 → deterministic liquidation；**對策不在 reward / PPO / Network / metric**，而在曝險本身（leverage / position_ratio）或 action 層（cooldown） | Trial 005 + tracecode |
| L-D11 | reward 信號層介入（drawdown_weight ↑）會破壞 critic（value_loss 爆炸）且**不繞過物理曝險上限**；reward 重罰無法治結構問題 | Trial 006 |

---

## 結案處置

1. **yaml 維持 Trial 002 baseline**（Sortino + sortino_ratio metric + V2 cache），`configs/btcusdt_1min.yaml` 不變動
2. **後續若要繼續 BTC 1MIN 探索**，須先解決下列其中之一：
   - 解禁 leverage 或 position_ratio（曝險 < 20×）
   - 加 action_masks cooldown 機制（modules/action_masks.py 程式碼變更）
   - 改用較低 leverage profile（如 BTCUSDT 1HOUR 或現貨）
3. **Memory 已記錄完整 root cause 與 lessons**：
   - `feedback_leverage_off_limits.md`（用戶約束）
   - `feedback_sortino_metric_pairing.md` + tracecode 例外註記
4. **舊子專案** `autoresearch/btcusdt_1min_realtime_dataprocessor_v2/` 標記**已失效**（基於 leak valid，所有 Trial 比較數字不可信）

---

## 子專案 Phase 階段達標

| 階段 | 門檻 | 達標 |
|---|---|---|
| Phase 1 | 3-seed mean Sharpe ≥ 6.0 | ✗ Trial 002 = 5.01（接近但 trading-real CAGR=-0.67 反映實質失敗） |
| Phase 2 | ≥ 20.0 | ✗ |
| Phase 3 | ≥ 60.0 | ✗ |

**Phase 1 形式上未達**，但即便達標也應視為 trading-real 失敗（read_metrics Sharpe 在 liquidation 配置下不具參考意義 — L-D09）。

---

## 供未來參考的關鍵檔案

- 報告：`reports/data_001.md` ~ `reports/data_006.md`、`reports/tracecode_001.md`
- 決策圖：`Research_Tree.md`
- 結果 TSV：`data_results.tsv`
- 訓練 runs：`runs/btcusdt_1min_realtime_dataprocessor_v2_fix_data_001..006_*`
- 已 commit：`bbc7d9a`（bootstrap）、`7c599d6`（Trial 001+002）、`43ee885`（Trial 003 plan）、`171d17e`（Trial 003 + Trial 004 launch）、`ec20671`（Trial 004 + tracecode）、`1407020`（Trial 005 + root cause）、`2191da3`（Trial 006 ✗ + 候選空間耗盡）
