# Trial 006 — feedback.risk_drawdown_weight 1.0 → 3.0 ✗ Crash（reward 信號層介入失敗）

**Date**: 2026-05-08
**Git Hash**: 1407020
**Decision**: `Crash`（critic 崩潰 + 結構天花板未破）

## Δ from Trial 002 baseline

僅變更：`feedback.risk_drawdown_weight: 1.0 → 3.0`
依據：Trial 005 揭露 root cause = 50××0.85 liquidation；reward 直接重罰 drawdown 是除動 leverage 外最直接的對策

## 結果（seed=42, killed at 1.47M）

### Tensorboard `eval_on_valid_set/total_assets_max` 時序

| step | total_assets_max | total_assets_mean |
|---:|---:|---:|
| 163K | **1606.2** | 1589.5 |
| 327K | 1984.8 | 1975.8 |
| 491K | 1929.6 | 1721.6 |
| 655K | 1964.7 | 1906.6 |
| 819K | 1986.0 | 1578.3 |
| 983K | 1989.2 | 1924.8 |
| 1.15M | 1989.1 | 1979.8 |
| 1.31M | 1979.8 | 1977.1 |
| 1.47M | 1995.7 | 1980.4 |

**首次 eval 就 $1606**（Trial 005 同步驟仍是 $10000 hold-model）— 3× 懲罰反讓 agent 更早開倉 liquidate。$1990 結構上限始終未突破。

### Train side 崩潰

- `train/value_loss = 711` @ 1.47M（vs Trial 002 ~100）— **critic 學習徹底失敗**
- `train/entropy_loss = -0.235`（仍探索但 reward 信號被扭曲）
- `eval Sharpe Ratio_max = 0.0`（連 Sharpe 都壓不出來）

### read_metrics

- Sharpe 0.0 / DD 0.836 / CAGR -1.0 / WR 0.46 / Sortino 0.0 — best Sharpe step 為早期模型
- best_model 檔名：4 個皆 `Sortino_Ratio` 為 -7.03 / -5.95 / -5.91 / 0.00 — 都是負或 0

## 關鍵失敗訊號

1. **3× drawdown 懲罰未阻止 agent 開倉 liquidation**：可能因 BTC 1MIN 任何 trading 都會撞 2.4% 反向，drawdown 訊號無區別力
2. **value_loss 爆炸至 711**：critic 無法估值含巨量噪音的 reward；reward 信號變更破壞訓練本身
3. **best_model 全為負 Sortino**：訓練從沒找到「正向報酬 ↗」的模型

## 結構性結論：fix_data 子專案 5 trial 全失敗，root cause 不在可動參數

5 個 PPO/Reward/Metric 維度全嘗試，CAGR=-1 / DD≈1 universal pattern 不破：

| Trial | Δ | 結果 |
|---|---|---|
| 001 | sharpe baseline | 3/3 EarlyKill, mean CAGR -0.67 |
| 002 | feedback Sortino | 2/3 EarlyKill, mean CAGR -0.67 |
| 003 | batch 4096 | hold-collapse, all 0 |
| 004 | vf_coef 0.5 | 退步, CAGR -1 |
| 005 | total_assets metric | 同 002, best_model 鎖在 $10000 hold |
| 006 | drawdown_weight 3.0 | **critic 崩潰 + 結構天花板未破** |

**Tensorboard 直查確認**：5 trial 的 `total_assets_max` 都在 $1990 ± 100 範圍（除 Trial 003 hold collapse）。這是 **42.5× 曝險的物理上限**，不是訓練問題。

## 為何 reward 介入無效（推測）

- BTC 1MIN 任何 trade 在 1-2 分鐘內遇 2-3% 反向移動是高機率事件
- Agent 看任何 feature signal 都無法可靠預測「下 N 分鐘無 2% 反向」
- 所以無論 reward 訊號如何懲罰，最佳 policy 是「永遠不開倉」（hold-collapse, Trial 003）；其餘所有「願意開倉」的 policy 都會被 liquidation
- drawdown_weight↑ 把 reward 拉向「不開倉」，但 PPO 的 entropy 探索仍會偶爾開倉 → 仍 liquidate

## 處置 — 提請用戶決策

5 個維度已嘗試。在 `trade.leverage` / `trade.position_ratio` 不可動的硬性約束下，候選空間已耗盡：

| 候選 | 動作 | 衝擊 |
|---|---|---|
| **A. 解禁 position_ratio** | `0.85 → 0.30`（曝險 50×0.30=15×） | 最小變動，符合「不動 leverage」字面 |
| B. 解禁 leverage（重審用戶約束） | `50 → 10` | 最直接；違反先前指示 |
| C. action_masks 加入「冷卻期」 | 開倉後 N 分鐘禁止再開倉，避免反彈時加碼 | 程式碼變更 |
| D. 接受結構性失敗，停止探索 | 寫 final_report 標明「現配置 trading-real 不可行」 | 誠實但無進展 |
| E. 再試 Network smaller / ent_coef 高 | hidden 128→64 / ent_coef 0.05→0.08 | 仍受 42.5× 物理上限約束，預期無效 |

**建議：A 或 D**（B 違反指示；C 工程量大但治標；E 大概率無效）。

請用戶裁示後再續。
