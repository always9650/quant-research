# V2 DataProcessor — fix_data 子專案 Summary

> 子專案路徑：`autoresearch/btcusdt_1min_realtime_dataprocessor_v2_fix_data/`
> 協調器：[autoresearch/data_program.md](../data_program.md)
> Skill：[autoresearch/playbook/data_research.md](../playbook/data_research.md)
> 起跑日：2026-05-07
> Git tag 起點：v2.4.1
> Phase 1 / 2 / 3 門檻：3-seed mean Sharpe ≥ 6.0 / 20.0 / 60.0

---

## 子專案動機

兩個重大 commit 改變了 V2 子專案先前所有 trial 的可比較性：

### 1. `59cc184` — fix(data): correct train/valid/test split to be mutually exclusive

**修正前**：`prepare_all_data()` 使用 hardcoded `valid_start_date=2020-08-20`，且 `train_valid_split_rate` 從未被生產路徑讀取。BTCUSDT 1MIN raw 4,044,729 列下，舊版 valid（1,004,294 列）**100% 包含於 train**。所有 commit < `59cc184` 的 valid_sharpe 為 leak 數字。

**修正後**：三段嚴格互斥，依 `train_valid_split_rate=0.7` 切分：
- train: 1,604,629（2017-08-17 ~ 2020-09-09）
- valid:   687,699（2020-09-09 ~ 2021-12-31）
- test : 1,752,401（2022-01-01 ~ 2025-05-02）

→ 先前 V2 子專案 Trial 001-005 全數受影響，**baseline 必須重置**。

### 2. `4a75c42` — feat(feedback): Sortino-based feedback

`modules/feedback/risk_adjusted_sortino.py`：以 Sortino Ratio（mean/downside_std）取代 Sharpe（mean/std）。
動機：避免大 drawdown 造成爆倉；只懲罰下行波動。
新增 `feedback_type ∈ {risk_adjusted_sortino, combined_sortino}` 與 `metric_for_best_model=sortino_ratio`。

---

## 試驗計畫

| Trial | Δ from Trial 002 (old) | feedback_type | metric_best | 用途 |
|---|---|---|---|---|
| 001 | (無 V2 Δ) 重跑 fixed split | risk_adjusted | sharpe_ratio | 量化 split fix 影響；定義新 baseline |
| 002 | feedback Sharpe → Sortino | risk_adjusted_sortino | sortino_ratio | A/B 測 Sortino vs Sharpe |
| 003+ | 勝者繼續 V2 維度探索 | (Trial 001 vs 002 勝者) | (對應 metric) | 沿用 data_program.md Step 1 預設順序 |

V2 cache 沿用既有 `Datas/BTCUSDT_1min_v2.npy`（79 cols：zscore + soft + regime + multi_scale + volume off）— 與 Trial 002 相同 cache，cache 內容不受 split fix 影響（cache 為全資料，split 在 load 時應用）。

---

## Phase B 訓練參數（沿用 Trial 002）

來源：`autoresearch/btcusdt_1min_realtime_dataprocessor_v2/summary.md` 末段。

```
PPO:        lr=3e-4, clip_range=0.10, gae_lambda=0.95, vf_coef=0.3, ent_coef=0.05,
            batch_size=2048, n_steps=16384, n_epochs=6
Network:    Transformer hidden=128, heads=4, layers=2, ff=256, dropout=0.2,
            pooling=mean, norm_first=false
Feedback:   risk_adjusted（Trial 001）/ risk_adjusted_sortino（Trial 002）
            enable_risk_reward_only_on_close=true
            risk_return_scale=0.05, risk_sharpe_weight=1.0, risk_drawdown_weight=1.0
            （Sortino 鏡射：risk_sortino_weight=1.0, risk_drawdown_weight=1.0）
Run:        noES, total_timesteps=3M, seeds=[42,123,0]
```

---

---

## Trial 概覽

| Trial | Δ | mean Sharpe | mean CAGR | mean DD | mean WR | EarlyKill | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| 001 | (重跑舊 Trial 002 配置 + fixed split, Sharpe) | 4.168 | **-0.667** | 1.033 | 0.494 | 3/3 | **Crash** |
| 002 | feedback Sharpe → Sortino | 5.011 | **-0.667** | 1.040 | 0.549 | 2/3 | **Refine（鎖定）** |
| 003 | ppo.batch_size 2048→4096 | 0.000 (single seed) | 0.000 | 0.000 | 0.000 | 1/1 | **Crash**（smoke-fail） |
| 004 | ppo.vf_coef 0.3→0.5 | 3.199 (single seed) | -1.000 | 0.972 | 0.472 | 1/1 | **Refine** |
| 005 | metric_for_best_model: sortino→total_assets | 8.076 (single seed) | -1.000 | 1.004 | 0.615 | 0/1 | **Refine**（tracecode 假設否決，揭露 root cause）|
| 006 | feedback.risk_drawdown_weight 1→3 | 0.000 (single seed) | -1.000 | 0.836 | 0.462 | 1/1 | **Crash**（critic 崩潰 + 結構天花板未破）|

> **狀態 2026-05-08**：5 trial 全失敗於 trading-real CAGR ≤ 0；root cause = 42.5× 曝險物理上限；候選空間在 leverage 不可動約束下耗盡。**等候用戶裁示**（見 data_006.md 處置選項）。

**fix_data 階段勝者**：Trial 002 配置（V2 + zscore + soft + regime + multi_scale + vol off + Sortino + sortino_ratio metric）
- yaml 已鎖入 `feedback_type: risk_adjusted_sortino` + `run.metric_for_best_model: sortino_ratio`

---

## 核心發現

### F-FD-1. 舊 Trial 002 的 Keep 結論完全靠 leak

`59cc184` 切分修正前，valid 100% 包含於 train。重跑後 3 seeds 全部 trading-real 失敗（CAGR -0.67），舊「mean CAGR +1020」是 leak 數字。**所有 commit < 59cc184 的 V2 baseline 須丟棄**（→ L-D05）。

### F-FD-2. Sharpe-trap 是 universal failure mode（非 seed sensitivity）

clean valid 下，V2 + 50× + Sharpe reward 對 3/3 seeds 全部觸發 Sharpe-trap：
- read_metrics Sharpe 高（2.58 ~ 5.55）但 CAGR ≤ 0、DD ≥ 0.96
- 兩種失敗子型：active trading 爆倉（CAGR=-1，seed=42/123）vs hold-collapse（CAGR=0，seed=0）
- 舊 V2 summary 的 F4「seed sensitivity」實為 leak 假象 → L-D06

### F-FD-3. Sortino 只修訓練動態，不修策略結構

Sortino-based reward 讓 seed=42 跑滿 3M（Sharpe 同 seed 在 1.67M EarlyKill），eval Sharpe 上限 8.08（vs 5.55），entropy 衰減較慢。但 trading-real CAGR、DD **完全沒改善**（皆 ≤0 / ≥0.96）。

→ Reward 形式維度飽和；下個探索方向是策略結構 → L-D07

### F-FD-4. Root Cause（Trial 003-005 + tracecode_001/Tensorboard 揭露）

Trial 003 (batch=4096) 與 Trial 004 (vf_coef=0.5) PPO 維度退步 → 觸發 tracecode_001。tracecode 假設「Sortino best_model 偏差」被 Trial 005 否決後，直查 tensorboard `eval_on_valid_set/total_assets_max` 發現：
- 整 3M 訓練中，**首個 eval (step 163K) 為 hold model 終值 = $10000**
- 後續每個 eval episode 終值 ≈ **$1990**（從 $10000 損失 80%）

機制：`trade.leverage=50` × `trade.position_ratio=0.85` → 有效曝險 **42.5×**。BTC 1MIN 任何 2.35% 反向移動觸發 100% 保證金損失 → liquidation。Agent 學到立刻開倉 → eval 起步分鐘內必 liquidated → 殘餘 ~$1990 持有不動到 478 天 valid 期結束。

**這是 deterministic liquidation pattern，非隨機 Sharpe-trap**。所有 trial 的 CAGR=-1 / DD≈1 都是同一機制，與 reward 形式 / PPO 參數 / Network / best_model metric 皆無關 → L-D10

### F-FD-5. read_metrics 局限

read_metrics 取「best Sharpe step」回填全部 metrics。Sharpe 在「liquidation 後無交易」的稀疏 daily_returns 序列下會虛高（公式 mean/std 在小樣本爆衝）。CAGR 仍正確顯示 -1。**判斷 trial 真實表現必須交叉看 `total_assets_max` 時序**，不能單看 read_metrics → L-D09

---

## 軸飽和狀態（fix_data 階段）

| 維度 | 已測值 | 狀態 |
|---|---|---|
| `feedback_type` | risk_adjusted ❌, **risk_adjusted_sortino** ⭐（marginal） | **飽和**（兩值皆無 trading-real positive） |
| `clip_strategy` | soft（沿用舊 V2 飽和結論） | 飽和 |
| `normalize_method` | zscore（沿用舊 V2 結論） | zscore 唯一可用 |
| `enable_data_volume` | false | 待重測（舊 Trial 005 結果失效） |
| `trade.leverage` | 50（未變） | **下個目標 Δ** |
| `ppo.ent_coef` | 0.05（未變） | 候選 Δ（schedule） |
| `risk_drawdown_weight` | 1.0（未變） | 候選 Δ（↑ 至 3.0） |

---

## 下一步（Trial 003+）

reward 形式維度已飽和，問題在策略結構。優先順序：

1. **Trial 003：trade.leverage 50 → 20**（推薦先做）— 直接降低爆倉概率；若 CAGR 仍 ≤ 0 表示問題不在槓桿
2. **Trial 004：trade.leverage 進一步測 10**（若 003 改善）
3. **Trial 005：ppo.ent_coef schedule**（若 003 失敗，回頭修 entropy collapse）
4. **Trial 006：feedback.risk_drawdown_weight 1.0 → 3.0**（加重回撤懲罰）

距 Phase 1 門檻（mean Sharpe ≥ 6.0）目前 baseline=5.01，但因 trading-real 失敗，**單看 Sharpe 達標不算 Phase 1 通過**——需附加「mean CAGR > 0」隱性條件。

