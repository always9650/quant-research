# V2 fix_data Decision Graph

格式：見 [autoresearch/reseach_tree_exmaple.md](../reseach_tree_exmaple.md)
TSV：[data_results.tsv](data_results.tsv)
Summary：[summary.md](summary.md)

---

## 視覺化

```
[ROOT] fix_data 子專案啟動 (2026-05-07, v2.4.1)
 │  觸發：commit 59cc184（split fix）+ 4a75c42（Sortino feedback）
 │  舊 V2 子專案的 valid_sharpe 全部受 train/valid leak 影響，baseline 重置
 │
 ├── [Trial 001] V2 Trial 002 配置 + fixed split + Sharpe          ✗ Crash
 │     │  Action：3 seeds × 3M, feedback=risk_adjusted (Sharpe)
 │     │  Outcome：3/3 EarlyKill，3-seed mean Sharpe 4.17 / CAGR -0.67 / DD 1.03
 │     │  廢棄理由：clean valid 下 universal Sharpe-trap；舊 Trial 002 的 Keep 結果為 leak 驅動
 │     │  學到 → L-D05, L-D06
 │     │
 │     └── [Trial 002] 同 Trial 001 但 feedback=Sortino            ✓ Refine（鎖定）
 │            Action：feedback_type=risk_adjusted_sortino, metric_best=sortino_ratio
 │            Outcome：3-seed mean Sharpe 5.01 / CAGR -0.67 / DD 1.04 / WR 0.55
 │              - 訓練穩定度 +：seed=42 跑滿 3M（Trial 001 同 seed 1.67M EarlyKill）
 │              - trading-real：仍 3/3 失敗（CAGR ≤ 0、DD ≥ 0.96）
 │            決策：marginal 勝出（訓練穩定 + WR ↑），鎖入 yaml 作 baseline
 │            學到 → L-D07
 │
 ├── [Trial 003] PPO batch_size 2048→4096                            ✗ Crash
 │     │  Action：smoke 1 seed
 │     │  Outcome：hold-collapse（eval Sharpe stuck-0 全程）
 │     │  廢棄：skill 推薦不轉移到 Sortino+V2+clean split → L-D08
 │     │
 │     └── [Trial 004] PPO vf_coef 0.3→0.5                            ✗ Refine
 │            Outcome：Sharpe 8.08→3.20 退步, EarlyKill 2.06M, CAGR=-1
 │            廢棄：value_loss 略改善但壓制 actor；Sharpe-trap 仍存
 │
 ├── [Trial 005] metric: sortino_ratio→total_assets                  ✗ Refine（揭露 root cause）
 │     │  觸發：tracecode_001 假設 best_model selection 偏差
 │     │  Outcome：read_metrics 同 Trial 002，但 best_model 鎖在 step 163K $10000 hold
 │     │  揭露：tensorboard total_assets_max 跨 3M 訓練皆 $1990 ± 100
 │     │  → L-D09, L-D10 — root cause 是 42.5× 曝險物理上限
 │     │
 │     └── [Trial 006] feedback.risk_drawdown_weight 1→3              ✗ Crash
 │            觸發：Trial 005 揭露的 root cause；reward 直接重罰 drawdown
 │            Outcome：value_loss 100→711（critic 崩潰），$1990 天花板未破
 │            廢棄：reward 介入無法治物理曝險 → L-D11
 │
 └── [結案 2026-05-10] fix_data 子專案 final_report                   ✓ Closed
        用戶決策：D. 停止探索，標記「現配置 trading-real 不可行」
        後續 BTC 1MIN 50× 探索須先解決曝險（解禁 leverage/position_ratio
        或加 action_masks cooldown）
```

---

## 教訓索引（Lesson）

從舊 V2 子專案繼承的可重用 Lesson（split fix 不影響其底層成立性）：

| Lesson ID | 通則 | 來源 |
|---|---|---|
| L-D01 | V2 79 features 含 fat-tail（Skew/Kurt/Hurst/Regime），`clip_strategy=hard` 會 flatten 尾部訊號 → 必須 `soft` | 舊 Trial 001/002/004 |
| L-D02 | `normalize_method=percentile_rank` 會破壞 V2 fat-tail 不對稱性，sweet spot 觸發失敗 | 舊 Trial 003 |
| L-D03 | read_metrics Sharpe 必須與 CAGR、DD 三件事一起看；高 Sharpe + CAGR≈0 + DD≈0.99 為 Sharpe-trap | 舊 Trial 001/003 |
| L-D04 | BTC 50× 下 seed sensitivity 極高（CAGR 跨度 −1 ~ +3000+）；單 seed Keep 不可信，必 3-seed mean | 舊 Trial 002 |
| L-D05 | 任何 commit < 59cc184 的 V2 baseline 必須丟棄；舊 valid 100% 是 train 子集，所有泛化指標被 leak | Trial 001 |
| L-D06 | clean valid 下 V2 + 50× + risk_adjusted Sharpe 是 universal Sharpe-trap（3/3）；非 seed sensitivity，是策略結構問題 | Trial 001 |
| L-D07 | Sortino feedback 修正訓練動態（穩定度、entropy 衰減）但**不修正 CAGR=-1 / 爆倉**；reward 形式飽和，後續往槓桿 / ent schedule / drawdown weight 走 | Trial 002 |
| L-D08 | ppo_research.md「batch=4096 > 2048」不轉移到 V2+Sortino+clean split；不同 reward/data/split 上下文下 skill 結論需重新驗證 | Trial 003 |
| L-D09 | read_metrics 取「best Sharpe step」回填全部 metrics；在「liquidation 後無 trade」的稀疏序列上 Sharpe 虛高（mean/std 小樣本爆衝），CAGR 仍正確顯示 -1。**真實表現必須交叉看 `eval_on_valid_set/total_assets_max` 時序** | Trial 005 |
| L-D10 | BTC 1MIN 50× × position_ratio 0.85 = 42.5× 曝險 → 任何 2.35% 反向 move 即 liquidation。Agent 學到立刻開倉 → eval 起步即 liquidated → 殘餘 ~$1990。**所有 trial CAGR=-1 / DD≈1 都是同一 deterministic liquidation 機制，非隨機 Sharpe-trap**；對策不在 reward 形式 / PPO / Network / metric，而在「避免 agent 過度開倉」的 reward 信號或 action 層 | Trial 005 + tracecode |
| L-D11 | reward 信號層介入（drawdown_weight ↑）會破壞 critic（value_loss 爆炸 100→711）且**不繞過物理曝險上限**；reward 重罰無法治結構問題 — 後續若要繼續，需直接動曝險或 action mask cooldown | Trial 006 |

---

## 節點詳細記錄

### Node Trial 001 — Sharpe baseline rerun under fixed split

| 欄位 | 值 |
|---|---|
| Status | ⌛ Active |
| Parent | ROOT |
| 觸發 | 59cc184 split fix + 4a75c42 Sortino 引入；舊 baseline 失效 |
| 假設 | 同一 V2 配置在乾淨 valid 下，eval Sharpe 真實值會低於舊 Trial 002 的 2.42 |
| Action | 3 seeds × 3M timesteps，V2 cache（79 cols）+ risk_adjusted Sharpe |
| Outcome | （待填） |
| TSV row | trial=001 |

### Node Trial 002 — Sortino A/B（Pending）

| 欄位 | 值 |
|---|---|
| Status | ⏸ Pending |
| Parent | Trial 001（共享 fixed-split baseline） |
| 觸發 | commit 4a75c42；驗證 Sortino 是否抑制爆倉 |
| 假設 | Sortino 只懲罰下行波動 → DD 更小、CAGR 不顯著劣化 |
| Action | feedback_type=risk_adjusted_sortino, metric_for_best_model=sortino_ratio |
| 啟動條件 | Trial 001 完成（含 3-seed mean） |
