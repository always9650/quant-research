# Research Tree — btcusdt_1min_tagV2_5_1_baseline

**子專案**：v2.5.1 baseline re-establishment after split fix (commit 59cc184) + hold-streak EMA (commit 2e89f76)
**啟跑**：2026-05-12
**繼承**：
- L-D05~L-D11（fix_data 結案的結構性 lessons）
- Trial 013 PPO/Network 配置（Network3 summary，pre-split-fix 最佳）
- yaml baseline = fix_data Trial 002（Sortino + sortino_ratio metric + V2 cache）

## Decision Graph

```
[root: yaml = fix_data Trial 002 baseline]
 │  trade.leverage=50 / position_ratio=0.85 (42.5× 曝險，L-D10 結構天花板)
 │  feedback=risk_adjusted_sortino, metric=sortino_ratio (memory: sortino_metric_pairing)
 │
 ├── [Phase 0] Layer 1 feature diagnostic                                     ✓ Pass
 │     觸發：fix_data 缺此 gate；split fix 後 IC/regime/info_loss 重新評估
 │     輸出：autoresearch/feature_diag/btcusdt_1min_tagV2_5_1_baseline/baseline.md
 │     結果：IC 184 ok + 55 strong_test / 124 no_power / 7 regime_flipped；
 │           regime_split 26 unstable / 3 no_power；info_loss 74/74 ok（max clip 3.58%）
 │     觀察：V2 新特徵 (Regime_*, MS_Return_*) 主導 IC top 11，V2 cache 健康；
 │           大量 V1 legacy 特徵 (Autocorr, BB_Width, Hurst, Skew/Kurt, MA_Distance, Return_N, time) no_power
 │
 └── [Phase 1] PPO axis sweep (ppo_research.md)
       ├── [Trial 001 baseline]                                              ✓ Keep
       │     觸發：建立 v2.5.1 anchor
       │     Action：yaml + clip=0.10, vf_coef=0.3, dropout=0.2, ff=256, seed=42
       │     Outcome：Sharpe=2.502 / CAGR=+6.85 / DD=0.30 @ step 163K（EarlyStop @ 327K）
       │     觀察：best model 只有 1 trade（lottery 風險）；step 327K $2042 = L-D09 ceiling 重現
       │     對比 fix_data Trial 002（CAGR=-0.67）→ CAGR 改善 +7.5（但 1-seed lottery，需 multi-seed 驗證）
       │     TSV row：results.tsv:002（Training_1）
       │     Report：reports/ppo_001.md
       │
       ├── [Trial 002 seed=43]                                              ✓ Refine
       │     觸發：Trial 001 single-trade lottery 驗證
       │     Outcome：best@163K CAGR=0/Sharpe=0/Sortino=-1.51, 1-2 trades, $10,000 → $1,969
       │     觀察：Sortino metric 選擇近 0-trade 模型；post-EarlyStop L-D10 簽名
       │
       ├── [Trial 003 seed=0]                                               ✓ Refine
       │     觸發：完成 3-seed mean
       │     Outcome：best@163K 0 trades 純 Hold (CAGR=0), $10,000 → $1,978
       │     **3-seed mean CAGR = +2.28**（完全由 seed=42 lottery 帶動；2/3 seeds 為 Hold-only）
       │     → L-D10 ceiling 仍然成立；Trial 001 確認為 single lottery，**非結構性突破**
       │
       │     新 Lesson（待提煉）：
       │     - L-V01：v2.5.1 (split fix + hold-streak EMA) + 42.5× exposure 下，
       │              Sortino metric 偏好「0-trade Hold」作為 best model（Sortino=0 > 任何 negative trading Sortino）
       │     - L-V02：lucky-trade lottery（seed=42 +6.85）在 3-seed validation 下平均化為 ~+2.28，
       │              無法用作策略 baseline（trade count <2/episode）
       │
       └── [Phase 2] hold_streak EMA sweep                                  ✗ Saturated
             ├── [Trial 004 hold_decay=0.5]                                   ✓ Noise
             │     Outcome：exact deterministic match w/ Trial 001（CAGR+6.85/$12,460/$2,042）
             │     觀察：hold-streak EMA path 在 holding_time≈42 steps 量級下不足以改變 reward
             │
             ├── [Trial 005 hold_decay=0.9]                                   ✓ Saturate
             │     Outcome：exact deterministic match w/ Trial 001/004
             │     **3 trials × 3 hold_decay 值 × identical bit-exact outputs**
             │     → hold_decay 軸完全 inert（L-V03：reward 模組參數可能機械式套用但功能上無效）
             │
             └── Verdict：Phase 2 結束。v2.5.1 唯一新軸已驗證**對結構天花板無作用**

[Phase 1' Full 3M Rerun]                                                   ✓ Complete
 │  觸發：用戶 2026-05-13 質疑 327K (20 PPO updates) 不足以判定結構性失敗
 │  Action：Trial 006-009 拉滿 3M，關 EarlyStop
 │
 ├── [Trial 006 seed=42 full 3M]                                            ✓ Refine
 │     Outcome：Sharpe peak 7.87 / CAGR=-1 / DD=1.04（L-D09 Sharpe-trap）
 │     觀察：best @ 163K 仍是 1-trade lottery；mid-train transient $21K peak；final $1932 ceiling
 │
 ├── [Trial 007 seed=43 full 3M]                                            ✓ Refine
 │     Outcome：best UPDATED @ 983K (Sortino=0 Hold-only beats earlier -1.51)
 │     觀察：full 3M 確實會 evolve best model，但方向是 toward Hold-only（L-V01）
 │
 ├── [Trial 008 seed=0 full 3M]                                             ✓ Keep（強候選）
 │     Outcome：best UPDATED @ **2,293,760** Sortino=10.72；final $2,218 / 4.5 trades / CAGR=0
 │     **Lucky-early-breakthrough hypothesis 部分推翻**（L-V02）
 │     ⚠ Trial 008 best 未在 test split 評估
 │
 ├── [Trial 009 hold_decay=0.5 full 3M]                                     ✓ Saturate
 │     Outcome：**8 位小數 bit-exact = Trial 006**
 │     觀察：hold_decay 在 full 3M 仍 inert → 開始 code-trace
 │
 └── [Code trace — risk_adjusted_sortino.py:103-126]                        ✓ Lesson
       發現：gate_on_close=true 下 EMA 分支永遠不執行 → `risk_hold_decay` 為 dead code
       L-V03 確立

[結案]                                                                      ✓ 2026-05-13
 │  用戶指示：終止訓練（從 tensorboard 觀看其訓練效果沒有顯著差異）
 │  
 └── [final_report.md] 已寫入；子專案關閉
```

## Lesson 索引（繼承自 fix_data）

- **L-D05**：commit < 59cc184 的 V2 baseline 全部失效（valid leak）
- **L-D06**：clean valid 下 V2 + 50× + Sharpe = universal Sharpe-trap
- **L-D07**：Sortino feedback 修訓練動態但不修 trading-real CAGR
- **L-D08**：skill 推薦不無條件轉移（batch=4096 反例）
- **L-D09**：read_metrics best Sharpe 在 post-liquidation 虛高 → 必須交叉看 `total_assets_max` 時序
- **L-D10**：42.5× 曝險為結構天花板，PPO/Network/Feedback 無法繞過
- **L-D11**：reward 重罰（drawdown_weight↑）會破壞 critic，不解決物理曝險問題

## 本子專案待驗證假設

- H1：commit 2e89f76（hold-streak EMA）改變 sortino reward 結構，可能改變 Trial 013 PPO 配置的最佳值
- H2：Layer 1 IC 在 clean train/valid/test split 下是否仍顯示 V2 features 健康（fix_data 未驗證此 gate）
- H3：42.5× 結構天花板是否仍然不可突破（預期是；本次 baseline 主要為 reference anchor，不期待打破）
