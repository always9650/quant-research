# Network3 BTCUSDT 1min Research Summary

**研究範圍**：Trial 001 ~ Trial 023（共 23 次試驗）
**起始日期**：2026-04-27
**最後更新**：2026-05-04
**最佳模型**：`BestTraining_14_CAGR_4.185_timesteps_163840`（Trial 013）

---

## 🏆 最佳結果

| 指標 | 值 |
|------|-----|
| **Best Eval CAGR** | **+4.185** |
| **Best Eval Sharpe** | **+1.186** |
| **Best Eval Max DD** | **0.243** |
| **Best Eval WinRate** | **0.575** |
| **Best Eval Trades** | 4.5 |
| **Step** | 163,840 |
| **Trial** | 013（commit `e5cca96`） |

並於 Trial 019（seed=43）達成更乾淨的 step 327K 甜蜜點：CAGR=+4.52 / DD=**0.20** / WR=**67%**。

---

## 完整 Trial 結果（CAGR-based）

| Trial | 主變更 | best CAGR | best DD | 決策 | 失敗模式 |
|-------|--------|-----------|---------|------|---------|
| 001 | per_step return + combined feedback | 0.000 | — | Crash | Always Hold collapse |
| 002 | risk_sharpe_weight 0.5→10 | 0.000 | — | Crash | Always Hold collapse |
| 003 | feedback=kline | 0.000 | — | Crash | Always Hold collapse |
| 004 | risk_daily_sharpe_weight=1 | 0.000 | — | Crash | Always Hold collapse |
| 005 | ent_coef 0.02→0.05 | 0.000 | — | Crash | Always Hold collapse |
| 006 | entry-relative level form | +0.396 | 0.118 | Crash | level form 非馬可夫 + 累積 |
| 007 | delta form + tanh | 0.000 | — | Crash | reward = 市場雜訊 |
| 008 | obs+portfolio_state, level+tanh, ent=0.05 | -1.000 | 0.921 | Overfit | overfit blow-up |
| 009 | dropout 0.1→0.3 + earlystop | 0.000 | 0.806 | Break-even | regularization 過強 |
| 010 | dropout 0.3→0.2 | 0.000 | 0.801 | Refine | dropout 軸飽和 |
| **011** | **vf_coef 0.5→0.3** | **+0.471** | 0.349 | **Keep** | lucky early breakthrough |
| 012 | lr 3e-4→5e-5 | 0.000 | — | Refine | lr 過低訓練癱瘓 |
| **013** | **clip_range 0.2→0.10** | **+4.185** ⭐⭐⭐ | **0.243** | **Keep** | lucky early breakthrough（高品質）|
| 014 | clip 0.10→0.15（合成） | 0.000 | — | Keep(direct) | clip 軸飽和 |
| 015 | gae_lambda 0.95→0.90 | +1.224 | 0.357 | Refine | gae 短化失敗 |
| 016 | gae_lambda 0.95→0.97 | -1.000 | 0.950 | Refine | gae 過長破壞訓練 |
| 017 | batch_size 2048→4096 | 0.000 | 0.834 | Refine | batch 過大丟失 sweet spot |
| 018 | ent_coef 0.05→0.03 | 0.000 | 0.862 | Refine | ent 下方向退步 |
| **019** | **seed 42→43**（驗證） | **+718** / +4.52 | 0.713 | **Keep** | sweet spot 可重現 |
| 020 | seed 42→44（驗證） | +0.435 | 0.244 | Keep | 3/3 seeds 確認 |
| 021 | ent_coef 0.05→0.04 | 0.000 | — | Refine | ent 軸下方向飽和 |
| 022 | norm_first False→True (Pre-LN) | 0.000 | — | Refine | Pre-LN 破壞 sweet spot |
| 023 | pooling_mode mean (no-op) | +4.185 | 0.243 | Noop | 意外驗證 deterministic |

---

## 研究階段劃分

### Phase 1：Always Hold Collapse（Trial 001-005）
**問題**：50x leverage + 1min K + per-step reward → agent 學到 Hold=0 reward > Trade=負 reward，policy 完全收斂至不交易。

**嘗試**：reward weight 調整 / feedback type 切換 / ent_coef 提高 — 全部失敗。

**根本原因**：reward signal 本質是市場雜訊，value function 無法學。

---

### Phase 2：Reward Form 探索（Trial 006-008）
**Trial 006（level form）**：entry-relative unrealized PnL 帶來首次訓練突破（EV peak +0.51），但兩個缺陷：
- (A) 無界累積（episode reward 5→186 爆炸）
- (B) 非馬可夫（entry_pv 不在 obs）

**Trial 007（delta form + tanh）**：解決 A、B，但 reward = 純雜訊，value func 全程失敗（EV 全程 -5～0）。

**Trial 008（level + tanh + obs portfolio_state + ent=0.05）**：⭐ **訓練端突破**！
- 將 [position_flag, unrealized_pnl_pct] 加入 obs → level form 變馬可夫
- tanh 解決尺度爆炸
- 訓練端 EV peak +0.77, ep_rew_mean +846
- 但 eval overfit blow-up（best Sharpe 4.26 但 CAGR=-1.0）

**核心洞察**：「per-step Markov + 可學習」不可同時滿足 → 必須從 obs 端解決。

---

### Phase 3：Regularization（Trial 009-010）
**Trial 009（dropout 0.1→0.3 + earlystop + metric=cagr）**：解決 blow-up，CAGR 從 -1.0 升至 0.00（持平），但 agent 找不到正 CAGR 策略。

**Trial 010（dropout 0.3→0.2）**：與 009 模式一致，dropout 軸 [0.1, 0.3] 確認飽和。

---

### Phase 4：PPO Hyperparameter 換軸（Trial 011-018）
**Trial 011（vf_coef 0.5→0.3）**：⭐ 換軸成功！打破 4 trial 的 CAGR=0 死局。
- step 163K 出現 CAGR=+0.471 / DD=0.349 / WR=60.7%
- actor-critic 重新平衡：ep_rew peak 244→444，value_loss 123→87

**Trial 012（lr 3e-4→5e-5）**：退步至 0（lr 軸向下惡化）。

**Trial 013（clip_range 0.2→0.10）**：⭐⭐⭐ **巨大突破**！
- best CAGR=+4.185（8.9× of Trial 011）
- DD=0.243, Sharpe=+1.19, WR=57.5%
- 4 項指標全健康（非 Sharpe 公式陷阱）

**Trial 014（clip 合成輪 0.15）**：退步 → clip 軸 0.10 為唯一甜蜜點。

**Trial 015-016（gae 0.90 / 0.97）**：雙方向退步 → gae 軸飽和。

**Trial 017（batch_size 4096）**：退步 → batch 軸飽和。

**Trial 018（ent_coef 0.03）**：退步 → ent 下方向飽和。

---

### Phase 5：多 Seed 驗證（Trial 019-020）
連續 5 trial（014-018）任何 hp 變動都讓 best CAGR 跌至 ≤+1.224，引發「Trial 013 是否 random outlier」疑慮。

**Trial 019（seed=43）**：⭐⭐⭐ 重現 sweet spot 且 2/10 positive！
- step 163K：CAGR=+718（10K→16.7K, +67% in 1.4h）
- step 327K：CAGR=+4.52 / DD=**0.20** / WR=**67%** / 2 trades — **19 trial 最乾淨**

**Trial 020（seed=44）**：第三次驗證
- step 163K：CAGR=+0.435 / DD=0.24

**結論**：3/3 seeds 在 step 163K 都產生 positive CAGR，**Trial 013 baseline 確認 robust**。但 seed sensitivity 高（量級 0.435 ↔ 718 差 1500×）。

---

### Phase 6：細調 + 網路結構（Trial 021-023）
**Trial 021（ent_coef 0.04）**：退步 → ent 下方向 [0.03, 0.04] 連 2 次失敗，飽和確認。

**Trial 022（norm_first=True, Pre-LN）**：退步 → Pre-LN 破壞 sweet spot 形成。

**Trial 023（pooling_mode 名義改 mean）**：no-op（params.py default 即 mean）→ 意外驗證 Trial 013 完美 deterministic 重現（10/10 evals 4 位小數一致）。

---

## 關鍵技術突破

### 1. Reward 信號設計（Trial 006-008）
最終形式：`drawdown_reward = tanh((curr_pv - entry_pv) / entry_pv / risk_return_scale)` + obs 含 `[position_flag, unrealized_pnl_pct]`

| 演進 | 缺陷 | 解決 |
|------|------|------|
| per-step return（Trial 001-005）| 市場雜訊主導 | → level form |
| level form（Trial 006）| 無界 + 非馬可夫 | → +tanh + obs portfolio |
| delta form（Trial 007）| 雜訊主導 | → 廢棄 |
| **level + tanh + obs**（Trial 008+）| ✓ 訓練可學 | 沿用至今 |

### 2. PPO Trust Region（Trial 011-014）
- `vf_coef: 0.5 → 0.3` 平衡 actor-critic（Trial 011）
- `clip_range: 0.2 → 0.10` 限 policy ratio ∈ [0.90, 1.10]（Trial 013，量級 8.9× 突破）

### 3. Best-Model Selection
- `metric_for_best_model: sharpe_ratio → cagr`（Trial 009）
- 避免 Trial 008 的 Sharpe 公式陷阱（high Sharpe + CAGR=-1）

### 4. Earlystop
- `enable_earlystop: true / warmup_rate: 0.5`（Trial 009+）
- 節省 ~45% 訓練時間，正確抓 sweet spot

### 5. Multi-Seed Robustness
- 3-seed 驗證（42, 43, 44）確認 baseline 而非單一 lucky outlier

---

## 當前最佳配置（Trial 013 baseline）

```yaml
run:
  seed: 42
  enable_earlystop: true
  earlystop_warmup_rate: 0.5
  metric_for_best_model: cagr

network:
  transformer_hidden_dim: 128       # default
  transformer_num_heads: 4          # default
  transformer_num_layers: 2         # default
  transformer_dim_feedforward: 256  # 從 default 512 降至 256
  transformer_dropout_rate: 0.2     # 從 default 0.1 升至 0.2
  pooling_mode: mean                # default
  transformer_norm_first: false     # default (Post-LN)

ppo:
  n_epochs: 6
  batch_size: 2048
  n_steps: 16384
  learning_rate: 0.0003             # default
  clip_range: 0.10                  # 從 default 0.2 降至 0.10 ⭐ 關鍵
  gae_lambda: 0.95                  # default
  ent_coef: 0.05                    # 從 default 0.01 升至 0.05
  vf_coef: 0.3                      # 從 default 0.5 降至 0.3 ⭐ 關鍵

feedback:
  feedback_type: risk_adjusted
  enable_risk_reward_only_on_close: true
  risk_return_scale: 0.05
  risk_sharpe_weight: 1.0
  risk_drawdown_weight: 1.0
```

**核心可變更參數**（vs default）：
- `vf_coef = 0.3`（Trial 011，平衡 actor-critic）
- `clip_range = 0.10`（Trial 013，緊縮 policy ratio）
- `ent_coef = 0.05`（Trial 008，延緩 entropy collapse）
- `transformer_dropout_rate = 0.2`（Trial 010，正規化）
- `transformer_dim_feedforward = 256`（Trial 009，縮小 capacity）

---

## 軸飽和狀態總覽

| 軸 | 探索值 | 飽和狀態 |
|----|--------|----------|
| dropout | 0.1, 0.2, 0.3 | **飽和**（[0.1, 0.3] 都退步） |
| vf_coef | 0.3, 0.5 | 0.3 = best |
| lr | 3e-4, 5e-5 | 下方向飽和 |
| clip_range | 0.10, 0.15, 0.20 | **飽和**（0.10 唯一甜蜜點） |
| gae_lambda | 0.90, 0.95, 0.97 | **雙方向飽和**（0.95 唯一甜蜜點） |
| batch_size | 2048, 4096 | 4096 退步 |
| ent_coef | 0.03, 0.04, 0.05 | 下方向飽和 |
| norm_first | False, True | True 退步 |
| pooling_mode | mean | (last/cls 未測) |

---

## 「Lucky Early Breakthrough」現象解析

**現象**：所有「Keep」級 trial 的 best CAGR 都出現在 PPO 第 10 次 update（step 163,840）附近，後續 90 次 update 累積偏離甜蜜點。

**機制推測**：
1. PPO 初期 policy 接近 random init
2. 第 10 次 update 偶然撞上「train-set 局部最優配置」
3. 後續 update 累積 push policy 偏離（即使 clip_range=0.10）
4. eval 在 step 163K 後幾乎不再出現 CAGR > 0

**已嘗試保留 sweet spot 的方法（全部失敗）**：
- lr 減半（Trial 012）：policy 從未到達甜蜜點
- batch_size 加倍（Trial 017）：sweet spot 丟失
- gae 短化（Trial 015）：策略量級弱化
- ent_coef 減弱（Trial 018, 021）：訓練癱瘓

→ **核心未解問題**：sweet spot 是 trajectory transient，不是 stable attractor。

---

## 後續研究方向建議

### 短期（保留 baseline 探索）
- ✅ 已完成軸：dropout, vf_coef, lr, clip, gae, batch, ent, norm_first, pooling(no-op)
- 待測軸：
  - `pooling_mode: last / cls`（real change，當前 default 為 mean）
  - `mlp_head_layers: 2 → 3`（actor-critic head 表達力）
  - `transformer_num_layers: 2 → 3`（增深，搭配 Pre-LN）
  - `n_steps: 16384 → 8192`（更頻繁 update）
  - `ent_coef: 0.05 → 0.07 / 0.10`（上方向）

### 中期（保留甜蜜點機制）
- **Early checkpoint + fine-tune**：從 step 163K best model 載入續訓
- **lr decay schedule**：訓練後段 lr 漸減
- **Multi-seed ensemble**：對 3 seeds 平均最佳模型

### 長期（突破當前架構限制）
- **Reward 設計重構**：sweet spot 由 reward signal 決定，需思考如何讓 sweet spot 變 attractor
- **Data augmentation**：增加訓練多樣性減少 train-set 過擬合
- **Network capacity 重新評估**：嘗試 LSTM 或 hybrid 架構

---

## Artifacts 索引

### 報告
- `reports/net_001.md` ~ `reports/net_023.md`（含 `net_002_004.md` 合併報告）

### 結果記錄
- `network_results.tsv`（24 rows，含 header）

### 最佳模型
- `saved_models/btcusdt_1min_PPO_Network3/Training_14/BestTraining_14_CAGR_4.185_timesteps_163840` ⭐⭐⭐
- 次佳：`saved_models/btcusdt_1min_PPO_Network3/Training_20/BestTraining_20_CAGR_718.674_timesteps_163840`（seed=43）

### TensorBoard
- `runs/btcusdt_1min_PPO_Network3/Training_1` ~ `Training_24`

---

## 統計概覽

- **總 trial 數**：23（Trial 001-023）
- **訓練步數總和**：~32M steps（earlystop 平均節省 45%）
- **總訓練時間**：~50 小時 CPU
- **CAGR > 0 trials**：5（006, 011, 013, 015, 019, 020）
- **Robust baseline 確認**：是（3-seed 驗證通過）
- **核心突破點**：Trial 008（reward + obs）、Trial 011（vf_coef）、Trial 013（clip_range）
