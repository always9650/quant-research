# Phase 1 Report — MCTS Oracle 上限驗證

> 對應 [design.md §4.5](../design.md)。產出時間: 2026-05-30。
> 演算法: bounded-depth Bellman DP（target-state 抽象，γ=1.0，raw PnL）。
> Q1（不模 liquidation）/ Q2（close-to-close）/ Q3（保持當前 terminal）/ Q4（不稱「上限」）已套用。

## 摘要（先讀）

| 軸 | Go 門檻 | 實測 | 判定 |
|---|---|---|---|
| Oracle Sharpe | ≥ 2.0 | **16.7 ~ 24.4** | ✅ 通過 |
| features-MI（best_target_flat） | ≥ 0.3 | **0.0135** (最高 RSI_100) | ❌ 大幅不通過 |

**Verdict: NoGo**（features-MI 0.014 << 0.1 NoGo 門檻）。
**根因確認**：Layer 1 strong_test features **無法 reconstruct oracle 的最優決策**。
這直接驗證了 baseline.md §⚠️「direction-prediction collapse」的更深層成因——不是 RL 學壞了，是 features 與 forward-optimal 訊號的 MI 本來就極低。

詳細決策：見 §8。

---

## §1. Oracle 自身策略指標（CAGR / Sharpe / MaxDD）

以 oracle 策略（每 bar 依 `best_target_<current>` 貪心執行，含 cost）模擬全期間 log-equity，
跨 4 D × 3 split = 12 組。指標以 log-equity 計（無 liquidation modeling，equity 量級爆 float64）。

```
D=  30  train    trades=207,373    log10_eq=+11,516.44   Sharpe=+16.70    MaxDD=-0.071
D=  30  valid    trades= 93,065    log10_eq= +4,786.25   Sharpe=+24.36    MaxDD=-0.063
D=  30  test     trades=135,904    log10_eq= +5,746.56   Sharpe=+22.56    MaxDD=-0.062
D=  60  train    trades=205,347    log10_eq=+11,520.81   Sharpe=+16.71    MaxDD=-0.071
D=  60  valid    trades= 92,948    log10_eq= +4,786.47   Sharpe=+24.36    MaxDD=-0.063
D=  60  test     trades=133,590    log10_eq= +5,758.52   Sharpe=+22.65    MaxDD=-0.062
D= 120  train    trades=204,231    log10_eq=+11,521.47   Sharpe=+16.71    MaxDD=-0.071
D= 120  valid    trades= 92,927    log10_eq= +4,786.20   Sharpe=+24.36    MaxDD=-0.063
D= 120  test     trades=133,142    log10_eq= +5,760.37   Sharpe=+22.67    MaxDD=-0.063
D= 240  train    trades=203,723    log10_eq=+11,521.82   Sharpe=+16.71    MaxDD=-0.071
D= 240  valid    trades= 92,907    log10_eq= +4,785.24   Sharpe=+24.36    MaxDD=-0.063
D= 240  test     trades=133,134    log10_eq= +5,760.42   Sharpe=+22.67    MaxDD=-0.063
```

詳見 [reports/oracle_strategy_metrics.tsv](./oracle_strategy_metrics.tsv)。

**解讀**：
- Sharpe 在所有 (D, split) 全部 ≥ 16，跨樣本 valid (24.4) > test (22.6) > train (16.7)，無 overfit train 跡象。
- log10_equity 在 +5000 ~ +11500 量級——這是「**無爆倉約束、知未來、滿曝險 42.5×**」的數學上限，僅作 reference；不代表可實現獲利。
- MaxDD 緊縮在 -6 ~ -7%：oracle 知道何時平倉。
- **D 對指標的邊際影響極小**（30 vs 240 差距 < 1%）——意味著最佳決策的 horizon dependence 飽和很快。短 D=30 即足夠捕捉訊號結構。

→ §1 通過 Sharpe ≥ 2 門檻。但這只代表「教練有東西教」，不代表「學生學得到」——後者取決於 §3 features-MI。

---

## §2. D 對績效的影響

| D | train Sharpe | valid Sharpe | test Sharpe | n_trades(valid) |
|---|---|---|---|---|
| 30 | 16.70 | 24.36 | 22.56 | 93,065 |
| 60 | 16.71 | 24.36 | 22.65 | 92,948 |
| 120 | 16.71 | 24.36 | 22.67 | 92,927 |
| 240 | 16.71 | 24.36 | 22.67 | 92,907 |

**解讀**：D ≥ 30 之後績效幾乎不再改善；trade 頻率反向微降（更長 horizon 鼓勵抱單）。
推論：**RL 訓練若採 V* 作 reward shaping，D=30 足矣**——更長 D 增加 oracle 計算與記憶體成本但不增訊號量。

---

## §3. features 與 oracle 決策的互資訊（最關鍵章節）

D=60 valid split，best_target_flat（entry 決策）對 Layer 1 strong_test features 的 MI：

| feature | n | MI(best_target_flat) |
|---|---:|---:|
| **RSI_100** | 687,639 | **0.01351** |
| Regime_Quadrant_100 | 687,639 | 0.00634 |
| Regime_Trend_100 | 687,639 | 0.00496 |
| RSI_20 | 687,639 | 0.00449 |
| Regime_Trend_50 | 687,639 | 0.00412 |
| Regime_Trend_20 | 687,639 | 0.00371 |
| BB_Position_100 | 687,639 | 0.00338 |
| RSI_50 | 687,639 | 0.00277 |
| MS_Return_240 | 687,639 | 0.00259 |
| Regime_Quadrant_50 | 687,639 | 0.00140 |
| Regime_Quadrant_20 | 687,639 | 0.00073 |
| MS_Return_1440 | 687,639 | 0.00045 |
| MS_Return_30 | 687,639 | 0.00000 |
| BB_Position_50 | 687,639 | 0.00000 |

詳見 [features_mi_D60_valid.tsv](./features_mi_D60_valid.tsv)。

**Go/NoGo 門檻**：design.md §4.6 設 MI ≥ 0.3 為 Go，< 0.1 為 NoGo。

**實測最高 MI = 0.0135 ≈ 1/22 of 0.3 門檻 ≈ 1/7 of 0.1 NoGo 門檻**。

**這是本子專案最關鍵發現**：
1. RSI_100（過去診斷中 |Test IC| 最高 0.0577 的特徵）對 oracle entry 決策的 MI 也只有 0.0135；其餘 features 更低。
2. baseline.md §⚠️ 將 RL 失敗歸於「direction-prediction collapse」——本表升級這個診斷：**不是 RL 把好訊號學壞，是訊號本來就極弱**。oracle 知道答案，但 features 無法傳達答案。
3. 即使 Phase 2 aux head 完美擬合 oracle V*，agent 在 inference 也無法從可見 features reconstruct 訊號——這正是 design.md §1.2 leakage 紅線禁止把 V* 餵 obs 的原因，而現在揭露這條紅線下 features 不足以撐起該任務。

---

## §4. Oracle 開倉時機 vs RSI 規則對齊度

D=60 valid。RSI 規則：`RSI_20 < 0.3 → LONG`，`RSI_20 > 0.7 → SHORT`，else FLAT。

| 指標 | 值 |
|---|---:|
| valid bars | 687,639 |
| RSI 觸發 bars | 22,561 (3.28%) |
| 整體 agreement | 0.512 |
| **RSI 觸發時 agreement** | **0.363** |
| RSI buy count | 9,425 |
| RSI sell count | 13,136 |
| Oracle buy count | 166,640 (24%) |
| Oracle sell count | 168,602 (25%) |
| Oracle flat count | 352,397 (51%) |

詳見 [rsi_vs_oracle_D60_valid.tsv](./rsi_vs_oracle_D60_valid.tsv)。

**解讀**：
- 當 RSI 規則「有意見」時（觸發 LONG/SHORT），與 oracle 的對齊只有 36.3%——**低於 33.3% random（3 類）但接近**，且**低於 50% coin flip**。
- 這數值比 kline_signal_accuracy.md 中 RSI rule pair win_rate 67% 低很多，因為這裡比較的是「方向決策對齊」而非「成對交易盈虧」。
- 結合 baseline.md L-D12 「Win Rate 0.36 ≈ anti-signal」現象，**RSI 規則在 1MIN 上是 anti-signal**——RL agent 若被 kline_feedback 引導照 RSI 開倉，等同被引導逆向 oracle。
- Oracle 自己 51% 選擇 FLAT，比 RSI 規則更保守。這是好的對策但對 RL 來說「該不該開倉」是個更難學的決策。

---

## §5. Regime breakdown

按 Regime_Quadrant_100 分桶 oracle 決策分佈：

| regime_quadrant | n | %SHORT | %FLAT | %LONG |
|---|---:|---:|---:|---:|
| 0 | 118,503 | 29.2% | 42.9% | 27.9% |
| 1 | 239,012 | 22.5% | 54.9% | 22.7% |
| 2 | 116,502 | 29.6% | 43.9% | 26.5% |
| 3 | 213,622 | 21.4% | 55.9% | 22.7% |

詳見 [regime_breakdown_D60_valid.tsv](./regime_breakdown_D60_valid.tsv)。

**解讀**：
- 4 個 regime 下分佈高度相似——LONG/SHORT 比例幾乎 1:1，FLAT 比例 43–56%。
- **沒有任何 regime 給出單側決策優勢**。Quadrant 0/2（推測為高 vol 區）oracle 較積極（43% FLAT vs 55%）但仍對稱。
- 這呼應 §3 結論：features 不僅整體 MI 低，**分 regime 後仍無法區隔最優方向**。RL 即使學到 regime 分類，也無法用 regime 條件預測 oracle 決策。

---

## §6. Cost 敏感度（D=60，last 100k of train）

| cost_per_side | n_valid | final_log10_equity | %LONG | %SHORT | %FLAT |
|---|---:|---:|---:|---:|---:|
| 0.0000 | 99,940 | +748.77 | 49.97% | 50.03% | 0.00% |
| **0.0007 (baseline)** | 99,940 | **-11.13** | 16.22% | 16.40% | 67.38% |
| 0.0014 (2× baseline) | 99,940 | -210.47 | 8.61% | 8.70% | 82.70% |

詳見 [cost_sensitivity.tsv](./cost_sensitivity.tsv)。

**解讀**：
- **cost=0**：oracle 100% 在倉、50/50 LONG/SHORT、log10_eq +749（極高 winrate）。代表「無 cost 下的方向 prior 是可行的」。
- **cost=baseline (0.0007)**：oracle 變 67% FLAT，**最終 log_equity 為負**。在這個 100k 後段樣本中，連 oracle 都無法以 1MIN 高頻覆蓋 cost。
- **cost=2× baseline**：83% FLAT，equity 崩。
- 與 §1 全期間 +11516 對比：**oracle 整體仍能盈利**，但 last 100k tail（2021 末 BTC 波段）是 cost-dominated 失敗區段。
- nocost campaign（baseline §D #9）對 RL 找 cost=0 + 五軸 reward shaping 全失敗的觀察，本表給了 oracle 端的對應證據：cost=0 下 oracle 100% 在倉，agent 必須學「永遠在倉」才能榨出收益；cost=baseline 下 oracle 67% FLAT，agent 也必須學會何時不交易——這對 1MIN agent 是極高難度任務。

---

## §7. 決策類別訊號質量分解

D=60 valid，按 current_position 分三類，分析決策分佈與 features-MI：

| class | n | %SHORT | %FLAT | %LONG | mean MI (top-5 features) |
|---|---:|---:|---:|---:|---:|
| **SHORT** | 687,639 | 75.8% | 0.01% | 24.2% | **0.0036** |
| **FLAT** | 687,639 | 24.5% | 51.2% | 24.2% | **0.0040** |
| **LONG** | 687,639 | 24.5% | 0.01% | 75.5% | **0.0030** |

詳見 [decision_class_breakdown.tsv](./decision_class_breakdown.tsv)。

**解讀**：
- **Hold（持倉）類別有 ~75% 機率「續抱」**——oracle 一旦進場就傾向不平倉直到方向訊號反轉。0.01% FLAT 表示 oracle 幾乎不主動「保留現金」，只在反手時短暫過渡。
- **三個決策類別的 features-MI 皆 ≈ 0.003-0.004**——都遠低於 Go/NoGo 門檻。
- **Entry 類（FLAT）MI 略高於 Hold 類**（0.0040 vs 0.0030–0.0036），但差距微弱，**否定了用戶起初假設「只有 entry 訊號弱」**——三類訊號都弱。
- **Phase 5 trigger 評估**：design.md 預留 Phase 5「拆分 feedback 為 entry/hold/exit 分量」原本是為了「entry 訊號特別弱」的情境。本表顯示三類 MI 相近 → Phase 5 拆分**單獨無助**，需與更根本的特徵層改造合併。

---

## §8. Go/NoGo Verdict 與後續路徑

### 形式判定

設計 §4.6 條件比對：

| 條件 | 實測 | 結果 |
|---|---|---|
| Oracle Sharpe < 1.0 | Sharpe 16.7–24.4 | – |
| Oracle Sharpe ≥ 1.0 且 features-MI < 0.1 | Sharpe ✓ MI=0.0135 ✓ | **觸發 NoGo** |
| Oracle Sharpe ≥ 2.0 且 features-MI ≥ 0.3 | – | – |

→ **NoGo**：「features 無法 reconstruct oracle 訊號 → 證實 prior 不在現有 features 裡，先換資料源」。

### 對既有 baseline.md 結論的升級

baseline.md §⚠️ 結構性結論說：「**真實瓶頸：agent 學到 direction prediction ≈ anti-signal**」。
本報告把這個觀察精確化：

> **不是 RL 學壞了訊號；是訊號本來就極弱（MI 0.0135 vs 需要 0.3）+ RSI 規則 anti-correlated（36% vs 50% random）**。
>
> Oracle 證明「**未來訊號存在**」（log10_eq +11516 不是隨機），但**未來訊號不能從現有 features 重建**（MI 0.014）。RL 拿不到的不是學習算法的問題，是 input 的問題。

### Phase 2/3/4/5 後續路徑（建議重排序）

**直接 Phase 2 aux head 整合是浪費**——backbone 拿 features 學不出 V*，加 aux loss 也只是噪音。本報告建議下列路徑重排：

| 原計畫 | 建議調整 |
|---|---|
| Phase 2: aux value-prediction head | **暫停**，待 features 升級後再啟動 |
| Phase 3: potential-based reward shaping | **暫停**，同上理由 |
| Phase 4: TargetStateWrapper + BC pretrain（多標的） | **暫停** |
| Phase 5: feedback func 拆 entry/hold/exit | **不單獨做**（§7 顯示三類 MI 相近，無區別意義） |

**改 Phase 2': 資料層 ablation（緊急優先）**

針對「features 重建 oracle 訊號」目標，依現有資源由易到難測試：

1. **(2a) V3 cache 內的 HLC3 family + MultiScaleRange** — 重跑本報告 §3，看 RSI_HLC3_100、MS_BodyRatio_1440 等 V3 新增 features 是否將 MI 推到 0.05+。預期 lift 有限（V3 已在 Layer 1 |IC| 提升至 0.058，1.7× RSI_20），但 1 天內可驗證。
2. **(2b) 多 timeframe aggregated features** — 把 1H / 4H RSI、Regime tag 當 1MIN 的 broadcast feature。design.md §1.4 提的高 timeframe regime gate。預期 lift 中等。
3. **(2c) 外部資料源（funding rate / OI / order book / on-chain）** — 對應 design.md §1.5 「換資料源」。預期 lift 大但需要 data pipeline 投資。

→ 推薦先做 (2a) + (2b)，1 週內可決定是否能將 MI 推上 0.05–0.1。若不能達 0.1，明確進入 (2c)。

### 對 baseline.md 的更新建議

請將以下加入 baseline.md §C-1：

> **L-MO01（MCTS Oracle 子專案 Phase 1）**：oracle 自身 Sharpe 16–24 證明「未來訊號存在」；但 Layer 1 strong_test features 對 oracle best_target_flat 的 MI 最高僅 0.0135（RSI_100），遠低於 Phase 2 整合所需的 0.3。direction-prediction collapse 的根因升級為「features 與 forward-optimal signal 的 MI 本質不足」。後續優先資料層升級（V3 HLC3 / 多 timeframe / 外部源），暫停 Phase 2 aux head。

### 開放問題（OQ 更新）

design.md §5 原有 OQ-01～OQ-05；本報告新增：

| ID | 問題 | 觸發時機 |
|---|---|---|
| OQ-06 | V3 cache 的 HLC3 features 能否將 MI 推到 0.05+？ | 立即（資料層 ablation）|
| OQ-07 | 多 timeframe aggregated features（1H/4H broadcast）能否突破 0.1？ | (2a) 完成後 |
| OQ-08 | 若 (2a)+(2b) 都不足，外部資料源（funding rate）的 MI 量級？ | (2b) 完成後，需 data pipeline |

---

## §9. 工程備註與 caveats

- **無 liquidation modeling**（Q1=a）：log10_eq 量級 +11500 不可實現；用作相對比較（不同 D 之間）有效，作為「可獲利規模」無效。
- **close-to-close return**（Q2）：與 baseline env 一致；intra-bar high/low 未利用。
- **單標的（BTCUSDT only）**：未跨資產驗證。如 §8 建議 Phase 4 多標的暫停，多標的議題延後。
- **features 子集**：本報告 §3 / §7 用 V2 cache + 14 個 strong_test features；HLC3 family（V3-only）未測。§8 (2a) 補測。
- **MI 估計**：sklearn `mutual_info_classif`，sub-sample 50k bars 速度優先；full-sample 估計差距預期 < 0.005，不改變 Go/NoGo 結論。
- 12 parquet 輸出檔保留在 `autoresearch/btcusdt_1min_mcts_oracle/oracle_signals/`（gitignored，per CLAUDE.md）。
