# Phase 0b — FOMC 當時間錨：波動 / 順勢 / 避開（BTCUSDT）

> `tools/fomc/vol_study.py` | n=62 事件 | 不使用決議內容 | round-trip=14bps

## Q1 — FOMC 後是否穩健噴波動？

RV = Σ|1min log return|（bps）。post=[t0,t0+W]，pre=[t0−W,t0] 為同日控制；
baseline = 隨機非-FOMC 日同時刻（permutation, B=2000）。

| W (min) | post RV median | pre RV median | post/pre | post/baseline | %events post>baseline |
|---|---|---|---|---|---|
| 15 | 188 | 123 | 1.53× | 2.47× | 82% |
| 30 | 313 | 234 | 1.34× | 2.06× | 79% |
| 60 | 605 | 404 | 1.50× | 1.99× | 81% |
| 120 | 1172 | 783 | 1.50× | 1.88× | 77% |

## Q2 — 順著已實現初始突破方向，後續可否獲利？

s = sign(return[t0,t0+k1])（已實現方向，非決議）；r_sub = return[t0+k1,t0+k2]；
signed = s·r_sub（bps）。>0=momentum 可順勢；<0=reversion 可反做。net = |signed| − 14bps。

| k1→k2 (min) | signed mean | median | %pos | net(mean−14) | 去20/21 mean | 去20/21 median | 去20/21 %pos |
|---|---|---|---|---|---|---|---|
| 5→60 | +17.0 | -6.8 | 47% | +3.0 | -12.1 | -9.4 | 42% |
| 5→120 | -18.6 | -7.3 | 47% | +4.6 | -49.9 | -24.3 | 40% |
| 15→60 | +31.8 | +6.3 | 55% | +17.8 | +16.2 | -0.9 | 49% |
| 15→120 | +23.2 | +11.7 | 60% | +9.2 | +11.4 | +5.6 | 56% |
| 30→120 | +5.7 | +4.7 | 53% | -8.3 | -8.3 | -1.5 | 49% |

## Q3 — FOMC 窗是否「均值≈0、波動高」→ 該避開？

比較 [t0,t0+120] 報酬分布 vs 全樣本同長度窗。Sharpe-like = mean/std（單位 bps）。

| 集合 | n | mean bps | std bps | Sharpe-like | %pos |
|---|---|---|---|---|---|
| FOMC 窗 [0,+120m] | 62 | +26.3 | 199 | +0.132 | 58% |
| 全樣本 120m 窗 | 5000 | +0.7 | 110 | +0.006 | 51% |

FOMC 窗 std / 全樣本 std = **1.80×**（>1 = FOMC 窗波動更高）。

## 解讀 / Decision — **波動穩健、方向不可交易 → 結論是「避開」非「順勢」**

對應使用者三問：

1. **「FOMC 後會不會有波動？」→ 穩健 YES。** post RV = baseline 的 1.88–2.47×，
   77–82% 事件噴（非離群）。這是本研究線唯一跨 regime 穩健的事實。
2. **「順著波動能否有利可圖？」→ NO（Q2）。** 條件於已實現初始突破方向，最佳 15→120min
   signed median +11.7、%pos 60%，但去 2020–21 後 mean 11.4 < 14bps 成本、median +5.6≈噪音；
   其他窗 %pos 47–53%、去牛市翻負。**突破方向不可靠續走 → 波動是噪音波動，非趨勢波動。**
3. **「避開波動後是否有可預測性？」→ 避開的價值是純風險縮減，非解鎖 alpha。**
   FOMC 窗 std=1.80×、均值去牛市為 **−19.5bps**（見 phase0_event_study §3.5）→ 高變異 + 零可
   預測方向 + 負期望（ex-bull）。go-flat 移除這些分鐘 → 改善風險調整後報酬，但不產生新預測力。

### Verdict
- FOMC 在 BTC 上是 **risk feature，不是 alpha feature**。可交易機制只剩「FOMC 窗強制空手」
  的風險 overlay（形同 `action_masks.py` Rule A 的 settlement 窗強平），**不**復活 FOMC 為 edge 來源。
- 「順勢突破」與 Phase 0「方向反應」同樣 regime-fragile，雙雙封死。

### 下一步候選
- **(B0) FOMC-blackout 風險 overlay**（最廉價可落地）：在 env 加「聲明 t0−w ~ t0+W 強制空手」
  mask，Phase 1 A/B 比 baseline vs +blackout 的 net Sharpe。預期：小幅風險改善（62 窗/7 年，
  絕對量小），但機制 regime-robust，是本線唯一站得住的產物。
- 期望管理：此 overlay 不會「靠 FOMC 賺錢」，只避免被 FOMC whipsaw 扣分；在 v5 已證 baseline
  本身 edge<成本的前提下，其邊際價值有限。
- 若要找真正 alpha，仍須回 cross-asset 連續 macro（DXY/殖利率/funding）或 Tier 1 新模態。
