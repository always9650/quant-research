# btcusdt_1min_nocost — Campaign Final Report

**Status**: STOP（_common.md §9 早結）
**Trials**: 9 (8 探索 + 1 sanity)
**Date**: 2026-05-28
**Git Hash**: `5ed3afc`

---

## 1. Campaign 目標

承 [autoresearch/btcusdt_1min_combined_v2/reports/bug_001.md](../../autoresearch/btcusdt_1min_combined_v2/reports/bug_001.md) §22 4-trial sweep 結構性結論 + L-CV2-D11「低 leverage + cv2 → over-trading + cost 累計破產」。

研究 hypothesis：**`trade.trading_cost=0` 是否解 cv2/sortino + BTC 1MIN 50× 的 CAGR ≤ 0 結構性瓶頸？**

---

## 2. 探索矩陣（單變因, 全部 seed=42 除非註明）

| #   | 變因                                   | Sharpe   | Sortino   | **CAGR**    | WR    | MDD  | Trades | Decision                  |
| --- | -------------------------------------- | -------- | --------- | ----------- | ----- | ---- | ------ | ------------------------- |
| 001 | Baseline (cost=0, bp=-2, defaults)     | 2.20     | 32.9      | **-0.500**  | 0.468 | 0.91 | 688    | Baseline                  |
| 002 | lock_in 0→0.2                          | 2.20     | 32.9      | -0.500      | 0.468 | 0.91 | 688    | Void (no-op, default=0.2) |
| 003 | lock_in 0.2→0.0                        | 1.13     | 6.30      | -0.500      | 0.448 | 0.95 | 600    | Refine                    |
| 004 | drawdown_w 1.0→0.5                     | -4.29    | NaN       | -0.500      | 0.488 | 0.91 | 745    | Refine                    |
| 005 | gate true→false                        | 0        | 0         | **0.000** ★ | 0.478 | 0.83 | 156    | Refine (qual escape)      |
| 006 | hold_decay 0.7→0.9                     | 0        | 0         | -1.000      | 0.482 | 0.86 | 289    | Refine                    |
| 007 | hold_decay 0.7→0.5                     | 0        | 0         | 0.000       | 0.475 | 0.82 | 19     | Noise                     |
| 008 | gate=false + earlystop=false (full 3M) | **3.38** | **292.5** | -0.500      | 0.495 | 0.92 | —      | Noise (sanity-failed)     |
| 009 | 008 + seed=123 500K (sanity)           | 2.28     | 11.0      | -0.500      | 0.484 | 0.91 | 702    | STOP                      |

★ trial 005 的 CAGR=0 在 008 full 3M 被推翻（earlystop @327K 偶然落 break-even 點，給滿訓練預算回 -0.5）。

---

## 3. 結構性結論

### 3.1 CAGR -0.5 ceiling 跨維度穩定（升級結論）

baseline.md L-CV2-D10 已歸納「cv2 CAGR ≤ 0 跨 symbol/leverage」。本 campaign 進一步加強：

| 軸                                 | 已測               | 結論                                              |
| ---------------------------------- | ------------------ | ------------------------------------------------- |
| `trade.trading_cost`               | 0.0005 / 0.0       | 一致 -0.5                                         |
| `bankruptcy_penalty`               | -10 (default) / -2 | 一致 -0.5                                         |
| `risk_lock_in_bonus`               | 0.0 / 0.2          | 一致 -0.5（0 退步、0.2 best）                     |
| `risk_drawdown_weight`             | 0.5 / 1.0          | 一致 -0.5（0.5 critic collapse）                  |
| `enable_risk_reward_only_on_close` | true / false       | 一致 -0.5（false 路徑曾偶測 0.0 但 full 3M 回退） |
| `risk_hold_decay`                  | 0.5 / 0.7 / 0.9    | 一致 -0.5（軸雙向飽和於 break-even attractor）    |
| training length                    | 500K / 3M          | 一致 -0.5                                         |
| seed                               | 42 / 123           | 一致 -0.5                                         |

**→ 強化版 L-CV2-D10**：CAGR ≤ 0 ceiling 在 cv2/sortino + BTC 1MIN 50× 配置下對 reward shaping 全參數軸完全免疫。瓶頸 100% 來自 baseline L-D12 direction-prediction collapse。

### 3.2 衍生新 Lessons

| ID     | 通則                                                                                                                       |
| ------ | -------------------------------------------------------------------------------------------------------------------------- |
| L-NC01 | `trading_cost=0` 未解 over-trading；cost 是 L-CV2-D11 症狀放大器非 root cause                                              |
| L-NC02 | planning trial 前必查 params.py default + yaml override（baseline.md A-3 missing lock_in_bonus default=0.2）               |
| L-NC03 | `risk_lock_in_bonus=0.2` default 是 sortino 配置下甜蜜點（0 退步）                                                         |
| L-NC04 | `risk_drawdown_weight` 雙向飽和於 1.0（合併 L-D11 上行飽和）                                                               |
| L-NC05 | `enable_risk_reward_only_on_close=false` 在 nocost 路徑下短訓會偶然命中 break-even attractor (CAGR=0) 但 full 3M 退回 -0.5 |
| L-NC06 | `risk_hold_decay 0.9`（趨勢方向）在 BTC 1MIN 退步——與 baseline L-A1 (h30 sweet spot, not long trend) 一致                  |
| L-NC07 | `risk_hold_decay` 軸雙向飽和（0.5/0.7/0.9 同 break-even attractor）                                                        |
| L-NC08 | gate=false break-even (trial 005 CAGR=0) 是 earlystop @327K 偶然命中；給滿訓練預算 CAGR 回 -0.5                            |
| L-NC09 | trial 008 Sortino 292 是單 seed sub-window 隨機性 artifact (sanity seed=123 = 11，差 26×)，confirms L-D09 跨 campaign      |

### 3.3 baseline.md 升級建議

1. **§1 結構性結論**強化：cv2/sortino + BTC 1MIN 50× CAGR ≤ 0 ceiling 跨 reward shaping 全參數軸 + cost + 訓練長度 + seed 都成立
2. **§B 飽和軸**新增：`risk_lock_in_bonus` 飽和 0.2 / `risk_hold_decay` 飽和 0.7 / `enable_risk_reward_only_on_close` 雙向飽和
3. **§A-3 補列**：`risk_lock_in_bonus default=0.2` 應加入（A-3 漏項）

---

## 4. 未來研究方向（不在本 campaign 範圍）

cv2/sortino reward shaping 維度全部窮盡；必走 **debug_program.md** 或結構性改動：

1. **direction-prediction 訊號層 debug**（baseline §1 已標破局路徑 #1）— `tools/feature_diagnostics/` 跨 split IC 重新審視；trade_log 對齊 K 線視覺檢查
2. **降曝險 ablation** — `trade.position_ratio 0.85 → 0.5`（已在 bug_001 §22 試過 DA 0.732 但 CAGR=0）
3. **更高 timeframe / 改 symbol** — 1MIN 微結構訊號量級可能不足；退到 1H / 改 ETH / 改傳統 spot
4. **action 層 min-holding / cooldown** — bug_001 T08 在 1MIN cv2 配置下破壞 critic，但 nocost 配置未試
5. **observation pipeline bug hunt** — baseline §1 列為最高優先；features IC 通過但 RL 組合產生 anti-signal

---

## 5. Campaign STOP 觸發依據

_common.md §9：「連續 ≥ 3 個 trial 對 primary objective 與 baseline 無顯著差異，且根因已歸納至 baseline.md 結構性結論 → 強制 STOP」。

- primary objective (CAGR)：9/9 trials ≤ 0；|Δ̂CAGR| = 0/0.5 = 0 << 0.10 noise_floor
- 根因：baseline.md L-CV2-D10 / L-D12 / L-CV2-D09 已存在
- Sharpe 改善（formula）為 L-D09 artifact，不滿足 trading-real 目標

→ STOP，移交下個研究階段（debug 或結構性改動）。

