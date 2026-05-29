# Research Tree — btcusdt_1min_nocost campaign

## 背景

承接 [autoresearch/btcusdt_1min_combined_v2/reports/bug_001.md](../../autoresearch/btcusdt_1min_combined_v2/reports/bug_001.md) §22 4-trial sweep 結構性結論：cv2 + BTC 1MIN @ 50× 跨 4 個獨立維度（reward shaping / risk / symbol / leverage）皆無法突破 CAGR ≤ 0。L-CV2-D11 並指出「低 leverage + cv2 觸發 over-trading，cost 累計反而導致破產」。

本 campaign 切到 long_short env_mode 並**移除 trading_cost**（0.0005 → 0.0），驗證：
- 是否 `trading_cost` 累積是 CAGR ceiling 主因
- 若 cost=0 仍 CAGR < 0 → 確診 reward landscape 本身的 anti-signal 學習方向（與 L-D12 一致）
- 若 cost=0 後 CAGR > 0 → 證明 cost 是隱性 ceiling，cv2 / risk_adjusted 本身可用，後續可探索 cost-aware reward shaping

## Decision Graph

```
[001 baseline_nocost]                                            ◐ Baseline
 │  觸發：bug_001 §22 closed_with_partial_fix；cv2 跨 4 維度 CAGR ≤ 0；L-CV2-D11 指 cost 累計為破產主因
 │  假設 H-NC1：trading_cost=0 + long_short + bankruptcy=-2 可突破 CAGR<0 ceiling
 │  Action：env_mode long_short / cost=0 / bp=-2 / v2 + baseline.md §A 冠軍
 │  Outcome：earlystop @491K；best @327K: Sortino+32.9 / CAGR-0.5 / WR 0.47；final WR 0.505 但 trades 2321 / CAGR-1.0
 │  學到 → L-NC01：trading_cost=0 未解 over-trading（trades 688→2321），cost 是症狀放大器非 root cause
 │
 ├── [002 lock_in_bonus 0 → 0.2 (no-op)]                         ✗ Void
 │     │  觸發：(誤判) 以為 default=0
 │     │  廢棄理由：params.py default 已是 0.2，與 001 bit-identical
 │     │  學到 → L-NC02：planning 必查 params.py default
 │     └── （無延伸）
 │
 ├── [003 lock_in_bonus 0.2 → 0.0]                                ✗ Refine
 │     │  觸發：001 final eval over-trading；探索 lock-in 軸反向
 │     │  Outcome：Sortino 32.9→6.3 (-81%)、WR 0.468→0.448、CAGR -0.5 (持平 ceiling)
 │     │  廢棄理由：全面退步；lock_in=0.2 是甜蜜點
 │     │  學到 → L-NC03：lock_in 軸對 CAGR ceiling 無變因但對訓練穩定度敏感
 │     └── （不延伸）
 │
 ├── [004 drawdown_weight 1.0 → 0.5]                              ✗ Refine
 │     │  Outcome：Sharpe 2.20→-4.29、Trades 722→987、CAGR -0.5 持平
 │     │  廢棄理由：critic collapse + over-trading 惡化
 │     │  學到 → L-NC04：drawdown_w 雙向飽和 1.0（合併 baseline L-D11）
 │     └── （不延伸）
 │
 └── [005 gate=true → false]                                      ◐ Refine (qual. breakthrough)
        │  Outcome：**CAGR 首次 escape -0.5 → 0.000**（break-even attractor）
        │           Sharpe 2.20→0, Sortino 32.9→0（L-V01-ext pattern）
        │           Trades 688→156, MDD 0.91→0.83
        │  學到 → L-NC05：gate=false 是真實 regime switch；CAGR ceiling 第一次裂痕
        │
        ├── [006 hold_decay 0.7 → 0.9]                            ✗ Refine
        │     │  Outcome：best CAGR 0→-1.0 退步; final CAGR=0/WR 0.515/Trades 55
        │     │  廢棄理由：趨勢方向不利（合 baseline L-A1 minute-level h30 為甜蜜點）
        │     │  學到 → L-NC06：BTC 1MIN gate=false path 不偏好長 trend
        │     └── （不延伸）
        │
        ├── [007 hold_decay 0.7 → 0.5]                            ✗ Noise
        │     │  Outcome：同 break-even attractor (0/0); MDD 0.830→0.816; Trades 156→18.5
        │     │  學到 → L-NC07：hold_decay 軸雙向飽和
        │     └── （不延伸）
        │
        └── [008 enable_earlystop false (full 3M)]                ◐ Keep(pending sanity)
                │  Outcome：Sortino 292 (L-D09 artifact); CAGR -0.5 ceiling 仍存在; 005 break-even 是 earlystop 偶然
                │  學到 → L-NC08：CAGR ceiling 跨 gate 路徑 + 訓練長度 都成立（結構性）
                │
                └── [009 sanity seed=123 500K]                    ✗ Sanity FAILED → STOP
                        │  Outcome：Sortino 292→11 (-96%), Sharpe 3.38→2.28; CAGR -0.5 同
                        │  廢棄理由：trial 008 Sortino 是 seed=42 偶然 spike → 008 改判 Noise
                        │  Campaign STOP (_common.md §9)
                        │  學到 → L-NC09：cv2/sortino CAGR -0.5 ceiling 跨 seed 穩定確診

⬛ Campaign STOP at trial 009. 詳見 final_report.md.
```

## Lesson 索引

| ID | 通則 | 來源 |
|----|------|------|
| L-NC01 | `trading_cost=0` 未解 cv2 風格 reward landscape 的 over-trading（best→final trades 688→2321）；cost 是 L-CV2-D11 症狀放大器非 root cause。意味 H-NC1（cost 是 CAGR ceiling 主因）部分被推翻——cv2/sortino 共享同一 anti-signal 訊號層 bug | 001 |
| L-NC02 | planning trial 前必查 `modules/params.py` default + `configs/*.yaml` override，不可僅憑 baseline.md（A-3 未列 lock_in_bonus default=0.2 是漏項） | 002 |
| L-NC03 | `risk_lock_in_bonus` 0.0 vs 0.2：CAGR ceiling -0.5 不變但 Sortino/WR/穩定度全部退步；0.2 default 是 nocost+long_short+sortino 配置下的甜蜜點 | 003 |
| L-NC04 | `risk_drawdown_weight` 下調 0.5 在 nocost 配置下 Sharpe collapse + over-trading 惡化；合併 baseline L-D11（↑3.0 同樣破壞）→ drawdown_w **雙向飽和於 1.0** | 004 |
| L-NC05 | `enable_risk_reward_only_on_close=false` 在 nocost+long_short 首次打破 cv2/sortino CAGR -0.5 ceiling（停在 0.0 break-even）；EMA path 抑制過度交易 (Trades 688→156)；reward regime gate 是 cv2/sortino 真正的結構性分歧點 | 005 |
| L-NC06 | `risk_hold_decay 0.9` 在 BTC 1MIN gate=false path 退步；與 baseline L-A1（h30 為甜蜜點）一致——minute-level 不偏好長 trend | 006 |
| L-NC07 | `risk_hold_decay` 軸雙向飽和（0.5/0.7/0.9 同 break-even attractor，0/0 metric）；瓶頸不在 EMA decay 參數 | 007 |
| L-NC08 | 005 的 CAGR=0 escape 在 full 3M 訓練下被推翻——earlystop @327K 偶然落在 break-even 點；給滿訓練預算後 CAGR 回到 -0.5。確認 cv2/sortino CAGR ceiling 跨 gate 路徑 + 跨訓練長度 都成立（結構性）。Sortino 292 是 L-D09 artifact | 008 |
| L-NC09 | trial 008 Sortino 292 → seed=123 sanity 11 = -96%——sortino metric 在 CAGR<0 regime 對單 seed sub-window 隨機性極敏感（與 baseline L-CV2-D09 同型）；formula improvement +2.59 與 trading-real failure (CAGR -0.5) 完全解耦——L-D09 跨 campaign 再確認 | 009 |

## Lesson 索引

（待 trial 001 完成後填）

## 父層 Lesson 繼承（baseline.md §C）

- L-D12: $1995 終態是 direction-prediction collapse，非 liquidation ceiling
- L-CV2-D10: cv2 CAGR ≤ 0 ceiling 跨 BTC/ETH × 10/50 lev 成立（架構性）
- L-CV2-D11: 低 leverage + cv2 → over-trading + cost 累計破產
- L-V01-ext: ratio-type best-model metric 在 CAGR<0 regime 偏 Hold-bias（→ 已用 sortino_ratio + earlystop 對應）
- L14: `risk_return_scale=0.05` 為 BTC 1MIN 唯一甜蜜點
- L-D09: best-Sharpe step 回填指標可能虛高；交叉看 total_assets_max 時序 + CAGR + WR
