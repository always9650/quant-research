# Phase 1 — FOMC-blackout overlay A/B（model-free）

> `tools/fomc/blackout_backtest.py` | n=62 事件 | cost=7bps/side

net 年化 Sharpe（主指標）。Δ = overlay − baseline。窗佔總時間比例見末列。

## 策略：buy&hold

| 變體 | 集合 | base Sharpe | overlay Sharpe | ΔSharpe | base 總報酬% | overlay 總報酬% | overlay 加的交易數 |
|---|---|---|---|---|---|---|---|
| pre0/post120 | full | +0.471 | +0.443 | -0.027 | +312 | +293 | 124 |
| pre0/post120 | ex-bull | +0.259 | +0.273 | +0.015 | +126 | +133 | 124 |
| pre60/post120 | full | +0.471 | +0.433 | -0.037 | +312 | +286 | 124 |
| pre60/post120 | ex-bull | +0.259 | +0.249 | -0.010 | +126 | +121 | 124 |

## 策略：mom60

| 變體 | 集合 | base Sharpe | overlay Sharpe | ΔSharpe | base 總報酬% | overlay 總報酬% | overlay 加的交易數 |
|---|---|---|---|---|---|---|---|
| pre0/post120 | full | -5.978 | -6.085 | -0.107 | -3964 | -4024 | -395 |
| pre0/post120 | ex-bull | -6.844 | -6.957 | -0.113 | -3332 | -3379 | -395 |
| pre60/post120 | full | -5.978 | -6.093 | -0.115 | -3964 | -4027 | -659 |
| pre60/post120 | ex-bull | -6.844 | -6.952 | -0.108 | -3332 | -3375 | -659 |

FOMC 窗（pre0/post120）佔總分鐘比例：**0.185%**

## 解讀 / Decision — **overlay 無穩健 net Sharpe 改善（GateFail）**

- buy&hold：full ΔSharpe **−0.027**（牛市期窗為正，避開反傷）；ex-bull 在 +0.015/−0.010
  翻號 → 雜訊級（|Δ|~0.01–0.04 on base 0.26–0.47），且方向不一致。overlay 自身 124 趟
  round-trip 把避開的變異抵消。
- 窗僅佔總時間 **0.185%** → 機械上撼不動 portfolio Sharpe。
- mom60 base 為 −5.98 Sharpe 破策略，overlay 只是多扣成本，無參考性。

### Verdict
FOMC-blackout overlay **不值得整合進 RL env 作為 alpha/Sharpe 機制**。其概念雖 regime-robust
（vol 確實噴），但可交易價值被「窗極小 + 自身交易成本 + 牛市期窗為正」三重抵消。

### 唯一殘留正當性（非本 A/B 所測）
高槓桿模式（專案有 50–100×，見 [[project_btcusdt_50x_liquidation]]）下，2× vol 窗的**清算尾
險**是 Sharpe 抓不到的。若未來跑高槓桿且出現 FOMC 窗爆倉，blackout 可作純尾險護欄——但這是
風險工程，不是 edge，且須先有 edge 的 base 策略才談得上。
