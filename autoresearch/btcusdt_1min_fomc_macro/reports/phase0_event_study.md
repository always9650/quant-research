# Phase 0 — FOMC Event Study (BTCUSDT)

> 生成：`tools/fomc/event_study.py` | BTC 1min raw | permutation B=2000

事件總表 67 筆；BTC 覆蓋範圍內 **62 筆**（剔除範圍外 5）。
分組：hike=16 cut=8 hold=38 | emergency=2

## 1. 日級 CAR（offset −5d ~ +5d）

| group | n | pre-drift CAR(−5→−1) bps | p | 反應日 AR(0) bps | p | post CAR(0→+5) bps | p |
|---|---|---|---|---|---|---|---|
| all | 62 | -31.5 | 0.777 | +111.0 | 0.027 | -67.1 | 0.575 |
| scheduled | 60 | +36.2 | 0.727 | +111.6 | 0.029 | -79.4 | 0.519 |
| hike | 16 | -218.7 | 0.227 | +71.1 | 0.417 | -140.2 | 0.498 |
| cut | 8 | -302.5 | 0.235 | +12.0 | 0.922 | +398.2 | 0.174 |
| hold | 38 | +104.4 | 0.398 | +148.6 | 0.019 | -134.3 | 0.353 |

## 2. Intraday CAR（offset −60min ~ +120min，圍繞聲明 14:00 ET）

| group | n | 反應 CAR(0→+30min) bps | p | CAR(0→+120min) bps | p | pre CAR(−60→0) bps | p |
|---|---|---|---|---|---|---|---|
| all | 62 | +19.2 | 0.007 | +26.3 | 0.058 | +1.0 | 0.905 |
| scheduled | 60 | +12.8 | 0.070 | +25.0 | 0.099 | +4.4 | 0.647 |
| hike | 16 | -1.5 | 0.891 | +4.8 | 0.861 | +16.9 | 0.356 |
| cut | 8 | +43.2 | 0.037 | -27.6 | 0.415 | -0.7 | 0.969 |
| hold | 38 | +23.0 | 0.011 | +46.7 | 0.012 | -5.3 | 0.679 |

## 3. 可交易性預覽（vs 2×7bps round-trip 成本）

round-trip 成本 = 14 bps。任何 CAR 幅度若 < 此值，扣費後不可交易。

| 訊號 | group | 幅度 bps | > round-trip? |
|---|---|---|---|
| intraday 反應(0→+30m) | hike | -1.5 | ❌ |
| intraday 反應(0→+30m) | cut | +43.2 | ✅ |
| intraday 反應(0→+30m) | all | +19.2 | ✅ |
| pre-drift(−5→−1d) | hike | -218.7 | ✅ |
| pre-drift(−5→−1d) | cut | -302.5 | ✅ |
| pre-drift(−5→−1d) | all | -31.5 | ✅ |

## 3.5 穩健度檢查（離群 / regime 分解）

> event-study 平均易被 2–3 個離群事件灌爆。檢查 median / %pos / 去牛市(2020–21) / 逐年。

| 子集 | win | n | mean bps | median bps | %pos |
|---|---|---|---|---|---|
| all | 0→+30m | 62 | +19.2 | +5.6 | 52% |
| all | 0→+120m | 62 | +26.3 | +10.3 | 58% |
| all − 2020/21 | 0→+30m | 45 | -7.4 | -9.9 | 40% |
| all − 2020/21 | 0→+120m | 45 | -19.5 | -7.5 | 49% |
| hold | 0→+30m | 38 | +23.0 | +8.2 | 58% |
| hold | 0→+120m | 38 | +46.7 | +12.6 | 61% |
| hold − 2020/21 | 0→+30m | 23 | -9.9 | -10.3 | 39% |
| hold − 2020/21 | 0→+120m | 23 | -26.2 | -10.5 | 43% |

逐年 0→+120min（all）：

| year | n | mean | median |
|---|---|---|---|
| 2017 | 3 | -38.0 | -10.5 |
| 2018 | 8 | -14.7 | -1.4 |
| 2019 | 8 | +4.4 | -9.8 |
| 2020 | 9 | +51.7 | +15.6 |
| 2021 | 8 | +255.0 | +323.7 |
| 2022 | 8 | +72.1 | +150.9 |
| 2023 | 8 | -67.0 | -21.4 |
| 2024 | 8 | -123.6 | -148.2 |
| 2025 | 2 | +134.0 | +134.0 |

## 4. 圖

- daily all: `fig/daily_car_all.png`
- daily scheduled: `fig/daily_car_scheduled.png`
- daily hike: `fig/daily_car_hike.png`
- daily cut: `fig/daily_car_cut.png`
- daily hold: `fig/daily_car_hold.png`
- intraday all: `fig/intraday_car_all.png`
- intraday scheduled: `fig/intraday_car_scheduled.png`
- intraday hike: `fig/intraday_car_hike.png`
- intraday cut: `fig/intraday_car_cut.png`
- intraday hold: `fig/intraday_car_hold.png`

## 5. 解讀 / Decision — **GateFail（calendar+decision 無穩健 edge）**

### 表面訊號
- intraday 聲明後正向漂移：`all` 0→+30min **+19.2bps (p=0.007)**、`hold` 0→+120min
  **+46.7bps (p=0.012)**，出 permutation 帶且幅度 > 14bps round-trip。日級反應日 AR(0)
  +111bps (p=0.027)。pre-drift（日級/intraday）全不顯著。

### 對抗驗證（§3.5）→ 訊號被推翻
1. **mean ≫ median、%pos≈50%**：all 0→+120min mean +26.3 但 median 僅 +10.3、%pos 58%
   → 平均被少數巨幅事件灌爆，非普遍傾向。
2. **去 2020–21 牛市後翻負**：all mean +19.2→**−7.4**、%pos 52%→**40%**；hold mean
   +23→**−9.9**、%pos 58%→**39%**。
3. **逐年正負交替**：正漂移全來自 2021（+255bps）/2020/2022，2023（−67）/2024（−124）為負
   → 無跨 regime 穩定方向。top-5 離群全為 2021 holds / 2022–23 hikes。
4. **方向與決議無關**（hold/cut 皆正、hike 平）→ 即使表面訊號也非「對利率決議的方向反應」，
   而是 2021 牛市「FOMC 日剛好上漲」的日曆巧合。

permutation p=0.007 之所以顯著：它測**平均** vs 隨機日期平均，無法防止平均被**非穩態 regime**
主導。這正是 [design.md](../design.md) §1.3 預警的「~60 事件橫跨多 regime → 平均成噪音」。

### Verdict
**calendar + decision（不含 surprise）在 BTC 上無穩健、跨 regime 的可交易 FOMC 方向 edge。**
延伸 v5 closure 與 mcts_oracle root cause A：非 OHLCV 的「FOMC 日曆」單獨亦不足。
使用者原假設（BTC 對利率決議當避險的方向反應）在此資料粒度**未獲支持**。

### 下一步（決策待使用者拍板，對齊 §6 open thread）
- **(A) 補 surprise 資料**：唯一未測的 FOMC-specific 槓桿。理論驅動是 actual−expected 的意外，
  非日曆本身。需取得 Fed funds futures / OIS implied（真實序列前置落地，P-METHO-03(1)）。
  風險：仍 ~60 事件、反應在秒～分鐘、BTC 對 macro 敏感度本身 regime-dependent。
- **(B) 轉連續 macro**（DXY/殖利率/funding，原「為輔」fallback）：每根 bar 有訊號，統計力遠勝
  60 離散事件。
- **(C) 結案此線**：與「OHLCV/macro 衍生 edge < 成本」整體 pattern 一致。
