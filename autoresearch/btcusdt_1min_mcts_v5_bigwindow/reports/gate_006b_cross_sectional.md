# Gate 006-b — Cross-sectional 跨標的橫斷面（第一個新訊號）

> **Decision: PartialPass（第一道裂縫）**。跨標的橫斷面（相對強弱/領先-落後/廣度/離散度）
> 是 campaign **第一個帶來乾淨新資訊的特徵源**：walk-forward MI_LB **0.0136→0.035（翻倍）**、
> net −88→−64（+24）。**但 gross edge 平（增益在 FLAT 校準非方向）、net 仍災難負、絕對值仍
> 遠低於 0.3 門檻** → 真實但未破成本牆。驗證 closure Tier-1，值得深挖。

## 設計

目標：預測 BTC dp_solver 方向。觀察 A/B：baseline=BTC v5；augmented=BTC v5 + 18 個 CS 特徵。
core5={BTC,ETH,BNB,XRP,ADA} 對齊 BTC 網格 + ffill；walk-forward 4 folds，eval BTC valid。
CS：RelStr/Rank/Breadth/Disp/BasketMom（w∈{5,30,240}）+ BasketLag（k∈{1,5,30}）。

## 結果（eval BTC valid，median across 4 folds）

| D | mode | MI_LB | bal_acc | gross | net | sig_p |
|---|---|---|---|---|---|---|
| 60 | baseline | +0.0136 | 0.377 | +9.22 | −86.6 | 0.55 |
| 60 | augmented | +0.0351 | 0.380 | +9.20 | −64.2 | 0.19 |
| 60 | **Δ** | **+0.0215** | +0.003 | −0.01 | **+22.4** | ↓ |
| 240 | baseline | +0.0136 | 0.377 | +9.89 | −87.9 | 0.60 |
| 240 | augmented | +0.0349 | 0.380 | +11.24 | −64.3 | 0.25 |
| 240 | **Δ** | **+0.0213** | +0.003 | +1.35 | **+23.6** | ↓ |

完整：[cross_sectional_results.tsv](cross_sectional_results.tsv)

## 解讀

1. **MI_LB 乾淨翻倍（walk-forward，非固定分割 confound）**：campaign 至今最大、最乾淨的資訊增益。
   跨標的橫斷面**帶來單一 OHLCV 沒有的新資訊** → 使用者多標的直覺在 **cross-sectional 版本**成立
   （池化 (a) 不行、橫斷面 (b) 行）。驗證 closure Tier-1（cross-asset）。
2. **增益在校準非方向**：gross Δ≈0（D60 −0.01 / D240 +1.35）→ 新資訊不是讓方向更準，而是讓模型
   **更會挑「何時別交易」（FLAT 校準）→ 減過度交易成本** → net −88→−64、sig_p 0.6→0.2。
3. **未破成本牆**：net 仍 −64（災難負）、MI_LB 0.035 仍遠低於 ~0.3 重建門檻。真實但不足。

## 下一步候選（依價值）

1. **信心門檻 × augmented**（廉價，最該先做）：augmented 既然 net 改善、校準變好，其**高把握子集**
   可能首次 net 轉正（gate 003 在 BTC-v5-only 上逼近 0 未過；augmented 校準更好或可越線）。
2. **加深 CS**：更多標的（全 7-10 標的）、beta-adjusted RelStr、finer lead-lag（k 細掃）、
   橫斷面 order-flow proxy。看 gross（非僅校準）能否抬升。
3. **若深挖後 gross 仍不升**：橫斷面在 1min 的方向 edge 觸頂 → 往更外圈（order book L2 / on-chain）。

## 對 campaign 的意涵

前面所有 gate（OHLCV 衍生）皆 null；**(b) 是第一個正向**。它把方向從「現有資料無解」修正為
「**cross-asset 是真實但微弱的新訊號源，值得深挖**」。campaign 不再是純 NoGo——有了第一個前進方向。
