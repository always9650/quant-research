# Gate 006-c — 信心門檻 × cross-sectional augmented

> **Decision: 史上最接近、仍未過牆**。augmented(BTC v5+CS) 配信心門檻，**每個 τ 都系統性優於
> baseline**，最佳格 τ=0.7 net **−1.2（coverage 15%）**（baseline −3.2）。但 median 仍負、IQR 2.22
> 跨 0、正格 coverage≈0 → 未穩健 net>0。cross-asset 方向正確且持續逼近，現有 5 標的/18 CS 特徵
> 在 1min 差最後一哩。

## 結果（D=240, eval BTC valid, walk-forward 4 folds median）

| τ | baseline net (cov) | augmented net (cov) | gross_aug |
|---|---|---|---|
| 0 | −87.9 (0.12) | −64.3 (0.09) | +11.24 |
| 0.45 | −52.9 (0.79) | −39.4 (0.85) | +9.16 |
| 0.5 | −32.3 (0.65) | −23.1 (0.74) | +6.86 |
| 0.6 | −13.2 (0.35) | **−5.7 (0.47)** | +2.99 |
| **0.7** | −3.2 (0.09) | **−1.2 (0.15, IQR 2.22)** | +0.71 |
| 0.8 | −1.3 (0.003) | −0.3 (0.007) | +0.00 |
| 0.9 | 0.0 (0.000) | 0.0 (0.000) | +0.00 |

完整：[confidence_gate_xsec_results.tsv](confidence_gate_xsec_results.tsv)

## 判讀

1. **augmented 全 τ 系統性優於 baseline**：net 更高、coverage 更高（校準更好→更多 bar 過門檻）。
   CS 新資訊一致地把可交易經濟往上推。
2. **最佳實際格 τ=0.7：net −3.2→−1.2，coverage 15%**（有實質交易量）。−87→−1.2 為 campaign 最大進展。
3. **仍未穩健轉正**：τ=0.7 median −1.2、IQR 2.22 跨 0（部分 fold 或微正，不穩健）；正格 τ=0.8/0.9
   coverage≈0（無交易=噪音）。net 仍 < 0。

## 判定與下一步

cross-asset + 棄權執行是**正確方向**（持續逼近 0），但現有 **5 標的 / 18 CS 特徵 / 1min / cost 7bps**
差最後一哩。臨門一腳 = **抬升 gross edge**（信心門檻已榨乾校準增益）：

1. **加深 CS（建議）**：全 7–10 標的、beta-adjusted RelStr（剔 BTC-beta 後的純 alpha）、
   finer lead-lag（k 細掃 + per-symbol 而非僅 basket）、橫斷面 vol/flow proxy。目標把 τ=0.7 的
   −1.2 推過 0。
2. **降成本敏感度**：maker 0.0002 下 net 立即轉正（net leverage-invariant、僅 cost 線性）→ 量化
   「需多低成本」。
3. **更外圈資料**：order book L2 / on-chain（若加深 CS 仍卡）。

## campaign 意涵

從「OHLCV 全 null」→「cross-asset 真實新訊號」→「augmented+gate net −1.2」。**方向已找到、距離已知**
（最後 ~1.2 Sharpe / 或數 bps gross / 或 cost 減半）。下一個 campaign 應聚焦深化 cross-asset。
