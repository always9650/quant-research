# uni_007 — 最終 OOS 一次性評估（Phase A 收尾）

> 日期：2026-06-11　|　decision：**Keep（OOS net>0——saga 首次；但強度衰減，§7 ratio gate 不過）**
> 工具：`tools/universal_probe/final_oos.py`　|　OOS = 2024-12-11 → 2026-06-11（18 個月，僅此一次）

## 1. 凍結載體（OOS 前在 dev 定案，無任何 OOS 調整）

rule TSMOM：4H、sig=sign(r_42bars)（L=168h）、rebalance 24h + vol-sizing overlay（σ*_s = dev 中位 EWMA σ，clip [0.25,1.5]）、等權 universe9、maker 2bps per-side（taker 7bps 對照）。

## 2. 結果

| 口徑 | ann | Sharpe | breakeven |
|---|---|---|---|
| 組合 net@maker | **+12.59%** | **0.219** | **+9.46 bps** |
| 組合 net@taker | +4.15% | 0.072 | +9.46 bps |
| （對照）dev 同載體 @maker | +67.6% | 1.201 | +52.0 bps |

- Per-symbol：**6/9 正**（ETH +49.5% / SOL +47.3% / DOGE +33.6% / XRP +22.8%；負：TRX −21.9%、ADA −17.1%、BTC −7.5%）。
- Per-year net@maker：2024（殘月）−4.6%、**2025 −10.4%**、**2026 H1 +33.8%**——與 uni_003 的衰減結構（2025 壞年、2026 復甦）完全一致。

## 3. 誠實裁決

1. **正面**：OOS 18 個月 net@maker、net@taker 皆 > 0，breakeven 9.5bps 仍高於 taker——**整個 saga（6 個 campaign）第一個 OOS 淨正的載體**。對照 1min 線：OOS 連 gross 都拿不出來。
2. **負面**：OOS/dev Sharpe ratio = 0.219/1.201 = **0.18 ≪ 0.7**（`_common.md` §7 hold-out gate 形式上不過）。對規則策略這不是經典過擬合，而是 **2025 momentum 衰減年**主導了 18 個月窗（2026 H1 已強勢恢復）；但無法排除「衰減是新常態」。
3. **統計強度不足**：Sharpe 0.22 × √1.5y → t ≈ 0.27，與零不可區分。18 個月本來就太短，這正是 G1 用 8.8 年驗證 family 的原因；OOS 的作用是「不否證」而非「再證明」——本次結果=不否證但也不加冕。
4. 選擇洩漏註記：rule family 來自 G1（曾以聚合統計掃過全歷史含 OOS 窗）；緩解=L≥168h 是寬 family 非單格、凍結後無再選擇。

## 4. 對 Phase B / 後續的建議（交用戶）

- **不建議現在投 Phase B（RL）**：載體 OOS 強度（Sharpe 0.22）不足以承擔 RL 的方差與 L-KRONOS-11 風險。
- 建議路徑：(a) **零成本 live/paper 監測** rule+overlay（規則固定，每月對帳一次即可累積真 OOS）；(b) **擴 universe 吃 breadth**（B_eff 2.52 隨 N 增長，G3 顯示去相關真實）；(c) 慢速家族（L≥720h）2025-26 最健康，可作第二載體分散 lookback 風險。
