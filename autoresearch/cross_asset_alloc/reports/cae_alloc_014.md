# cae_alloc_014 — Frozen test 完整指標 + 大盤 buy&hold 對照（關鍵 caveat）

## 1. 觸發

回答用戶：frozen test 的 Sharpe/Sortino/win rate；以及「跟著大盤是否賺錢」——加入 buy-and-hold 大盤對照。

## 2. Frozen test span 2024-01-11→2026-04-09（820 交易日，7 folds）

| 策略 | Sharpe | Sortino | 日勝率 | fold勝率 | 年化 | MaxDD |
|---|---|---|---|---|---|---|
| **Path B tilt（冠軍）** | **+0.645** | **+0.755** | 54% | 71% | +24.2% | −38.9% |
| equal-weight TSMOM（gate） | +0.517 | +0.606 | 54% | — | +19.9% | −49.5% |
| **大盤 buy&hold（恆多等權）** | **+0.833** | **+1.153** | 54% | — | +19.9% | **−28.9%** |

## 3. 關鍵發現（重大 caveat，須誠實面對）

**大盤 buy-and-hold（純恆多等權、無任何擇時）的 risk-adjusted 表現勝過我們加冕的冠軍：**
Sharpe 0.833 > 0.645、Sortino 1.153 > 0.755、MaxDD −28.9% << −38.9%。

- **冠軍 tilt 年化最高（+24.2%）但 Sharpe 最低**：tilt 集中到高波動標的 → 多賺報酬但波動/回撤暴增。
- **equal-weight TSMOM 與 buy&hold 年化同為 +19.9%，但 TSMOM 的 Sharpe 砍半（0.52 vs 0.83）、回撤更深**：
  在 2024-26 多頭，TSMOM 的方向擇時（偶爾空手/做空）**沒加報酬卻加波動與回撤** → 純扣分。
- **機制**：test 期是不間斷多頭，**beta 為王**。任何方向擇時/tilt overlay 在多頭只會減損 risk-adjusted。

## 4. 對 campaign 結論的修正（不撤銷 GO，但限縮其意義）

1. **「tilt 贏 equal-weight TSMOM」仍成立**（Δ+0.13 Sharpe，frozen 確認）——這是**框架內**的勝利。
2. **但整個 TSMOM 框架在此多頭 regime 輸給 naive buy-and-hold**（Sharpe 0.52 vs 0.83）→ **campaign 未證明
   對「大盤」有 alpha**；冠軍的絕對報酬大半是 beta（搭多頭順風車）。
3. **regime-specific**：2024-26 無大熊市。buy-and-hold 無下檔保護，熊市必崩；TSMOM 擇時犧牲多頭上檔
   換（未測的）熊市保護。**「跟著大盤賺錢」在此多頭成立，但本質是 beta、且 regime-conditional**（呼應 cae_005）。

## 5. 決策

`Refine`（指標補全 + 誠實 caveat）。新增 **L-CAA08**：frozen GO 是「框架內贏 benchmark」，**非**「贏大盤」——
2024-26 多頭下 buy-and-hold Sharpe 0.83 勝冠軍 0.65；momentum 擇時在多頭純減損 risk-adjusted，價值須在含熊市
的 regime 才可能浮現（未測）。**任何配置 campaign 的加冕都應附 buy-and-hold 大盤對照，區分 alpha 與 beta。**
