# Closure — well_trendsess1（趨勢 × 冷 / 熱時段 × 6b he / mfe 順勢）

> **CLOSED — GateFail@P1（2026-09-17）**。零 RL、零 frozen。spec d5d2a36。campaign #67。長文見 [verdict](reports/wts1_verdict.md)。
> 用戶問：168h 趨勢給方向、只順勢（漲多跌空）進 15min donch / zz、套 6b he / mfe 出場、分冷 / 熱時段，有無效益？→ **有方向條件性、無經濟效益；時段只改波動。**

## 裁決表
| P0 | P1 gate | 順勢 vs 逆勢 | 冷 / 熱 | 結論 |
|---|---|---|---|---|
| 對齊 / 因果 / 恆等 9/9 | **econ 0/36、indep 0/36、立案 0/36**；taker −0.9～−4.0、maker ≤ +0.05 | Δ gross > 0 12/16、he_W300 +1.1～+1.5（N1 p ≤ 0.015）但來自逆勢 −13 bps/筆 | Δ taker 18/18 落 N2；cold > hot 只在 gross（9/10 年） | **L-WTS1-01** |

## 終態
- 順勢 he taker 每筆 −10～−20 bps；順勢子集 gross −5～+2 bps/筆（he_W300）、+3～+4.5（he_W60 cold）= 每腿兩平 1.6–2.2 bps < maker。
- mfe_W300 天花板 146–168 bps/筆（未來定義）；tp1 / tp2 capture ≈ 0、劣於 he_W300 16/16。
- sess_open（時段內順勢持有）taker −2.5～−4.0 vs all-day 4h 持有 +1.02 / +1.46（sd1 E2 複現）。
- corr(W1) 0.04–0.27 但共現 1.8–4.2×、疊加 ΔSharpe 全負。

## 預測對照
P-1～P-7 **全部成立**（16/16、12/16 & 4/36、18/18 & 15/18 cold ≥ hot、146–168 & 16/16、sess_open < all-day、0/36）。

## 可帶走的事實
1. **趨勢方向在 1–5 h 是止損不是獲利**：過濾掉逆勢半邊（−13 bps）後順勢半邊 ≈ 0；資訊真（vs placebo p < 0.02）但變現形式是「少虧」（與 wsat1 PB−、L-AA01 同構）。
2. **冷 / 熱只改波動與逆勢虧損幅度**：hot 12–17 UTC 突破雙向 fade；cold 01–08 UTC 1h 延續 +3～+14 bps，9/10 年同號，但付不起一腿成本；時段軸第五尺度（方向已知的段內時段）關閉。
3. **mfe 只是天花板**：可執行 TP 代理截斷右尾保留左尾。

## Open thread（不立案）
ASIA 01–08 × donch he_W60 順勢：gross +9～+10 bps、maker Sharpe 1.14、5/5 年、8/9 幣，**taker −1.0**；post-hoc 選小時 + maker-only（L-S6M-01 逆選擇 −4～−8 會吃掉）+ 亞洲簿深最薄。重開條件 = `s6m_engine.py` 1-min maker 引擎預註冊複驗且 taker ≥ 0。

## 飽和軸 / 工具
168h 方向已知下的段內順勢規則交易 × he / tp × volume-defined 冷熱 × 時段持有。`tools/well_gen/wts1_{common,p0_audit,p1_run,p1_supp}.py`。
