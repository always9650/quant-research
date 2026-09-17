# Closure — well_trendsess1（趨勢 × 冷 / 熱時段 × 6b he / mfe 順勢）

> **CLOSED — GateFail@P1；P2 標籤層補格 Marginal（2026-09-17）**。零 RL、零 frozen。spec d5d2a36。campaign #67。長文 [verdict](reports/wts1_verdict.md)。
> 用戶問：168h 趨勢給方向、只順勢（漲多跌空）進 15min donch / zz、套 6b he / mfe 出場、分冷 / 熱時段，有無效益？→ **有方向條件性、無經濟效益；時段只改波動。**

## 裁決表
| P0 | P1 gate | 順勢 vs 逆勢 | 冷 / 熱 | 結論 |
|---|---|---|---|---|
| 對齊 / 因果 / 恆等 9/9；P2 108 arms × 5 trends | **econ 0/36、indep 0/36、立案 0/36**；taker −0.9～−4.0、maker ≤ +0.05 | Δ gross > 0 12/16、he_W300 +1.1～+1.5（N1 p ≤ 0.015）但來自逆勢 −13 bps/筆 | Δ taker 18/18 落 N2；cold > hot 只在 gross（9/10 年） | **L-WTS1-01** |

## 終態
- 順勢 he taker −10～−20 bps/筆；順勢 gross −5～+4.5 bps/筆 = 每腿兩平 < maker。
- mfe 天花板 146–168 bps/筆；tp capture ≈ 0、劣於 he 16/16。sess_open taker −2.5～−4.0 vs all-day 4h +1.02 / +1.46。corr(W1) 0.04–0.27、共現 1.8–4.2×、疊加 ΔSharpe 全負。

- **P2（用戶原設計：6b 好 / 壞觸發標籤 × 趨勢 gate）**：Δbad 過 α 165/540 但全在 −0.4～−1.9 pp（bad% 基準 69–83%）、只動 ①成本不動 ②MAE、engulf 0/180、Tagree 最強但丟 2/3 觸發；趨勢的價值住在逆勢 −13 → 0 bps 區段，6b 以 B ≥ 28 bps 切好壞看不到 → 見 [p2](reports/wts1_p2_labels.md)。

## 預測對照
P-1～P-7 **全部成立**；P2-1（幅度）/ P2-5（engulf）反預測、P2-2 排序反、P2-3/4/6/7 成立（16/16、12/16 & 4/36、18/18 & 15/18 cold ≥ hot、146–168 & 16/16、sess_open < all-day、0/36）。

## 可帶走的事實
1. **趨勢方向在 1–5 h 是止損不是獲利**：過濾掉逆勢半邊（−13 bps）後順勢半邊 ≈ 0；資訊真（vs placebo p < 0.02）但變現形式是「少虧」（與 wsat1 PB−、L-AA01 同構）。
2. **冷 / 熱只改波動與逆勢虧損幅度**：hot 12–17 UTC 突破雙向 fade；cold 01–08 UTC 1h 延續 +3～+14 bps，9/10 年同號，但付不起一腿成本；時段軸第五尺度（方向已知的段內時段）關閉。
3. **mfe 只是天花板**：可執行 TP 代理截斷右尾保留左尾。
4. **6b 成本倍數標籤看不到趨勢的價值**：趨勢 gate 只把逆勢 −13 bps 變成 0 bps，兩者在 R < B 下都是壞觸發；「減少壞事件」在 6b 定義下只剩 1–2 pp、且不改善潔淨度。

## Open thread（不立案）
ASIA 01–08 × donch he_W60 順勢：gross +9～+10 bps、maker Sharpe 1.14、5/5 年、8/9 幣，**taker −1.0**；post-hoc + maker-only（L-S6M-01）。重開 = `s6m_engine.py` maker 引擎預註冊複驗且 taker ≥ 0。

## 飽和軸 / 工具
168h 方向已知的段內順勢規則交易 × he / tp × 冷熱時段 × 6b 標籤 gate。`tools/well_gen/wts1_{common,p0_audit,p1_run,p1_supp,p2_labels}.py`。
