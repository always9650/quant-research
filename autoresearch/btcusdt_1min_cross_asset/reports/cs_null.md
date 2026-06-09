# cs_null — time-shuffle null（裁決 real vs DOF-artifact）

> **Decision: Keep（null 通過 → 006b lift 是真實時間相依，非 GBDT 自由度 artifact）**
> core5 + raw + `--cs-shuffle-offset 800000`（把 CS 特徵塊沿時間 circular roll，破壞與標籤對齊，
> 保留每欄邊際分布與自相關）。D=240、4-fold walk-forward、eval BTC valid。

## 假設

006b 的 +0.021 MI_LB lift 可能只是「給強 GBDT 多 18 個欄位 → 多自由度 → OOS 也可能虛抬一點點」的
artifact。**若打亂 CS 與標籤的時間對齊後 lift 仍在 → DOF artifact（假）；若 lift 歸零 → 真實時間相依（真）。**

## 結果

| 指標 (D=240, median/4 folds) | baseline | augmented (CS 時間錯位) | Δ |
|---|---|---|---|
| MI_LB | 0.0136 | 0.0051 | **−0.0085** |
| balanced_acc | 0.3770 | 0.3769 | −0.0001 |
| gross | 9.89 | 9.00 | −0.89 |
| sig_pvalue | 0.598 | 0.665 | （更不顯著） |

## 判讀

**null 乾淨通過**：時間錯位後 augmented MI_LB **掉到 baseline 以下**（+0.0051 < +0.0136，Δ −0.0085），
方向/gross 也同步退化。→ 006b 的 lift **完全來自 CS 特徵與 BTC 未來方向的時間對齊**，不是 GBDT
拿額外欄位的自由度 artifact。錯位的 CS 欄位只是純噪音、甚至輕微干擾（負 Δ）。

**與 cs_002（A2）合流**：null（lift 需對齊）+ A2（lift 剔 beta 仍在）兩個獨立測試共同確立——
006b 是**真實、beta-正交的 cross-asset 時間相依訊號**，排除「巧合 / 共因子 / 模型 artifact」三種假象。
