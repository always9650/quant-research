# uni_006 — Phase A4（Q4）：per-symbol 特化增量

> 日期：2026-06-11　|　decision：**Keep（vol-sizing 有增量；閾值無）**　|　工具：`tools/universal_probe/a4_specialize.py`
> per-symbol 全表：[uni_006_a4_specialize.tsv](uni_006_a4_specialize.tsv)

## 1. 問題（LLM 類比後半）

通用基座（rule TSMOM）已立；per-symbol calibration（threshold / sizing）疊上去是否有超出 noise 的增量？無殺點，僅報告。

## 2. 方法

dev 內時間切 calib 70% / eval 30%；特化參數**只在 calib 選**，eval 比增量。四臂同口徑（net@maker）：
pure（±1）/ global τ（pooled 校準閾值）/ sym_τ（per-symbol 閾值）/ sym_vol（pos = sign × clip(σ*_s/σ_t, 0.25, 1.5)，σ*_s = calib 中位 EWMA σ）。

## 3. 結果（Δ vs pure，eval 窗年化 pp）

| 臂 | median Δ | 正增量標的 | 判定 |
|---|---|---|---|
| global τ | +0.00（τ*=0，最優=不過濾） | 0/9 | 無增量 |
| sym_τ | +0.00（IQR [0, +10.1]；SOL −60pp） | 3/9 | **噪音**（個別標的大起大落，不穩健） |
| **sym_vol** | **+10.28**（IQR [+7.9, +35.0]） | **8/9** | **穩健增量** |

## 4. 結論

1. **閾值特化無效**：momentum 強度過濾在 calib 上選不出非零 τ（pooled），per-symbol τ 是過擬合彩票。
2. **vol-targeting sizing 是唯一有效特化**：+10.3pp median、8/9 標的正——與 vol-managed momentum 文獻（Barroso–Santa-Clara / Moreira–Muir）一致；機制是 vol spike 時自動降曝險。其「特化」成分僅一個 per-symbol 常數 σ*_s（不同幣波動水位不同，本來就必須 per-symbol 正規化），機制本身仍是通用的。
3. 冠軍載體定案：**rule TSMOM（4H, L=168h, H=24h）+ vol-sizing overlay**，等權 universe9。

註：本臂與 1min saga 的 sizing 軸封死（L-SPOT01）不衝突——該結論是「降曝險救不了無 edge 的 1min」；此處是「有 edge 的 4H 載體上 vol-sizing 放大 risk-adjusted 報酬」。edge 存在與否是前提差異。
