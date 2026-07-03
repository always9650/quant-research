# tw_1min_featfilter — Research Tree

**Campaign 問題**：`kline_freq=1MIN` 下 v3 的哪些 feature family 造成 train 內部時間分佈落差？
能否只用 Train 內部 walk-forward 子折過濾 feature 降低 drift、保留資訊量？值不值得進 RL？

**繼承（root，來自 tw_dist_stable PAPER）**：
- L2 特徵選擇 = 分佈穩定唯一強槓桿（日線 0.989→0.807）；L3 弱（固定 zscore）；L1 非槓桿（固定 40 檔 1min 基底）
- 純穩定性目標退化（空集最穩）→ selection rule 必帶晚折 MI floor（§5.7 frontier 規則）
- §5.6 頻率階梯：5MIN full-AUC 0.903、top-drift = MS_BodyRatio_1 / MS_*_1440 / Shadow 類；1MIN 因成本未跑 → 本 campaign 補上
- 1min 語意重校：MS_*_1440 ≈ 5.3 sessions（非日線 5.7 年）；Regime VolPct 5000-bar ≈ 3.5 天（非 20 年）——日線結論不得照搬

**紅線**：test（post-2022）僅 frozen 最終驗收一次；所有 selection rule 只用 Train 內部子折。

```
root（dist_stable §5.6 繼承）
├─⌛ T001 | pilot ~12 檔：16 候選集 family 歸因（AUC/KL/晚折MI/signflip + null/posctrl） | — | ⌛ → [report](reports/ff_001.md)
```
