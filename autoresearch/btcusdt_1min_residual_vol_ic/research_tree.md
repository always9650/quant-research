# Research Tree — btc1m-residual_vol_ic

Root（繼承 baseline.md §C L-MO12 / 根因A）：filter 殘差先前以方向標的判 `no_power` → 丟棄。
假設：殘差是**波動**訊號（方向近視導致誤判）。

```
└─◐ T001 | 殘差對 realized-vol 標的是否有 power（vs 方向控制組） | vol IC 0.61 vs dir IC 0.007（82×）；但 Trailing_RV 0.798 > 殘差 0.696 零增量、dir 仍 0.01 | Keep(vol)/GateFail(alpha) → [report](reports/resid_001.md)
     └─⌛ T002 | vol-aware sizing：Trailing_RV 縮放 position，risk-adj 報酬能否轉正（重開 sizing 軸） | 待跑 | —
```

狀態圖例：✓採納 / ✗否決 / ◐部分 / ⌛待跑 / ⏸暫停
