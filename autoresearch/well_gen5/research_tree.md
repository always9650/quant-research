# well_gen5 research tree — B MOM 升格輪（用戶裁決）

```
well_gen5（spec 9db1b6c，P-WG5-1..5 凍結；升格對象=wg4 Cell B MOM 凍結配方）
├─✗ O1 W1 重疊度 | spread 與 W1 獨立？ | corr 0.557≥0.5 FAIL、左尾 3.85×；supp 正交化：β=0.41、殘差 Sharpe 0.915（+35.6%/yr）逐年全正遞減；50:50 疊加 1.725>max | GateFail(獨立性)/Keep(增量) → [wg5_read §1](reports/wg5_read.md)
├─✓ P1 dynamic universe19 | 組成敏感度+動態成員 | 全窗 1.378>null 0.365、taker 1.133；早期窗 1.601 反預測更強；2024 0.44 遞減 | Keep → [wg5_read §2](reports/wg5_read.md)
├─✓ S1 慢速容量 | 48h/72h 兩點 | 皆正但 48h 僅 0.23× 基線＝edge 集中 24h 快排序、容量窄 | Keep(帶註記) → [wg5_read §3](reports/wg5_read.md)
└─✓ LOO 集中度 | 單幣依賴？ | min 1.318（AVAX 剔除）≫0.464 | Keep → [wg5_read §4](reports/wg5_read.md)
```

終局（P-WG5-5 凍結條款）：3/4 gate → W5 不立；**W1-CS 附錄記錄件**成立（增量 α Sharpe 0.915）。
⛔待裁決：live-forward 是否納 CS 附錄腿／與 W1v2 同桌監測。
