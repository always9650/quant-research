# tw_stock_daytrading_operator — research tree

第一輪（情報化，已合併）：pilot 3 部 → y0000 10 部（3/4 門檻，chunk 不變性 0.156 敗 → L-OP01，不放量）→ claims_ledger 35 條 → 假設 H-OP-01/02/03、P-OP-01。

第二輪（空方執行層量測，design.md 2026-09-11 凍結）：
```
root: 空方是開放問題（L-TSM11：零滑價 +105%/yr、帶滑價 −47%/yr，全落滑價）
├─✓ D001 | 資料缺口：現沖鎖死券差借券費率有無歷史 | TWSE BFIF8U / TPEx intraday/fee 逐日逐檔，132k 筆、加權 298 bps/日（L-OP06） | Keep → [report](reports/short_exec_measurement.md)
├─◐ T001 | P-OP-01：gap top-10 空方 p_lock × E[跳空 + 券差費 | lock] → 路線 A (c) | p_lock 4.6%（0.4%→16.7%→26.4%）、E[tail] +543 → DEV pooled +17.6 形式存活但帶滑價 −36；2024 −48.5、2025–26 −79 KILL；break-even p_lock 7.9%（L-OP02） | Noise/GateFail → [report](reports/short_exec_measurement.md)
├─✗ T002 | 路線 B：census §2.5 以 58.5 重跑 | 零滑價 2/12（gap k=10 +27.9）、帶滑價 0/12；融券可得性未建模（L-OP03） | Noise → [report](reports/short_exec_measurement.md)
├─✗ T003 | H-OP-02：跌破 09:01–09:30 低點進空至 13:25 | 淨 A −21.9 / 淨 B −36.4，real +18.5 < 同名隨機分鐘 null +69.8（確認成本 49 bps）；8 筆/日（L-OP04） | GateFail → [report](reports/short_exec_measurement.md)
└─✗ T004 | H-OP-03：全池按價位分箱 | 五箱毛利 −10 ~ −28 全負，<10 元箱過 null 仍差地板 33；R29 死、H-OP-01 不開（L-OP05） | GateFail → [report](reports/short_exec_measurement.md)
```
