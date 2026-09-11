# tw_stock_daytrading_operator — research tree

第一輪（情報化，已合併）：pilot 3 部 → y0000 10 部（3/4 門檻，chunk 不變性 0.156 敗 → L-OP01，不放量）→ claims_ledger 35 條 → 假設 H-OP-01/02/03、P-OP-01。

第二輪（空方執行層量測，design.md 2026-09-11 凍結）：
```
root: 空方是開放問題（L-TSM11：零滑價 +105%/yr、帶滑價 −47%/yr，全落滑價）
├─⌛ D001 | 資料缺口：現沖鎖死券差借券費率有無歷史 | TWSE BFIF8U 2014-05 起、TPEx intraday/fee 2015-06 起，逐月逐檔股數×費率 | 有 → (b') 用實際費率
├─⌛ T001 | P-OP-01：gap top-10 空方 p_lock × E[隔夜跳空 + 券差費 | lock] → 路線 A 真實期望 (c) | — | —
├─⌛ T002 | 路線 B：census §2.5 以 58.5 bps 重跑（零滑價 + 帶滑價） | — | —
├─⌛ T003 | H-OP-02：前日漲停 ∪ gap top-10，跌破 09:01–09:30 低點進空、13:25 出；A/B 兩套成本；頻率；Null 1/2 | — | —
└─⌛ T004 | H-OP-03：全池按價位分箱的日內腿 + tick/成本比 | — | —
```
