# well_session1 研究樹 — 時段執行 × 密度洞井

> 定位（用戶裁決 2026-09-08）：時鐘軸方向層已收口（L-WC1-01）。本輪只測三件「只有論證、沒有量測」的事
> ＋一件退化記錄件。零 RL、零訓練、零 frozen 讀取（dev ≤ 2024-12-10）。
> 順序 B′(P1) → D(P2) → C(P3) → A(P4)。

```
well_session1
├─✓ P0 | bookDepth 小時化 / DST / 標籤重算對帳 / 相位歸屬 / 1-min grid | 1152/1152 逐 bit PASS；⚠ spec 事實 #1 修正：reb 是索引步長，相位分段常數（全 dev 0–8 次換相位）、bookDepth 窗內恆定且只 3 個 UTC 小時 | Keep → [report](reports/ws1_p0_audit.md)
```
