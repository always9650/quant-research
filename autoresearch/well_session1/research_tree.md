# well_session1 研究樹 — 時段執行 × 密度洞井

> 定位（用戶裁決 2026-09-08）：時鐘軸方向層已收口（L-WC1-01）、免費價格外模態域已收口（L-WG12-01）。
> 本輪只測三件「只有論證、沒有量測」的事 ＋ 一件退化記錄件。
> 零 RL、零訓練、零 frozen 讀取（dev ≤ 2024-12-10）。順序 B′(P1) → D(P2) → C(P3) → A(P4)。

```
well_session1
├─✓ P0 | bookDepth 小時化 / DST / 標籤重算對帳 / 相位歸屬 / 1-min grid
│      | 1152/1152 逐 bit PASS；⚠ 修正 spec 事實 #1：reb 是索引步長不是 wall-clock 步長 →
│      | 全 dev 相位分段常數（0–8 次換相位）、bookDepth 窗內恆定且 U9 只佔 3 個 UTC 小時
│      | Keep → [report](reports/ws1_p0_audit.md)
├─✗ P1 | B′ 時段執行成本（主軸）：簿深日內形狀 → W1 換倉 bps → null → DST
│      | 6 相位成本跨度 0.255 bps < 環狀平移 null p50 0.285（p95 0.468）＝落在 null 內；
│      | 厚/薄僅 1.06×（P-WS1-1 前半反預測）；profile 釘在**美國時鐘**非 UTC（P-WS1-2 反預測，
│      | placebo lag 0）；真正陡的成本座標是**標的**（BTC 0.47 vs TRX 34.2 bps @ $1M，73×）
│      | GateFail → [report](reports/ws1_p1_cost.md)
├─✓ P2 | D 密度洞 n-sweep：demo he d1W60 n {2,3,5} → {8,12,16,20}
│      | n=8 密度 868–980 段/fold **落入 510–1200 帶**、good% 81–92 %、bad② 單調降
│      | ＝密度洞是**格點洞不是結構洞**（P-WS1-3 成立）；但 L-S5-03 密度→經濟單調外推仍為負
│      | 副產物：段數型密度因 run 合併而非單調於 n（6b 密度 gate 的未記錄儀器性質）
│      | Keep → [report](reports/ws1_p2_density.md)
├─◐ P3 | C 極值時鐘：24 h 窗（64,040 個）MFE/MAE 出現時刻分佈 + 幅度事前可預測性
│      | 時刻峰谷 2.30×、amp 1.254 ≫ 兩個置換 null（(a) 過），但 vol-matched 替身形狀相關 +0.712；
│      | 幅度於開盤時段不可分（S 臂 mi −0.019 ≤ 自身 null、AUC 0.526；vol 0.600；S 在 vol 上 +0.004；
│      | 植入 mi +0.152 / AUC 0.741 證儀器有力）＝L-S6B-01 於出場側複現；極值時鐘**釘 UTC**（與簿深相反）
│      | GateFail（(b) 面） → [report](reports/ws1_p3_extremum.md) · [supp](reports/ws1_p3_supp.md)
└─✗ P4 | A W1 六相位（記錄件）：offset 0–5 六個平行宇宙、symbol × phase 解耦
       | 六相位 Sharpe 極差 0.240 < shuffled-sign null p95 0.711（P-WS1-5 成立）；
       | symbol 邊際極差 1.236 ≫ phase 邊際極差 0.209；兩個被否決的 null 記錄在案
       | Noise（記錄件，不立案） → [report](reports/ws1_p4_phase.md)
```

**P5 裁決**（[verdict](reports/ws1_p5_verdict.md)）：時段軸三尺度全關（方向 L-WC1-01 / 執行 P1 / 極值 P3）＋ 相位記錄件 P4；
唯一升格 = 記錄件 **R-WS1-01**（live 監測加「per-symbol taker 退路成本 @ 目標 clip」欄，容量座標是標的不是小時）；
不開新井（「簿深條件化 universe / sizing」列待裁決）；具名 open thread = 重開注入軸只該補 **n=8（d1W60、κ 0.40–0.50）**。
