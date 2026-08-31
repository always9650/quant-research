# well_gen5 — B MOM 升格輪（crypto9 24h CS 動量 spread → W5 候選記錄件）

> 日期：2026-08-31｜用戶裁決：wg4 Cell B MOM **升格**（同輪裁決：Cell C 降位為 R2 佐證附件、
> Cell A 格關——文件層處理，不在本 spec 範圍）。
> 升格對象（wg4 凍結配方，不動）：crypto9 4H、r_168h 橫斷面 rank、top3-bottom3
> dollar-neutral（±1/6）、24h rebalance、實算換手；dev 讀數 maker 1.586／taker 1.396。

## 0. 紀律（與 wg1~4 同）

- 全讀數 **dev < 2024-12-11**、零 frozen 接觸；null 實跑 ≥20 offsets pooled（L-UNI-06）。
- 預測 P-WG5-1..5 於本 spec commit 凍結；過 gate ≠ 加冕——本輪產物上限＝**W5 候選記錄件**
  （驗證路徑=live-forward 或未來新資料窗；與 W1v2/R2 同狀態待用戶總裁決）。
- 配方零掃描：三臂皆為 wg4 凍結配方的**壓測/定位**，非參數改良；慢速變體（S1）為
  預登記 2 點容量讀數，非 rebalance 掃描。

## 1. 三臂設計（全離線）

### O1 — W1 重疊度／疊加定位（升格的獨立性前提）

- 共同窗（2020-09-29→2024-12-09、24h 段）建 W1 錨：UNIVERSE9 sign(r_168h) 等權籃
  （wg1 C3 base 口徑、maker 2bps）；與 MOM spread 淨額序列對齊。
- 讀數：(a) 淨額 corr；(b) 左尾共現（雙方同落各自最差 decile 的段數 / 獨立期望 1%×n）；
  (c) 50/50 疊加 Sharpe vs max(單臂)（L-ES-03 檢查：疊加是否真增益）。
- **G-O1**：|corr| < 0.5（獨立性成立）。左尾共現與疊加為 informational（L-ES-02 前科：
  crypto-touching 對 2.4-2.9×，不設 gate 免自欺）。

### P1 — point-in-time 代理壓測（dynamic-entry universe19）

- 池擴至 `Datas/universal/*_4hour.npy` 全部 19 標的；**動態進場**：每個 24h grid ts，
  universe = 該 ts 具 ≥L168+1 bars 歷史的標的（上市即入池；FTM 2025-01 資料截止＝
  準下市案例自然退出）。窗起點＝首個 ≥6 標的可用的 grid ts（約 2018-06）。
- 選股：top ⌈n/3⌉／bottom ⌈n/3⌉、每腿 gross 0.5 等權（n=9 時與 wg4 配方一致）。
- null：per-symbol 獨立 circular shift（eligibility mask 不動）×20。
- **G-P1**：全窗 maker Sharpe > 0 且 > null p95。副讀（informational）：2020-09+ 子窗
  （與 wg4 直接可比）、2018-06→2020-09 早期窗（幣少、pool 純大幣）。
- 誠實邊界（不可修復、必記）：19 標的仍為 2026 視角倖存者池——本臂測**組成敏感度與
  動態成員機制**，非完全 point-in-time；真 PIT 需歷史 listing/delisting 名錄（open thread）。

### S1 — 慢速變體容量讀數（預登記 2 點）

- 同配方、rebalance 48h（stride 12）與 72h（stride 18）；crypto9 共同窗；maker+taker。
- **G-S1**：兩變體 maker Sharpe 皆 > 0（容量方向可行）。

### LOO — 集中度檢查（附掛於 crypto9 基線配方）

- 逐一剔除 9 幣重算 spread（8 幣、top3-bottom3 不變）。
- **G-LOO**：min(LOO Sharpe) > 0.464（wg4 基線 null p95＝剔除最有利幣後仍在原 null 之上）。

## 2. 凍結預測（P-WG5-1..5，分析前）

- **P-WG5-1（O1）**：corr ∈ [0.1, 0.4] → G-O1 PASS；左尾共現 2-3×（L-ES-02 家族帶）；
  50/50 疊加 Sharpe > max(單臂)（低 corr＋雙正的機械結果；與 edge_stack 三井教訓不同源
  ——該處敗因=共同窗 premium 缺失，本處兩臂同窗同資產皆正）。
- **P-WG5-2（P1）**：G-P1 PASS，全窗 Sharpe 落 1.0-1.6 帶；早期窗（2018-06→2020-09）
  較弱（幣少＋大幣橫斷面分散小）。
- **P-WG5-3（S1）**：兩變體皆正；48h ≥ 0.7× 基線（168h 訊號衰減慢、換手減半），72h 再弱。
- **P-WG5-4（LOO）**：PASS——無單幣依賴（spread 逐年全正的結構不像單幣事件驅動）。
- **P-WG5-5**：4 gate 全過 → **W5 候選記錄件成立**（不加冕）；任一 fail 則按 fail 面降格
  （O1 fail=併入 W1 家族附錄；P1 fail=組成脆弱、record 帶紅旗；LOO fail=單幣依賴、退回）。

## 3. 產出物與收口

`tools/well_gen/wg5_run.py`；`autoresearch/well_gen5/reports/wg5_{o1,p1,s1,loo}.tsv` +
`wg5_read.md` + `research_tree.md`；baseline.md（wg5 一行索引＋wg4 裁決落點更新＋
R2 記錄件加 Cell C 佐證註記）；記憶檔。commit 分層 spec/code/report；文件層（Cell C 降位）
隨 report 層處理。
