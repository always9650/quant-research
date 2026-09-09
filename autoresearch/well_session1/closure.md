# Closure — well_session1（時段執行 × 密度洞井）

> **Status: CLOSED — 時段軸三尺度全關；P2 落帶為唯一 Keep（2026-09-08）**。零 RL、零訓練、零 frozen 讀取（dev ≤ 2024-12-10）。
> 本輪只測三件「只有論證、沒有量測」的事 ＋ 一件退化記錄件；順序依用戶指定 B′ → D → C → A。

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | 標籤重算 **1152/1152 逐 bit** 對帳 PASS；bookDepth 小時化 U9 16,766–16,838 列/幣（缺 250 h/幣）；**修正 spec 事實 #1**：`reb` 是索引步長非 wall-clock 步長 → 全 dev 相位分段常數（0–8 次換相位）、bookDepth 窗內恆定且 U9 只佔 **3 個** UTC 小時 |
| P1（B′，主軸） | 六相位成本跨度 **0.2552 bps** < 環狀平移 null p50 0.2845（p95 0.4677）、< 相位 jitter p95 0.4402 → 落 null 內；日內簿深振幅僅 **1.06×**（UTC）/ 1.08×（NY）；DST 檢定 **UTC lag −1 / NY lag 0、placebo 全 0 → profile 釘在美國時鐘**；逐幣 $1M 衝擊成本相差 **73×**（BTC 0.47 vs TRX 34.2 bps），同幣跨小時只差 0.07–2.18 |
| P2（D） | demo he d1W60 `n` 外推 {8,12,16,20}：**n=8 → 868/940/980 段/fold 落入 510–1200 帶**、good% 81.2–91.7 %、bad② 18.8→8.3 % 單調降、bad① 恆 0、bad③ 不 bind → **密度洞是格點洞非結構洞**；d15W300 n<2 反向只到 308–403 段（(Δ,W) 旋鈕構造上到不了帶） |
| P3（C） | 極值出現時刻峰谷比 **2.30×**、amp 1.254 ≫ N1 p95 0.111 / N2 p95 0.367；但 vol-matched 替身重現 0.516 振幅、形狀相關 **+0.712**；極值**幅度**於開盤時段 **不可預測**（S 臂 mi −0.019 ≤ 自身 null、AUC 0.526；V 臂 +0.013 / 0.600；S 在 vol 之上只加 AUC +0.004），植入對照 S 臂 mi +0.152 / AUC 0.741；**極值時鐘釘在 UTC**（與簿深時鐘相反） |
| P4（A，記錄件） | 六相位 Sharpe 極差 **0.240** < shuffled-sign p95 0.711；**symbol 邊際極差 1.236 ≫ phase 邊際 0.209**；三點退化限制照寫（6 格、與 symbol 共線、每段持 24h 涵蓋全時段） |

## 預測對照（凍結 P-WS1-1～5；全表見 verdict §2）
兩條**反預測**皆落在 P1：簿深比預測 ≥ 2× 實測 1.06×；預測 UTC 比 NY 清晰實測相反（NY corr 0.944 > UTC 0.884、UTC lag −1、placebo 全 0）。
其餘四條（P-WS1-1 後半 bps < 1、P-WS1-3、P-WS1-4 兩半、P-WS1-5）**全部成立**。

## P5 裁決（見 [verdict](./reports/ws1_p5_verdict.md)）
- **時段軸三尺度全關**：方向層（L-WC1-01）+ 執行層（P1）+ 極值層（P3）+ 相位記錄件（P4）。
- **唯一升格＝記錄件 R-WS1-01**：per-symbol taker 退路成本 @ 目標 clip（容量座標是**標的**不是小時；73× vs 2.2×）。**用戶 2026-09-09 裁決：標記為 live 監測類別記錄件，但不進入 live 監測**——不新增監測欄、不改配方、不改倉位；用途 = 未來容量規劃的既有量測入口（資料 `reports/ws1_p1_per_symbol.tsv`），後續由 `well_cap1` Track S 消費。
- **不開新井**。生成候選「簿深條件化 universe / sizing」列待裁決（sizing 軸 BTC/TW 皆已關、屬容量工程非新 edge）。
- **具名 open thread**：若重開注入軸，**n=8（d1W60、κ 0.40–0.50）是唯一該補的格點**；但 L-S5-03 密度→經濟單調外推 ~900 段/fold 仍負（−29 ～ −58），預期「避開破產迴路不翻正」，需 RL 訓練確認。

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**時段軸 × {執行成本, 極值時刻/幅度, W1 換倉相位}**（方向層已由 L-WC1-01 關閉）。
- Lesson：**L-WS1-01**（見 baseline §C）。方法學四則：(i) 起始時刻為均勻構造時，「絕對小時直方圖」的環狀平移 null **退化**（旋轉任一邊際保留振幅），須改用打斷相依的置換 null；(ii) 相位臂 null 不可用任意 offset（截斷樣本使 Sharpe 爆炸）也不可用同相位宇宙（H=6×4h=24h 使 offset r+6k 與 r 是同一組切塊）→ 用 shuffled-sign 參照帶；(iii) 任何時段宣稱必附 UTC + NY 雙報 **與季節匹配 placebo**（否則 DST lag 讀數可能是季節 artefact）；(iv) 以「段數」定義的密度 gate 混入 run 合併效應，對 n 非單調。

## 工具 / 資料
`tools/well_gen/ws1_{fetch,common,p0_audit,p1_cost,p2_density,p3_extremum,p3_supp,p4_phase}.py`
（import `wf1_run` / `wg7_common` / `wc1_common` / `s5_costmult_labels` / `s6b_labels`；零模型 + HGB 讀出；flag-gated 不進訓練管線）；
輸出 `reports/ws1_p{0,1,2,3,4,5}_*.md/.tsv`。新資料 `Datas/external/ws1/c5_bookdepth_1h.parquet`
（Vision USDT-M bookDepth 小時化，U9 × 2023-01-01→2024-12-11、151,302 列；`--resolve` 繞 DNS 污染沿 L-MG01）。
