# btcusdt_1min_fbtime — closure

**判定：R-FB01（GREY）= maker-chain 的 taker fallback 帶有 300 秒
look-ahead（用出場分鐘價格為一筆要到 `xt+360s` 才決定的吃單計價）。改在決策
時點計價後，`chain_med` med₄ +8.324 → **+7.856 (B2)**（−0.468；B1 為 +7.851）、
`chain_mean` med₄ +5.385 → **+4.529 (B2)**（−0.856）；**G1/G2 在 A/B1/B2 三變體下全部維持
True** —— 偏差真實存在、量級已釘死，在 med₄ 口徑下不足以翻掉 parent 的
gate。**

**但「不翻 gate」只在 med₄ 這個口徑下成立，這句話必須跟結論一起讀。**
改用等權彙總，累積淨值由 A **+2,829.5** bps 翻為 B2 **−2,753.7** bps
（位移總量 −5,583.2，= A 全部淨值的 **197%**）。med₄ 先逐折取中位數、再對
四折取中位數，等於把佔 72% 事件的 f1 壓成四分之一權重；等權彙總沒有。
**判定取 GREY 而非 Go/NoGo，正是因為兩個彙總口徑給出相反的符號。**

design FROZEN 2026-09-30（`3778693`，commit 早於第一筆 Stage 1 讀數
`f8ebb62`；兩者皆為 rebase 後、已併入 main 的 hash，改寫前為 `80079aa` /
`db7a1c9`，見 `t0/trials.yaml` 註）；
零模型 fit；K1（出場 definite-fill 94.3–96.7% ≥ 60%）與 K1b（變體 A 逐列
複現 frozen `net_chain`，9,398 列 **max |dev| = 0.00e+00**）皆 PASS。

## 一句話

**稀釋救了它，不是設計救了它**：逐筆位移中位數 −12.25 bps（均值 −16.62，
q99 僅 +2.42 ⇒ 方向一面倒），但只落在 3.90% 的事件上，med₄ 層因此只掉
0.5–0.9 bps——**而等權彙總層掉了 5,583 bps、足以翻號**。`chain_med` 對 G2
門檻的餘裕從 +0.844 收窄到 **+0.375**，不到原本一半；換算持倉成本，這條鏈
能承受的 funding 從 h < 0.844 掉到 **h < 0.375 bps/h**。

## 判定依據

- **Stage 0**：現行 `origin/main`(5c00c80) + 現行資料重跑 parent 錨點，
  **15 個錨點**（0a 七列 + 0b 八列，全部寫在 `results_stage0.tsv`）
  **Δ 全為 0**，`results_e3*.tsv` byte-identical。原因非運氣——
  本鏈讀 `BTCUSDT_1min_v3.npy`，HH-108 重產的是 v5，**零暴露**（見
  `reports/stage0.md`）。
- **Stage 1**：唯一變動軸 = fallback 計價時點 `xt+60s` → `t_d = xt+360s`。
  B2（價與 spread 同步移到 `t_d`）為主讀，B1（只移價）為敏感度；
  B1≈B2（med₄ +7.851 vs +7.856）⇒ 位移來自**價格**，不是 spread 搬家。
- **凍結預測 3 命中 1 未命中**：P2/P3/P4 命中；**P1 未命中**（逐折
  |Δ| < 0.5 在 f0 0.564、f2 0.839 超標，med₄ 那一項 0.468 成立）。

## R-FB01（GREY）

1. **frozen tape 儀器有一個 300 秒 look-ahead，量級已知**：彙總
   0.5–0.9 bps、逐筆 12–17 bps。任何沿用 `stage_metrics2` maker-chain 的
   後續讀數都須帶此註記。
2. **R-CT01 的立案不是這個 look-ahead 造成的**：G2 兩條在 B2 下仍過。
   但餘裕減半，任何「以 `chain_med` 勝出」的比較都應以 B2 重算後再宣稱。
3. **不重開部署裁決**：BTC 1m 部署線結案由 L-FT01（2026-07-29 frozen 終局
   NoGo）成立，本卡不觸碰。原卡 K2 不再觸發（使用者 2026-09-30 裁決）。
4. **K1b 逐列 gate 值得沿用**：它在本 campaign 開發過程中真的擋下了一個
   窗口定義 bug（變體 A 的 VWAP 退路窗誤寫成 `[xt+55s, xt+115s)`，frozen
   為整個出場分鐘）。「先逐列複現舊數才准讀新數」比 summary 層比對強得多。

## 誠實邊界

完整清單見 `reports/stage1.md` §7。最不利的兩條先列：

1. **彙總口徑換掉就翻負**：等權累積淨值 A +2,829.5 → B2 −2,753.7 bps。
   「G1/G2 仍過」只在 med₄ 這個把 f1（72% 的事件）去權重的口徑下成立。
2. **成本假設缺 h**：只有費率項（maker RT 2 / fallback RT 6），`h = 0` 未
   建模。B2 的 G2 餘裕 +0.375 bps ⇒ 僅在 **h < 0.375 bps/h** 成立；
   `cost_model.md` §1 的 h 區間 0.02–1.25 橫跨此門檻，高費率 regime
   （≈1.25 bps/h）必翻。P-ECON-01 的 (μ, c, h, W) 本卡只報得出 (c, W)。

其餘：**不是逆選擇直測**（逆選擇已內含於 maker-chain，費率常數只是手續費
項；`m4_drift` 逐折中位數差（成交 − 未成交）f0 **−4.157** / f1 **−3.7395** /
f2 **−5.0235** / f3 **−7.6025** bps，即**成交組較未成交組不利 3.7–7.6 bps**，
差值四折皆為負——那個負號正是「逆選擇已內含」的證據本身）；Stage 0 的 Δ=0
**不可外推**成儀器對任意資料更動穩健；仍非可交易宣稱（佇列位置未建模，
definite-fill 為上界）；f1 mean 在 B2 下更負（−2.670）；`chain_med` f2、
`chain_q1` f3 與 `results_stage1.tsv` 的 `chain_med_med4` 的 ±0.001 為四捨
五入順序差異（逐筆層 K1b max|dev|=0），表格**除 `chain_med` f2 外**一律引
frozen literal（f2 留重算值才能讓 §4.2 的逐折 Δ 減得起來，見
`reports/stage1.md` §7）；G1 的樣本數下限**刻意比 frozen 嚴**（用各變體
自己的 `n_chain` 而非 frozen 的 `n_ev`），非「一字未動」。

## 後果（卡片 9）

- **關掉的軸**：「fallback 計價時點是否為隱患」——已量化，不需再問。
- **開啟的 thread**：(a) 進場側 `ent_ok` 的 `[et+60s, et+120s)` 窗是否有
  同型時點問題（本卡未碰）；(b) frozen `stage_metrics2` 收尾那行寫死篩
  `set == "E1"` 的顯示瑕疵，值得一個小 PR 修掉（本卡刻意不修，以保 Stage 0
  的 byte-identical 性質）。
- **未開**：任何部署層動作。

## 產出物

| 檔 | 內容 |
|---|---|
| `design.md` | FROZEN 設計 |
| `campaign.yaml` | campaign 卡 |
| `results_stage0.tsv` / `results_stage1.tsv` / `results_stage1_events.tsv` | T0 結構化紀錄 |
| `reports/T1_brief.md` | T1 簡報 |
| `reports/stage0.md` / `reports/stage1.md` | Stage 0 對照表 / T2 完整報告 |
| `reports/fig1_cumnet_vs_null.png` 等三張 | 標配圖 |
| `tools/fbtime_probe.py` / `tools/fbtime_figs.py` | 探針與繪圖 |
