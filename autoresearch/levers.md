# 翻案條件總表（levers）

> 由 `tools/research_index/build_levers.py` 從 `lessons.yaml` 的 `flips_if`（空則取 `closure.md` 的復活條件）生成，**不手寫**。
> 條件原文照抄；同一變因 ≥ 3 條 lesson 標「升格候選」。closure.md 來源的條件是 campaign 層級（同 campaign 的 lesson 共用）。
> 共 204 條 lesson：9 條有記載條件，195 條沒有（見末節）。

## 新資訊源（on-chain／cross-asset／獨立持出段）（5 條）　⬆ 升格候選

使用者控制得了嗎：是（資料源）

- **L-TT01**（NoGo）出場時點軸關閉（K2：統計活、經濟死）：τ* 對 label-roll null rank IC 6/6 過（med 0.091–0.137 vs null 0… [report](btcusdt_1min_gbdt_tte/closure.md) [closure](btcusdt_1min_gbdt_tte/closure.md)
  - 條件原文（closure.md）：要復活需 (i) 新資訊源改變條件分佈形狀(壓尖 U 型),或 (ii) 成本結構 <1bp/RT——兩者都是根因 A / 執行域問題,不是標籤工程問題。
- **L-TT03**（NoGo）TTE 回歸精修：GT1 18/18、GT2(雙分層)18/18、GT-D 1/18(貼線)、GT3 0/8；回歸只是把同一坨高熵質量的讀出點從均值換成中位數，… [report](btcusdt_1min_gbdt_tte_reg/closure.md) [closure](btcusdt_1min_gbdt_tte_reg/closure.md)
  - 條件原文（closure.md）：出場擇時復活條件 收緊為:新資訊源必須實際壓縮 τ 的條件 IQR(qdiag 可直接驗,門檻: predicted IQR ≪ 邊際 IQR),或成本 <1bp/RT。
- **L-HP01**（NoGo）HGB 超參數（容量/正則/boosting）軸關閉：GT-H1 0/3、GT-H2 fail；前六輪統計層結論獲容量軸免疫背書，錨不換 [report](btcusdt_1min_gbdt_hgbparam/closure.md) [closure](btcusdt_1min_gbdt_hgbparam/closure.md)
  - 條件原文（closure.md）：輕更不行),出場擇時復活條件(新資訊源實壓條件 IQR)未被觸碰, 維持關閉。
  - 條件原文（closure.md）：先過離線 oracle-MI gate**;出場擇時復活條件維持收緊版(新資訊源實壓 τ 條件 IQR 或成本 <1bp/RT)。
- **L-HP02**（NoGo）HGB 超參數 × v5 交互軸關閉：GT-V2 0/4、GT-V1 交互項≈0、GT-Q 未觸碰；L-3C03 獲超參數不變性背書（v5 表徵軸雙重終局） [report](btcusdt_1min_gbdt_hgbparam_v5/closure.md) [closure](btcusdt_1min_gbdt_hgbparam_v5/closure.md)
  - 條件原文（closure.md）：on-chain / cross-asset)先過離線 oracle-MI gate**;出場擇時復活條件維持 收緊版(新資訊源實壓 τ 條件 IQR 兩折同向 + 經濟 <1bp/RT)。
- **L-XD01**（NoGo）執行域選點軸：Phase 1 GT-F 1/4 FAIL，選點軸關閉為記錄件 [report](btcusdt_1min_gbdt_execdom/closure.md) [closure](btcusdt_1min_gbdt_execdom/closure.md)
  - 條件原文（closure.md）：關閉**;復活條件 = 換選點資訊源(獨立持出段),非換規則形。

## 成本結構（maker 費率／現貨腿成本／持倉成本 h）（7 條）　⬆ 升格候選

使用者控制得了嗎：是（成本結構、交易場所）

- **R-FB01**（GREY）frozen maker-chain 的 taker fallback 帶 300 秒 look-ahead：用出場分鐘價格，為一筆要到 xt+360s 才知道… [closure](btcusdt_1min_fbtime/closure.md)
  - 條件原文（flips_if）：h > 0.375 bps/h（H=60min ⇒ 每筆 0.375 bps）吃光 B2 的 G2 chain_med 餘裕 ⇒ G2 翻 False。cost_model.md §1 的 h 區間 0.02–1.25 橫跨此門檻：wf1 funding 0.02 與基準費率 0.1 之下仍過，高費率 regime 0.1%/8h ≈ 1.25 必翻。另：判準若改用等權彙總而非 med₄，B2 已為負（−2,753.7 bps），不需要任何 h 就翻
- **L-TT01**（NoGo）出場時點軸關閉（K2：統計活、經濟死）：τ* 對 label-roll null rank IC 6/6 過（med 0.091–0.137 vs null 0… [report](btcusdt_1min_gbdt_tte/closure.md) [closure](btcusdt_1min_gbdt_tte/closure.md)
  - 條件原文（closure.md）：要復活需 (i) 新資訊源改變條件分佈形狀(壓尖 U 型),或 (ii) 成本結構 <1bp/RT——兩者都是根因 A / 執行域問題,不是標籤工程問題。
- **L-TT03**（NoGo）TTE 回歸精修：GT1 18/18、GT2(雙分層)18/18、GT-D 1/18(貼線)、GT3 0/8；回歸只是把同一坨高熵質量的讀出點從均值換成中位數，… [report](btcusdt_1min_gbdt_tte_reg/closure.md) [closure](btcusdt_1min_gbdt_tte_reg/closure.md)
  - 條件原文（closure.md）：出場擇時復活條件 收緊為:新資訊源必須實際壓縮 τ 的條件 IQR(qdiag 可直接驗,門檻: predicted IQR ≪ 邊際 IQR),或成本 <1bp/RT。
- **L-HP01**（NoGo）HGB 超參數（容量/正則/boosting）軸關閉：GT-H1 0/3、GT-H2 fail；前六輪統計層結論獲容量軸免疫背書，錨不換 [report](btcusdt_1min_gbdt_hgbparam/closure.md) [closure](btcusdt_1min_gbdt_hgbparam/closure.md)
  - 條件原文（closure.md）：輕更不行),出場擇時復活條件(新資訊源實壓條件 IQR)未被觸碰, 維持關閉。
  - 條件原文（closure.md）：先過離線 oracle-MI gate**;出場擇時復活條件維持收緊版(新資訊源實壓 τ 條件 IQR 或成本 <1bp/RT)。
- **L-HP02**（NoGo）HGB 超參數 × v5 交互軸關閉：GT-V2 0/4、GT-V1 交互項≈0、GT-Q 未觸碰；L-3C03 獲超參數不變性背書（v5 表徵軸雙重終局） [report](btcusdt_1min_gbdt_hgbparam_v5/closure.md) [closure](btcusdt_1min_gbdt_hgbparam_v5/closure.md)
  - 條件原文（closure.md）：on-chain / cross-asset)先過離線 oracle-MI gate**;出場擇時復活條件維持 收緊版(新資訊源實壓 τ 條件 IQR 兩折同向 + 經濟 <1bp/RT)。
- **L-RL1-06**（NoGo）成交量條件性複驗收口：條件性符號普遍但顯著性不足（10/10 為正、中位 +0.846，遮罩 shift null p95 0.54–0.78，僅 2/10 過… [closure](rulelib_htf1/closure.md)
  - 條件原文（closure.md）：可重開條件：W1 執行成本確定落在 maker 域 **且** 改用 4h 決策時鐘——兩個前提目前都不成立（L-S6M-01 maker 重放有效成本 ≈ taker；L-WC1-01 快時鐘零價值）。
- **L-CR2-01**（GateFail）funding carry 的跨幣排序訊號真實存在（X1_3 年化 +6.3413% 高於 random-3 200 抽的 max +6.3177%，經驗 p … [closure](well_carry2/closure.md)
  - 條件原文（flips_if）：X1n_* 無遲滯臂的可行性——現貨腿成本降到 ≤ 2 bps/腿時重測該臂（其唯一死因是換手成本 −4.98%/yr）。明確不是『成本下降則橫斷面臂翻身』：成本對 cost_ann 完全線性，外推到現貨 2 bps/腿仍差 5.62pp、現貨全免費仍差 5.56pp，且離 P-1 的 +15.9% 更遠——成本軸已被本卡自身封死

## 執行方式（決策時鐘）（1 條）

使用者控制得了嗎：是（執行方式）

- **L-RL1-06**（NoGo）成交量條件性複驗收口：條件性符號普遍但顯著性不足（10/10 為正、中位 +0.846，遮罩 shift null p95 0.54–0.78，僅 2/10 過… [closure](rulelib_htf1/closure.md)
  - 條件原文（closure.md）：可重開條件：W1 執行成本確定落在 maker 域 **且** 改用 4h 決策時鐘——兩個前提目前都不成立（L-S6M-01 maker 重放有效成本 ≈ taker；L-WC1-01 快時鐘零價值）。

## 新的未花過 forward 面（1 條）

使用者控制得了嗎：是（等待資料累積）

- **L-BSZ01**（Converge）橫斷面 breadth 當 sizing 分母（弱市加碼、強市減碼，連續 tilt w=1+λ(1−2u)）在 H=20 動能尾部沒有擇時內容：主載體 mom2… [closure](tw_breadth_sizing/closure.md) [report](tw_breadth_sizing/reports/t2_full.md)
  - 條件原文（flips_if）：在未花過的 forward 面上，exposure-neutral tilt 的 ΔSharpe 超過環狀位移 null 的 p95

## 沒有記載翻案條件（195 條）

不是「不可能翻案」，只是 lesson 與 closure 都沒寫；由 HypothesisLead／作者補，不由 Librarian 推測。

L-AA01, L-MG01, R-L201, L-XO01, L-TM01, L-TC01, L-PD01, L-MO17, L-MO18, L-MO19, L-D12, L-NC09, R-CT01, L14, L09, L17, L18, L01, L16, A1, L-V5G01, L-KEMB-01, L-KEMB-02, L-KEMB-03, L-KR01, L-FOMC01, L-FOMC02, L-FOMC03, L-D05, L-D06, L-D07, L-D08, L-D09, L-D10, L-D11, L-FT01, L-EP01, L-SPOT01, L-S4-01, L-S4-02, L-S4-03, L-S4-04, L-S5-01, L-S5-02, L-S5-03, L-S6-01, L-S6-02, L-S6B-01, L-S6B-02, L-S6B-03, L-WBR1-01, L-WC1X-01, L-CR1-01, L-WC1-01, L-WG6-01, L-WG7-01, L-WG8-01, L-WG9-01, L-WG10-01, L-WG11-01, L-WG12-01, L-WS1-01, L-WSAT1-01, L-WSW1-01, L-WV1-01, L-WTS1-01, L-WF1-01, L-WF1-02, L-WF1-03, L-WF1-04, L-WF1-05, L-WG3-01, L-WG3-02, L-WG3-03, L-V01, L-V03, L-V04, L-V02, L-MO20, L-3C03, L-3C04, L-3C05, L-AL01, L-AL02, L-TT02, L-TQ01, R-TQ01, R-XD01, R-TH01, L-XT01, R-XT01, R-DC01, L-LR01, L-IMB01, L-TWX01, L-TWX02, L-TWX03, L-TWX04, L-TWX05, L-TWX06, L-TWX07, L-TWX08, L-TWX09, L-TSM01, L-TSM02, L-TSM03, L-TSM04, L-TSM05, L-TSM06, L-TSM07, L-TSM08, L-TSM09, L-TSM10, L-TSM11, L-TSM12, L-TSM13, L-TSM14, L-TSM15, L-TSM16, L-BP01, L-BP02, L-BP03, L-BP04, L-BP05, L-BP06, L-OP02, L-OP03, L-OP04, L-OP05, L-OP06, L-OP07, L-OP08, L-TRI01, L-TRI02, L-TRI03, L-TRI04, L-TRI05, L-TRI06, L-TRI07, L-TRI08, L-TRI09, L-MIC01, L-MIC02, L-MIC03, L-HD01, L-UNI-01, L-UNI-02, L-UNI-03, L-UNI-04, L-UNI-05, L-CAE01, L-CAE02, L-CAE03, L-CAA01, L-CAA02, L-CAA03, L-CAA04, L-CAA05, L-CAA06, L-CAA07, L-CAA08, L-CAA09, L-XDA01, L-CA01, L-CA02, L-CA03, L-MX01, L-LH1-01, L-AU1-01, L-RL1-01, L-RL1-02, L-RL1-03, L-RL1-04, L-RL1-05, L-RL1-07, L-S6M-01, L-SD1-01, L-SSL01, L-W1R1-01, L-ES-01, L-ES-02, L-ES-03, L-OP01, L-UNI-06, L-DAT01, L-DAT02, L-DAT03, L-DAT04, L-DAT05, L-BSZ02, L-TWX10, L-GTK01, L-GTK02, L-GTK03, L-GTK04
