# closure.md — btcusdt_1min_gbdt_topq(gbdt 監督 probe 第九輪,2026-07-20 結案)

**判定:Record + NoGo(選擇軸)= L-TQ01 + 記錄件 R-TQ01(GT-E v3 立案)**
design FROZEN 2026-07-20(commit 7e539dc);Phase 1 GT-E:v3_C00 **4/4
PASS**、v5_C00 3/4;Phase 2 GT-T **0/4 FAIL**。

## 1. 一句話

「統計活經濟死」的均值敘事在 **v3-94 深尾 + maker2 執行域**不成立
(saga 首次經濟 gate 通過,僅立案不加冕);但把尾部經濟當**選擇判準**
重做超參數探索是 null——調參零加值,且 tail-selection curse 帶(junk
inner +3.86 / test +1.36 bps)比 score_ic 帶寬一個相對量級。

## 2. R-TQ01(記錄件):maker 執行域可行性立案——v3_C00,非 v5

- **GT-E(v3_C00,h60,c10,maker2 RT,部署誠實門檻)4/4**:
  ①top1% per-fold net +24.10/+16.51/+5.64/+11.95(Q1 +10.37)
  ②top5% med +3.93 ③f0 top5% +13.96 > label-roll null p95 +3.09
  (n=20,帶 [−7.71,+3.09])④top1% 叢集去重 med +8.05。
  輔助:taker10 下 top1% med +6.23(3/4 折正);h30 transfer 4/4 正;
  maker4 敏感度 Q1 仍 >0(對 2→4bps RT 不敏感)。
- **v5_C00 3/4**:E1 被 f1 −8.85 壓死(Q1 −0.51)——2026-07-20 逐筆
  分解 session 的 f1 瀑布肥尾在部署誠實門檻下完整複現;**該 session
  只分解過 v5 preds,v3 深尾本輪首測即全過**。junk 載體(v3 真欄
  +45 假欄)test top5 四折全正(med +2.99)佐證:尾部品質屬 v3-94
  真欄,v5-139 的高維稀釋不只傷 score_ic 也傷深尾(與 L-3C03/L-HP02
  同向)。
- **S36 記錄件**:第八輪 score_ic test 輸家,其 v5 深尾 h60 top1%
  四折 +14.55/+17.54/+32.59/+11.33 全正(含 f1)——score_ic 排序與
  尾部經濟排序脫鉤為真(v5 fold-0 兩判準 rank ρ +0.457,junk
  +0.003)。此為記錄件,不改任何軸狀態(其「選擇協定化」的檢定即
  Phase 2,已 null)。
- **立案≠可交易(design §4.5 明文)**:容量 top1% ≈ 每天 4–6 叢集
  ×中位 1–2 分鐘(v3 420/283/503/368 叢集/80 天折);滑價、maker
  未成交/佇列風險、逆選擇三層全未測。**不自動重開 RL/sizing/已關
  12 軸**;後續若走執行域驗證須獨立立案(maker 成交率模型 + 叢集
  級回測)。
- 錨點 proba npz 16 件入 repo(`preds/`,~28MB)——自本輪起 NoGo
  慣例修訂:錨點 proba 保留,改會計免重跑。

## 3. L-TQ01:經濟判準選擇軸 null + tail-selection curse 首刻度

- **GT-T 0/4**:v5 winner H02(d8/108 葉/lr0.29,score_ic 後段班)
  inner net5 Δ+6.80 bps → test Δ**−1.38**(收縮 −8.2 ≈ 增益的
  120%);per-fold Δ Q1 −3.55;taker10 Δmed −1.37;h30 −2.23。
  表面增益連 junk 帶都進不去(−1.38 < +1.36)= L-HP02 條件 4 模式
  在經濟判準下逐字重演。
- **curse 帶(本輪核心產出)**:junk 零資訊臂完整對稱協定 inner
  **+3.86 bps** / test **+1.36 bps**——未來任何「tail/經濟讀數 +
  選擇」宣稱的預設經驗門檻(對照 L-HP02 score_ic 帶 inner
  +0.0045/test +0.0020;tail 統計量相對訊號尺度寬約一個量級)。
- **機制(為何 tail 判準選擇噪音必然更寬)**:H02 部署誠實門檻
  τ₅%≈0.85–0.87(C00 ≈0.25–0.38),test 入選數僅名目 21–46%——
  激進配置 in-sample score 分佈外擴推高 train-尾段分位數,inner
  選擇獎勵「過信→極端門檻→inner-val 賭中窄尾」;**tail 判準的
  自由度 = net 折間方差 × 門檻分位數×score 分佈形狀交互**,
  score_ic(分佈形狀不變量)沒有第二項。
- **盲區結論**:score_ic 盲區存在(v5 兩判準 rank ρ +0.457、S36
  現象)但**經由選擇協定不可收割**——收割它的嘗試被 curse 吃掉。
  排序基準維持 v3-94 + C00 + score_ic 主判準;監督端第 13 軸
  (選擇判準軸)關閉。
- fold-0 MTF 死區 caveat 本輪最重一次體現:v5 top-8 f0-vs-f123
  排序穩定性 **−0.120**(第八輪 +0.524),尾部最強的 S36 在 f0
  未晉級——tail 讀數把死區效應放大。

## 4. 方法學(可複用)

1. **深尾 battery 常備化**:`--topq-metrics` flag-gated(預設路徑=
   重生 bit-identical assert);per-(config,h,fold,q) hit/gross/
   net@{taker10,maker2,maker4}/叢集數/中位長/叢集去重 net;q 網格
   {1,5,20}% 預登記。工具 `gbdt_topq_probe.py` + `gbdt_topq_gate.py`
   (import 復用 g3/h7/h8 零改動)。
2. **部署誠實門檻**:train 視窗尾段 115k |score| 分位;smoke 校準
   讀數證 in-sample 偏置**方向載體依賴**(v5 鬆 2.3×、v3 緊)——
   design §2B「必然保守」先驗被否證;test-分位版差異已量化(v5 f0
   q1% net +9.36 vs +14.41)。tail probe 一律雙報。
3. **tail 判準的 junk 對稱協定 = 紅線**且成本低(~70min);其帶為
   GO 預設門檻。
4. **叢集去重會計**(E2 式每叢集首 bar 單筆)壓掉 run-length 重複
   計數;top1% 去重後 v3 med 仍 +8.05 = 立案的關鍵穩健性讀數。
5. bit-identical 六度零事故(regen 24 + junk C00 8 + smoke 2;
   L-3C05 模式)。null 遮罩聯動、posctrl strict 慣例沿用。

## 5. 前進方向(不變 + 一條新記錄)

- RL NoGo 不變(根因 A);監督端 OHLCV 單標的 13 軸窮盡;唯一前進
  = 新資料模態先過離線 oracle-MI gate。
- **新記錄**:若未來立案執行域驗證(R-TQ01 後續),對象是 **v3_C00
  凍結錨的 top1% 深尾 @ maker**,不需要任何新模型/新特徵/新調參
  ——瓶頸在執行層(成交率/滑價/容量),不在訊號層。
