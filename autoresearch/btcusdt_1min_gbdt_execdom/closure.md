# closure.md — btcusdt_1min_gbdt_execdom(gbdt 監督 probe 第十輪,2026-07-21 結案)

**判定:雙記錄件 = L-XD01(選點軸)+ R-XD01(執行 bracket 未決 +
L2 規格書);R-TQ01 維持立案、邊界精修**
design FROZEN 2026-07-21(commit 070a4c4,裁決點 A–K 全預設);
Phase 1 GT-F **1/4 FAIL**;Phase 2 bracket **UNDECIDED(分支②)**。

## 1. 一句話

R-TQ01 的深尾 maker 淨值是真的,但(一)它的 operating point 無法
從 train-tail 讀數部署誠實選出——in-sample 偏置有**兩個方向**
(L-TQ01 過緊/本輪過鬆),絕對座標化不救選點;(二)OHLC 執行
bracket 把執行風險**定位到出場腿**:進場端 fill rate 89–99%、
逆選擇 med −0.48bps 皆良性,穿價成交+Close 出場四折全正 med +8.59,
唯 worst-of-exit-bar 計價(bar 單邊振幅 6–9bps)打負 Q1 −1.48 →
OHLC 粒度無法裁決,L2 出場時刻 spread/mid 為裁決資料。

## 2. L-XD01:部署誠實選點的第二失敗模式(過鬆方向)

- **GT-F 1/4**(p_side,h60):τ* = [0.455/0.340/0.440/0.340],
  f1/f3 塌到網格底;test 單點 net@mk2 [+1.08/−1.56/+0.70/−1.62]
  Q1 −1.58、tk10 med −8.43、f0 +1.08 < null p95 +3.09(q̂=0.79,
  net5 欄)。唯 F3(容量)過。|score| 對照臂同型 1/4(Q1 −1.17)。
- **機制**:train-tail 是 in-sample 樣本,整條 net curve 幾乎處處
  ≥+10bps(f3 網格底即 +10.40)→ min-τ(容量優先,凍結理由=
  避開 L-TQ01 尖點 curse 入口)滑到最寬點,該點 test ±1.5bps。
  與 L-TQ01(in-sample 過信→極端門檻→test 入選僅名目 21–46%)
  合併:**in-sample 選點偏置是雙向的,方向不可先驗預測**(第九輪
  「v3 緊/v5 鬆 2.3×」載體依賴的規則層複現)。
- **教訓(未來 tail/operating-point 宣稱的預設)**:任何「部署時
  如何選 τ」的方案,其選點段必須與 fit 樣本不重疊(walk-forward
  持出段或 inner-val),train-tail(in-sample)讀數只可當記錄;
  test 側同規則 τ*(0.59–0.64,f1 無解)與 train 側錯位 +0.15~0.30
  即偏置量刻度。post-hoc p_side 0.650 四折全正(+20.84/+17.75/
  +29.30/+19.29)複核成立,但屬 test 分位洩漏形,gate 永久禁用。
- 選點軸(operating point 部署誠實化)**在 train-tail 資訊面下
  關閉**;復活條件 = 換選點資訊源(獨立持出段),非換規則形。

## 3. R-XD01(記錄件):執行 bracket 未決,執行風險定位到出場腿

評估點 = 第九輪 q=1% 錨 fallback(|score|,per-fold tau_q,叢集
去重首 bar n=420/283/503/368;`net_all@mk2` med **+8.05** = R-TQ01
去重 literal 零 fit 復現 = 會計一致性錨)。

- **進場腿良性(本輪主要新事實)**:
  - fill rate 89.5–96.5%(穿價格)/93.3–98.9%(touch 格)——
    1-min bar 穿越密度下「maker 未成交風險」非瓶頸;
  - 逆選擇直測 E[side·r|filled]−E[side·r|all] med **−0.48bps**
    (最重 f0 −2.31)——L-CA03 的刀鋒恐懼在此載體/門檻下未實現,
    filled-only 淨值吸收後仍四折全正(悲觀格 med +8.59);
  - taker next-open 退化 med −0.13bps ≈ 零(訊號bar收盤下市價單
    的時滯代價可忽略)。
- **出場腿 = 全部剩餘不確定性**:出場計價 Close_{t+h} → worst-of-
  bar 退化 −6.3~−8.6bps/折(= bar 單邊振幅),悲觀格判定統計量
  [+11.85/+3.64/−2.66/−1.09] Q1 **−1.48** FAIL → bracket 未決。
  edge 幅度(gross ~+10bps/筆)與 t+h bar 振幅同尺度,OHLC 無法
  分辨「Close 附近出場」與「最差價出場」兩個世界。
- **L2 資料需求規格(義務產出,report §3.4 全文)**:優先序=
  出場時刻 L1 bid/ask(mid±half-spread 實測,bracket 收斂為單點)
  > aggTrades 佇列模擬/逆選擇 mid 漂移直測。aggTrades 免費
  (data.binance.vision)可先行;bookTicker 歷史需自錄或購買。
- **不改變**:R-TQ01 維持立案(不升級不降級,邊界精修);不加冕;
  不重開 RL/sizing/已關 13 軸。

## 4. 方法學(可複用)

1. **零 fit 執行 probe 模板**:錨點 proba npz(第九輪 NoGo 慣例
   修訂的直接受益者——本輪 Phase 2 全零 fit)+ OHLC 直讀 v3 npy
   欄 1–4(raw↔v3 Δ=100,構造上與 `pos` 對齊;smoke 以 raw npy
   5000 抽樣列交叉驗證)。
2. **fill proxy 會計**:限價=signal bar close → 成交價=r 基準價,
   filled-only 淨值零重算,逆選擇由成交條件期望內生;touch/穿價
   雙格 + worst-exit 出場加嚴 = OHLC 可得的最寬誠實 bracket。
3. **battery_from_mask**:t9.battery 會計泛化到任意選擇 mask
   (p_side 等絕對座標),smoke 對凍結件全欄位 bit-identical。
4. **train-tail p 流入 npz**(`p_tr/r_tr/pos_tr`,8 件錨點限定
   同檔覆寫,既有鍵逐位不變)——未來任何選點研究零 fit 可跑。
5. bit-identical 第七度零事故(8 regen × 三層 assert:score_ic
   literal + battery 12 欄 literal + npz 鍵)。

## 5. 前進方向

- RL NoGo 不變(根因 A);監督端 13 軸 + 選點軸(train-tail 面)
  窮盡;唯一前進 = 新資料模態過離線 oracle-MI gate,或
  **R-TQ01 執行域的 L2 裁決案**(規格書已列,aggTrades 免費部分
  可先行;裁決對象仍 = v3_C00 凍結錨 q=1% 深尾,訊號層零需求)。
- 若未來重訪選點:資訊源必須是與 fit 不重疊的持出段(L-XD01);
  規則形(min-τ/尖點)是次要自由度,兩方向皆已見失敗例。
