# round10_report — btcusdt_1min_gbdt_execdom(2026-07-21)

design FROZEN 070a4c4(裁決點 A–K 全預設);工具 merge 492bfea;
Phase 1 結果 96e7509;Phase 2 結果 4b7011d。訊號層零新 fit
(唯一例外 = v3 C00 8 重生,三層 bit-identical 全過)。

## 0. 一句話

**Phase 1(GT-F 1/4 FAIL)**:絕對座標 operating point 無法用
train-tail min-τ 規則部署誠實選出——in-sample 過鬆偏置(τ* 落網格底,
覆蓋 79–99% test bar);**Phase 2(bracket UNDECIDED)**:OHLC fill
proxy 把 R-TQ01 的執行風險**定位到出場腿**——fill rate 89–99%、
逆選擇 med −0.48bps 皆良性,穿價成交+Close 出場四折全正 med +8.59,
唯 worst-exit 計價打負 Q1 −1.48 → L2 需求 = 出場時刻 spread/mid。

## 1. smoke(6/6 PASS,merge 前)

1. `battery_from_mask` ≡ 第九輪凍結 `t9.battery`:4 玩具 τ + 3 真實
   npz 流 τ(含 tau_q 兩點),全 11 欄位 bit-identical;
2. p_side 座標玩具例(side 解析、sgn=0 排除、叢集)手算全過;
3. fill proxy 手算玩具例(7-bar OHLC:touch-vs-穿價、worst-exit、
   next-open/worst taker)全過;
4. τ* 選點規則玩具例(min-τ 取點、無解→NaN)全過;
5. OHLC 對齊:raw↔v3 列偏移 **Δ=100**(warmup 剪列),5000 抽樣列
   OHLC 全等;8 npz `r` vs v3 close 重算 max|diff|<1e-6;pos 全在
   fold-test 範圍;DEV_END 日曆 assert 過;
6. 網格 literal(87 p_side / 71 |score|)。

## 2. Phase 1:重生 + frontier + GT-F

### 2.1 重生(8 fits,~31s/fit)

v3 C00 × h{30,60} × f{0..3}:score_ic 對第七輪 TSV literal 8/8、
battery 12 欄 × 3q × 8 cells 對第九輪 `results_topq.tsv` literal
全過、npz 既有鍵(p/r/pos/tau_q)逐位不變;`p_tr/r_tr/pos_tr`
(train-tail 115k 部署誠實流)補入 8 npz(裁決點 K)。
**saga bit-identical 第七度零事故。**

### 2.2 部署誠實選點(裁決點 C)與其失敗模式

τ*(p_side,h60,train-tail min{τ: net@mk2≥+10bps 且 n≥500}):

| fold | τ* | train-tail n / net | test n / net@mk2 | test net@tk10 |
|---|---|---|---|---|
| 0 | 0.455 | 83,677 / +10.31 | 90,893 / **+1.08** | −6.92 |
| 1 | 0.340 | 112,533 / +13.56 | 110,555 / **−1.56** | −9.56 |
| 2 | 0.440 | 40,095 / +10.19 | 41,238 / **+0.70** | −7.30 |
| 3 | 0.340 | 115,000 / +10.40 | 114,942 / **−1.62** | −9.62 |

**機制**:train-tail 是模型的 in-sample 樣本,整條 curve 幾乎處處
≥+10bps(f3 在網格底 0.340 即 +10.40,選中 100% tail bar)——
min-τ(容量優先)規則因此滑到最寬點,該點 test 淨值 ±1.5bps。
這是與 L-TQ01 互補的**第二失敗模式**:L-TQ01 是 in-sample 過信
→過緊門檻(H02 τ₅%≈0.86,test 入選僅名目 21–46%);本輪是
in-sample 過鬆→門檻塌到網格底。兩個方向合併說明:**operating
point 不能從 train-tail 經濟讀數誠實選出**,絕對座標化(p_side)
不改變這一點(|score| 對照臂 1/4 同型 fail:Q1 −1.17/med −8.05)。

### 2.3 GT-F(h60,p_side)1/4 FAIL

- F1 per-fold net@mk2 Q1 = **−1.58** > 0 FAIL
- F2 net@tk10 med = **−8.43** > 0 FAIL
- F3 n_live ≥50 全折 PASS(9 萬~11 萬 bar,容量不缺)
- F4 f0 +1.08 < 第九輪 null p95 +3.09(net5 欄,q̂=0.79)FAIL

### 2.4 校準與 post-hoc 對照(記錄件,gate 禁用)

test 側同規則 τ*:f0 0.590 / f1 **無解** / f2 0.590 / f3 0.640
(vs train 側 0.340–0.455,錯位 +0.15~0.30;f1 test 整條 curve
不達 +10bps = 第九輪 f1 肥尾折的再現)。

post-hoc p_side=0.650 單點(2026-07-21 快掃先驗的複核,test 分位形):

| fold | n | hit | net@mk2 | net@tk10 | net_clu@mk2 |
|---|---|---|---|---|---|
| 0 | 1,902 | 0.694 | +20.84 | +12.84 | +17.77 |
| 1 | 386 | 0.749 | +17.75 | +9.75 | **−7.13** |
| 2 | 231 | 0.636 | +29.30 | +21.30 | +18.50 |
| 3 | 573 | 0.604 | +19.29 | +11.29 | +6.87 |

四折全正複核成立,**但該點只能 post-hoc 看見**——train-tail 規則
選不到它(min-τ 停在更寬處),test 分位選點是 gate 禁用的洩漏形。
另 f1 的叢集去重欄 −7.13 顯示 0.65 點的 f1 正值靠叢集內重複計數。

### 2.5 h30 transfer(記錄)

鏡像規則 τ*₍h30₎ 與 h60 τ* 套用兩讀數 med 皆 +0.07——與 h60 同型
(選點過鬆,test 淨值歸零帶)。

## 3. Phase 2:OHLC 執行 bracket(fallback 錨點)

評估點 = 第九輪 q=1% 錨(|score| ≥ tau_q[0],per-fold
[0.4165/0.4200/0.3534/0.3645]);單位 = 叢集去重首 bar
(n = 420/283/503/368 = 第九輪 R-TQ01 叢集數 literal 重合);
一致性錨:`net_all@mk2`(Close 出場)= [+20.46/+9.45/+3.80/+6.65]
med **+8.05** = R-TQ01 去重會計 literal 零 fit 復現。

### 3.1 fill proxy(裁決點 F)

| fold | 樂觀 fill | 悲觀 fill | 樂觀 net_fill | 悲觀 net_fill | adv_sel(悲觀) |
|---|---|---|---|---|---|
| 0 | 93.3% | 89.5% | +18.99 | +18.15 | −2.31 |
| 1 | 96.5% | 94.7% | +9.66 | +9.68 | +0.22 |
| 2 | 97.0% | 91.3% | +3.34 | +2.61 | −1.19 |
| 3 | 98.9% | 96.5% | +7.19 | +7.49 | +0.85 |
| med | — | — | **+8.43** | **+8.59** | **−0.48** |

- **fill rate 89–99%**:1-min bar 的價格穿越密度下,限價單掛
  signal-bar close 幾乎必成交——「maker 未成交風險」在 OHLC 粒度
  量測下不是瓶頸(touch-vs-穿價僅差 2–6pp);
- **逆選擇直測溫和**:E[side·r|filled]−E[side·r|all] med −0.48bps,
  最重折 f0 −2.31bps——遠低於 L-CA03 前例的「+1bp 折讓即翻負」
  恐懼帶對應的量級,且 filled-only 淨值吸收後四折仍全正;
- 全 bar 單位(輔助欄)同型更佳(悲觀 med +11.56),無翻轉。

### 3.2 出場腿:worst-exit(裁決點 G)與 taker stress

- **悲觀格判定統計量**(穿價成交 + worst-exit):
  [+11.85/+3.64/**−2.66**/**−1.09**],Q1 **−1.48** → FAIL;
- 出場計價從 Close_{t+h} 換 worst-of-bar 的退化 = −6.3~−8.6bps/折
  ≈ t+h bar 的單邊振幅——**執行風險全部集中在出場腿的 bar 內
  計價不確定性**,進場腿(fill+逆選擇)合計僅 ~−0.5bps;
- taker stress(記錄):next-open 退化 med **−0.13bps**(訊號bar
  收盤下市價單幾乎無代價);worst-of-next-bar −8.34bps(同為 bar
  振幅尺度)。

### 3.3 bracket 判定:UNDECIDED(預登記分支②)

樂觀格 med +8.43 > 0 且悲觀格 fail → **未決記錄件**。OHLC 粒度
給出的是 [Close 出場, worst-of-bar 出場] 的寬 bracket(寬度≈bar
單邊振幅 6–9bps),真實出場成交價(限價出場的 fill 率/市價出場的
實際滑價)落在其間,OHLC 無法裁決。

### 3.4 L2 資料需求規格(判定樹分支②的義務產出)

| 標的欄位 | 用途 |
|---|---|
| L1 best bid/ask 快照(事件驅動或 ≥1s;Binance USDT-M `bookTicker`) | (a) 出場時刻 mid±half-spread 實測 → worst-exit bound 收斂為單點;(b) 進場限價相對 bid/ask 位置 → touch-vs-穿價 fill 帶收斂 |
| 逐筆成交流(`aggTrades`:ts/price/qty/aggressor side;官方 data.binance.vision 免費) | (c) 掛單存續期內成交量消耗 → 佇列位置模擬(touch 時是否輪到我方);(d) 逆選擇以掛單期間 mid 漂移直測 |

優先序:出場腿(a)>(b)(c)(d)——本輪已證進場端良性,bracket 寬度
全來自出場計價。`aggTrades` 免費可先行;`bookTicker` 歷史需自錄或
購買(L-MO19 免費面窮盡結論不變)。

## 4. 判定彙總

| 項 | 結果 |
|---|---|
| GT-F(Phase 1) | 1/4 FAIL → 記錄件;R-TQ01 維持 top-q 相對座標形 |
| bracket(Phase 2) | UNDECIDED(樂觀 +8.43 正/悲觀 Q1 −1.48 負)→ 記錄件 + L2 規格書 |
| R-TQ01 狀態 | 維持立案;邊界精修:執行風險定位到出場腿,進場端(fill 89–99%/逆選擇 −0.48)OHLC 粒度量測良性 |
| 不觸發 | RL/sizing/已關 13 軸不重開;不加冕 |
