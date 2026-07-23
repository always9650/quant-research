# closure.md — btcusdt_1min_l2_exec pilot 輪 1(2026-07-23)

**判定:R-L201(記錄件)= 執行面雙裁決達成——maker fill 現實性
tape 檢驗 PASS + Close 出場會計 tape 誠實;經濟面(P1 混成成本臂)
樣本 floor 未達、記錄不判。** design FROZEN 426a6eb;
E1 錨 4/4(R-TH01 net_clu mean literal);60 日檔 / 2575 events。

## 1. 一句話

R-XD01 留下的「出場腿 = 全部剩餘不確定性」在 tape 面收斂:
**出場計價縫隙中位數 ≤0.7bps(悲觀格 worst-in-bar −6~−8.6 確認
過度保守)、maker 兩腿 definite-fill 0.88–1.00**——執行域不是
瓶頸;瓶頸回到訊號經濟本身(肥左尾、抽樣日方差)。

## 2. 讀數

- **P2 maker(PASS,全 8 cells 穩定)**:進場 definite-fill(60s)
  med 0.945(0.88–0.98);出場 maker definite-fill(300s)med
  0.966(0.94–1.00)——mk2 型會計可執行;R-XT01/R-DC01 的
  taker 轉負問題實務上可繞開(60/300s 視窗內)。
- **M2 計價縫隙**:delta_exec(taker tape 出場 vs Close 出場)
  per-fold med [−0.66, −0.34, +0.16, −0.01] bps、q1 ≥ −1.93;
  spread proxy med 0.0–1.3bps。
- **P1 混成成本臂(1bp maker 進 + 5bp taker 出)**:E1 樣本 floor
  (≥100/折)f0=50、f2=69 未達 → 有效折 2 < 3,**記錄不判**
  (工具列印之 FAIL 判定未套 floor,以本檔為準);有效折上
  net_tape med f1 −0.07 / f3 −13.84 = taker 出場臂在肥尾折不經濟,
  但 P2 顯示不需要 taker 出場。
- **抽樣日方差警訊**:f2 抽樣 15 日 E1 med −24 vs 全窗 mean −1.97
  ——execution 讀數(fill/spread/delta)跨 cells 穩定不受影響,
  economics 讀數需加抽(後續輪,記名)。
- M4 逆選擇 mid 漂移:f0/f1 溫和(−0.3~−1.5),f2/f3 抽樣日
  −2.3~−9.6(與抽樣日偏空一致,非 fill 機制問題)。

## 3. 對外部記錄件的影響

- **R-TH01/R-XT01/R-DC01 的 maker 依賴註記 → 大幅緩解**(記錄:
  基於 spot aggTrades definite-fill,佇列位置未建模,touch-only
  帶為上界;bookTicker 面維持 L-MO19 不免費結論)。
- **R-XD01 bracket 未決 → 收斂**:悲觀格過度保守成立;Close 系
  出場會計獲 tape 背書。
- 部署鏈剩餘前置:**肥左尾管理**(supp 輪 C1)與 economics 面
  加抽驗證——執行域本身已不再是開放風險。

## 3b. Round 2 增補(2026-07-23,design_r2 51db7ee,全事件日 + maker-chain)

- **P1r2:PASS(4/4 有效折)**——E1 全事件日(n = 135/6355/222/
  880,floor 全過);maker-chain 部署會計(maker 進場 60s gate、
  maker 出場 300s、fallback taker tape;2/6bps)chain_med
  [+24.81, +4.39, +4.04, +2.86],**med-over-folds +4.22 > 0**;
  進場未成交排除率僅 4–11%。
- **E2(R-DC01)在部署會計下更強**:chain_med [+15.25, +8.77,
  +6.19, +4.77],且 **chain_mean 四折全正 [+3.53, +1.77, +17.75,
  +1.47]**——R-DC01 是目前唯一 med 與 mean 雙正(全功率、tape
  會計)的載體;mean 薄(除 f2),肥尾仍在(chain_q1 −8~−47,
  與 L-TM01 一致)。
- **輪 1 抽樣 artifact 證實**:f2 E1 net_tape med 抽樣 −24 →
  全功率 +0.37;計價縫隙全功率再確認(delta med ≤0.9bps);
  P2 全樣本重確認(進場 0.89–0.96 / 出場 0.95–0.99)。
- E1(R-TH01 點)chain_mean 仍混合([+20.79, −2.08, −4.10,
  +1.36])——部署面優先序:R-DC01 > R-TH01 點。

## 4. 檔案與下一步

design.md / results_{manifest,events,m1m4,summary}.tsv / plan_notes;
工具 tools/feature_diagnostics/l2_exec_pilot.py(plan/fetch/metrics;
curl 冪等下載,Datas/l2/ 不入 git)。
下一步選項:(i) 加抽輪(全事件日或 40 天/折)補 P1 經濟面功效;
(ii) 佇列建模(需 bookTicker,不免費);(iii) 尾部管理設計輪
(stop 家族已死於 L-XO01 的出場**決策**軸,但 sizing/風控層外掛
未關——注意與 L-AS01(TW)的邊界)。不自動執行。
