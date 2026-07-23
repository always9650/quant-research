# design.md — BTCUSDT L2 執行裁決 pilot(aggTrades 先行,2026-07-23)

**狀態:FROZEN(commit 即凍結;事件集 literal、抽樣計畫、M1–M4
定義、P1/P2 判準預註冊)**

> R-XD01 L2 需求規格書(execdom report §3.4)的 aggTrades 先行
> 執行:bookTicker 歷史不免費(L-MO19),tape(逐筆成交)可把
> OHLC worst-in-bar bracket 收斂為 tape 實測點,並直測 maker fill
> 現實性與逆選擇。**裁決客戶:R-TH01(計價縫隙)+ R-DC01(若
> design_supp C2 PASS;maker 依賴)**。資料 = Binance **spot**
> aggTrades(與 klines 資料源一致;data.binance.vision 免費)。

## 1. 事件集(全 literal,零新選擇)

- **E1 = R-TH01 test 叢集**:npz test `p` 流、τ* [0.700, 0.480,
  0.620, 0.600]、sgn≠0、叢集去重首 bar;exit = entry+60 bar。
  **免費錨(硬性)**:E1 叢集 mean net@mk2(Close 會計)必須逐位
  重合 R-TH01 net_clu literal [+24.72, −1.45, −1.97, +3.04]
  (exit_oracle slf1 已建立此不變式)。
- **E2 = R-DC01 test 叢集**(條件件:design_supp C2 判 PASS 才
  納入;τ_dir^cap literal 見 results_supp_dc.tsv;每抽樣日上限
  50 events,seed 20260726)。

## 2. 抽樣計畫(預註冊)

- fold test 視窗:f0 2018-07-09→09-27 / f1 2019-08-11→10-30 /
  f2 2020-09-11→11-30 / f3 2021-10-13→12-31;
- 每折自「含 ≥1 個 E1 事件之日」中抽 **15 天**(seed 20260726,
  不重複均勻抽);抽樣日內 E1 全收;
- 資料落 `Datas/l2/aggTrades/`(不入 git);逐日 zip 直讀。
- 樣本量下限:per fold E1 events ≥ 100,不足 → 該折記錄不判。

## 3. 讀數 M1–M4(per event;aggTrades 欄位 ts/price/qty/isBuyerMaker)

- **M1 出場分鐘 tape**:exit bar 分鐘內 taker-buy VWAP − taker-sell
  VWAP = **spread proxy**;mid proxy = 兩者均值;分鐘內無雙邊成交
  → 該 event 記 NaN(計數入報告)。
- **M2 計價縫隙單點化(主讀數)**:taker 出場 tape 價 = exit 分鐘
  **最後 5 秒**成交 VWAP ∓ half-spread(side 適向);
  Δ_exec = side·log(P_tape/P_close)×1e4 vs Close 系會計;
  per-fold med Δ 應落在 OHLC bracket [悲觀, 0] 內。
- **M3 maker fill 現實性**:進場限價 = entry bar Close,掛於分鐘
  末;60s 內(300s 雙報)**definite fill** = ∃成交價嚴格穿過限價;
  touch-only 與 level 消耗量另記(佇列未知 = touch 帶上界);
  出場 maker(限價 = exit bar Close)同測(規格書 a 優先項的
  tape 版)。
- **M4 逆選擇**:mid proxy 自掛單分鐘至 fill/timeout 的 side 向
  漂移(bps)。

## 4. 判準(預註冊)

- **P1 計價縫隙**:per-fold med Δ_exec(taker 出場)絕對值 ≤ 2bps
  且 E1 tape-exec 淨值(mk2 進場 + taker tape 出場)med-over-folds
  > 0 → **R-TH01 計價縫隙非致命(悲觀格 worst-in-bar 證實過度
  保守)**;若 tape 出場把 med 打負 → 執行域 NoGo 強化,R-TH01
  降級。
- **P2 maker 依賴**:進場 definite-fill(60s)per-fold med ≥ 80%
  → maker 進場現實(R-XD01 OHLC 樂觀估計 89–99% 的 tape 檢驗);
  出場 maker definite-fill ≥ 80% → maker 出場現實(= R-DC01
  tk10 邊際正的敏感性即解)。
- E2(若納入)同 M1–M4 全報,判讀併入 P1/P2 敘述,不另設 gate。

## 5. 紀律與輸出

- 工具 `tools/feature_diagnostics/l2_exec_pilot.py`
  (--stage plan/fetch/metrics;plan 產 manifest、fetch 冪等下載、
  metrics 產 TSV);/worktree;下載總量預估 <1GB;
- 輸出 `autoresearch/btcusdt_1min_l2_exec/{design.md,
  results_manifest.tsv, results_m1m4.tsv, reports/, closure.md}`;
- test 面:E1/E2 為已發表 entries 的**執行計價**量測,非新訊號
  選擇;不引入任何依 tape 結果的選擇回饋。
- pilot 定位:15 天/折抽樣的第一輪;若 P1/P2 灰,加抽為後續輪
  (記名),不在本 design 內。
