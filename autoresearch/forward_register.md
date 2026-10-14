# 前向登錄表（正本）

> 建立：2026-10-13（HH-776）。依據：使用者 2026-10-13 逐項裁決，推導過程見 hub `docs/drafts/forward-register-draft-2026-10-13.md`（§1、§7～§11）。
> 本檔為手寫登錄表；campaign 的 `stage: forward` 與 `autoresearch/index.md` 為其機器可讀對應（索引由 `tools/research_index/build_index.py` 生成，不手改）。
> 代號見 [GLOSSARY](GLOSSARY.md)。ForwardLedger 狀態欄為 2026-10-13 當日快照，之後以 ForwardLedger repo 為準。

## 收件規則（使用者裁決）

1. **凍結讀數為正 → 收。**
2. campaign 判 **NoGo／Noise**、但**子配方零滑價為正**者：「最大值那一臂」與「**同池隨機對照 p95**」**同時**進前向，兩條線並記，才看得出差距是否真的存在。
3. 台股項目的成本與價格線一律並報三條：零滑價（窗內 VWAP）、模型滑價（0.5×sd）、實際可得價代理＝**窗內最差 1 分 K**；成本檔 58.5／47.1／38.0 bps 全記。
4. 隨機對照：每日以固定 seed 抽 200 組同池隨機 k 籃子，逐組存當日報酬（或存 seed＋池快照以重建）；p95 對整段期間的中位取分位，不可每天只存一個 p95。
5. 多項的讀數落在**已花掉的面**（DEV inner-val 或 TEST），不是凍結面；前向的角色是「第一個乾淨讀數」，不是驗證凍結讀數。

## 登錄表

| # | 組 | campaign／配方 | campaign id | 收件理由 | 進前向的最大臂 | 同池隨機對照 | ForwardLedger 狀態 | 下游 issue |
|---|---|---|---|---|---|---|---|---|
| A1 | A | W1v2（`well_frozen1`，L-WF1-02） | BTC4H-REG-001 | Refine；frozen +0.380，扣 funding +0.351 | w1v2（HGB meta-keep） | — | `w1v2` 已上線；HH-695 已進 MLflow | — |
| A2 | A | R2 lead-lag（`well_frozen1`） | BTC4H-REG-001 | Refine；frozen maker +0.569／taker +0.432 | r2_conviction | — | `r2_conviction` 已上線 | — |
| A3 | A | keep vs no-keep shadow（`well_gen8`） | BTC4H-LBL-006 | GateFail；frozen nokeep +0.205，Δ+0.175 | w1v2_nokeep | — | `w1v2_nokeep` 已上線 | — |
| A4 | A | FOMC 棄權 shadow（`well_gen7`） | BTC4H-LBL-005 | GateFail；只有 dev Δ+0.431，無凍結讀數；使用者裁決保留 | w1v2_fomc_abstain | — | `w1v2_fomc_abstain` 已上線 | — |
| A5 | A | band(336∧720) shadow（`well_gen11`） | BTC4H-HOR-001 | GateFail；只有 dev Δ+0.267，無凍結讀數；使用者裁決保留 | band336_720 | — | `band336_720` 已上線 | — |
| A6 | A | 720h 慢載體 shadow（`rulelib_htf1`） | BTC4H-LBL-011 | **對照、非候選**：NoGo（P9 對 w1v2_nokeep 增量為負），保留當對照，記錄成本低 | tsmom720_shadow | — | `tsmom720_shadow` 已上線 | — |
| B1 | B | W1 原載體每月對帳（`crypto_universal`） | BTC4H-LBL-010 | Keep；OOS 18m +12.6%/yr；wf1 frozen +0.148 | W1 原載體 | — | **無獨立 recipe**；是否已在 w1v2 比較欄**待確認** | HH-779 一併確認 |
| C1 | C | funding carry R-CR1-01（`well_carry1`） | BTC4H-MAC-001 | Refine；**無凍結讀數**（dev +12.2%/yr；well_carry2 壓力 Sharpe 7.57→2.23）；**紙上紀錄，不進 live** | R-CR1-01 | — | 未建 | HH-779 |
| D1 | D | W2 tilt book（`cross_asset_alloc`） | XASSET-PTF-002 | Go；frozen tilt +0.645 vs 等權 +0.517 | W2 tilt（GBDT） | — | P3 未開始 | HH-774（凍結模型）、HH-779 |
| D2 | D | W4 2-sleeve（`cross_asset_equity`） | XASSET-PTF-001 | Keep；**無凍結 OOS**（只有 WF 0.88／1.10），規則式；前向即第一個乾淨讀數 | W4 2-sleeve | — | P3 未開始 | HH-779 |
| E1 | E | tw_xsec N100k5 rank f=0（`tw_stock_xsec_daily`） | TWD-LBL-002 | NoGo 但子配方為正：TEST 中位 +49.6（Q1 +20.3）；最大臂贏同池隨機 p95（−8.5）+58 pp；**錨點 2026-10-14 改 +52.6（20 種子 IQR +47.99～+59.09，HH-830／TWD-DAT-004；原 +49.6 為單種子，在 20 種子中排第 7 低）** | N100k5 rank f=0（HGB） | sticky-rnd（同持續率）＋ roll；p95 −8.5 | P2 | HH-774（凍結模型）、HH-777 |
| E2 | E | strong_move mom20 top-10（`tw_stock_strong_move`） | TWD-LBL-003 | Converge；frozen 2025-01..2026-08 **+117.2%/yr**（輸給 roll null +315.9） | mom20 top-10（規則） | 同池隨機 p95（前向重算） | P2 | HH-777 |
| E3 | E | handbook_dl F001：HD002＋HD011（`tw_stock_handbook_dl`） | TWD-LBL-001 | Noise 但子配方零滑價為正：HD002 +28.5、HD011 +33.2；贏隨機 p95（−3.2／−3.1） | HD002、HD011（兩條都進；LightGBM） | random-K ＋ 同 f 隨機棄權；p95 −3.2／−3.1 | P2 | HH-774（凍結模型）、HH-777 |
| E4 | E | tristate 池臂 1 振幅 × S（`tw_stock_tristate`） | TWD-LBL-004 | NoGo；**取代原 F001 狀態快照**。此臂 @38.0 +9.8，未贏隨機 p95 +10.9（差 −1.1）——前向兩條線並記，看修改後能否超過 | 池臂 1 振幅 × S（k ≤ 10） | 振幅池隨機 k；net@38.0 p95 +10.9 | P2；前置 `TWTBAU1` 爬蟲未建 | HH-777、HH-778 |
| E5a | E | 隔夜 selector：W4 GBDT（`tw_stock_microstructure`） | TWI-MIC-001 | NoGo 但子配方為正：W004 隔夜 @38.0 +26.9（逐折 +51.8／+5.7／+23.8／+29.9） | W004 隔夜（LightGBM） | 同池隨機 k；**研究端 p95 無數值，前向重算** | P2 | HH-774（凍結模型）、HH-777 |
| E5b | E | 隔夜 selector：T001 gainer-1300（`tw_stock_tristate`） | TWD-LBL-004 | NoGo 但子配方為正：@38.0 +26.4（Q1 +18.8）；非預註冊參考臂，只能當 exploratory | gainer-1300 rank1-10（規則） | 同池隨機 k；p95 −3.4 | P2 | HH-777、HH-778 |
| E6 | E | 空方路線 B gap k=10（`tw_stock_daytrading_operator`） | TWI-EXE-001 | NoGo 但子配方零滑價為正：@58.5 +27.9（最差折 +3.1）；+27.9 為 census +42.9 扣 15 bps 的算術，未以 58.5 重跑 | 路線 B gap k=10（空） | **隨機放空**：同 gap 池每日隨機放空 10 檔（研究端未量，須新定義）；另存借券可得性快照、鎖死率 | P2 | HH-777 |

## 不收

| # | campaign | 理由 |
|---|---|---|
| N2 | TWD-PTF-001（`tw_breadth_sizing`） | closure 明寫不開 forward 卡（ΔSharpe +0.22，p≈0.25） |
| N3 | BTC1M-EXE-005（`btcusdt_1min_calib_tape`，R-CT01） | 無前向承諾，已被 L-FT01 判 NoGo 關掉 |
| — | BTC4H-DAT-002（`well_gen12`） | 是決策建議，不是配方；併入 A 組不單獨計數 |

## 待定

| # | 項目 | 狀態 |
|---|---|---|
| N1 | 漲幅榜 forward 卡（`tw_xsec_gainer_track`，TWD-LBL-005） | 無凍結讀數、主臂未過 roll null（p=0.095）；**交 HypothesisLead 決定是否開卡**，未收 |

## 對應的 `stage: forward` campaign（15 個）

BTC4H-REG-001、BTC4H-LBL-006、BTC4H-LBL-005、BTC4H-HOR-001、BTC4H-LBL-011（對照）、BTC4H-LBL-010、BTC4H-MAC-001（紙上）、XASSET-PTF-002、XASSET-PTF-001、TWD-LBL-002、TWD-LBL-003、TWD-LBL-001、TWD-LBL-004、TWI-MIC-001、TWI-EXE-001。

`stage: forward` 只表示「已收進前向登錄」，不改 `status`／`verdict`；任何 verdict 仍以各 closure 為準。
