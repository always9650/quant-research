# GLOSSARY — 研究代號字典

> 規則：T1 簡報與 issue 留言中，任何代號**首次出現**必須展開或連到本檔。Librarian 維護；缺的代號開 `[Librarian] 補 GLOSSARY` issue。
> v0（2026-09-21）：由 `_common.md`、各 campaign design / spec 抽出；「來源」欄指向定義所在檔。標 `待確認` 者尚未對回原文。

## 裁決與階段

| 代號 | 白話 | 來源 |
|---|---|---|
| Keep / Noise / Refine / Saturate / Converge / Crash / GateFail | TSV `decision` 單詞：保留 / 未過 noise floor / 有改善但未達 / 該軸飽和 / campaign 收斂 / 訓練崩潰 / 未過預註冊 gate | `_common.md` §0.2 |
| NoGo / Go / GREY | campaign 或臂的最終裁決：不進下一階段 / 進 / 灰帶（design **事先**寫好灰帶分支，結果部分通過、落在那個分支裡：量已釘死但不足以裁決 Go／NoGo。例：統計與經濟兩個口徑給出相反的號（`btcusdt_1min_fbtime`：G1／G2 全過、等權淨值翻負）、組合增益為正但薄於最佳單載體（`btcusdt_1min_portfolio_div`）。design 沒寫灰帶分支時，部分通過一律是 NoGo（例：`btcusdt_1min_gbdt_3class` 統計 15/15 過、經濟 15/15 敗）；見 `schemas/campaign.schema.yaml` 的 `verdict`） | closure |
| exploratory / confirmatory / forward / live | campaign 的 `stage`：探索（不預註冊）/ 確認（預註冊）/ 前向紙上交易 / 實單 | `principles/evidence_rules.md` |
| 階 0 / 1 / 2 / 3 | 台股 DL campaign 的四級證據階梯：0 = MI 未過 null；1 = MI 過 null（P-METHO-01 本模態版）；2 = 算術判準四項全過（rank-IC / IR / net@主成本檔 / Q1）且贏 junk；3 = 帶滑價線 > 0 | `tw_stock_handbook_dl/design.md` |
| G0 / G1 / G2 / G3（G0' / G1' / G2'） | 離線→RL 的漏斗閘門：G0 sanity（每段 gross ≥ B）；G1 容錯／retention（進出場延遲後保留多少）；G2 可預測性（MI probe）；G3 RL 注入裁決。加 ' 為 Stage 6 的 observable 版 | `PROMPT_stage5_costmult_demo.md`、`PROMPT_stage6_ta_demo.md` |
| K1 / K2 | 預註冊 kill 條件編號（如 K1 retention 下限） | 各 stage PROMPT |
| P-S5-1、P-HD-06、P-BP-01 … | 凍結預測 ID：`P-<campaign 縮寫>-<序>`；report 必逐條對照命中／未命中 | 各 design |
| L-XXnn | Lesson ID：`L-<campaign 縮寫><序>`（L-S5-03、L-TWX09、L-RC01…）；一行一 ID 在 `baseline.md` §C，結構化版在 `lessons.yaml`。`R-` 前綴是同格式的另一類，見下一列 | `baseline.md` |
| R-XXnn | 部署候選配方（Recipe）ID：與 lesson ID 同格式、換 `R-` 前綴，代表「可被部署、可被後續 campaign 直接繼承或推翻的載體」，而不只是一格地圖。清單＝`lessons.yaml` 中 `grep "^- id: R-"` 的各條；BTC 執行線那四條（R-L201 / R-DC01 / R-CT01 / R-FB01）的血緣見下方「BTC 執行線交叉索引」 | `lessons.yaml`、`baseline.md` §A |
| DoD | 研究 issue 的 Definition of Done（八項） | 內部營運文件，未公開 |
| T0 / T1 / T2 / T3 | 報告層級：結構化紀錄 / ≤ 800 字簡報 / 完整報告 / 投影片 | 內部營運文件，未公開 |

## 對照（null）與門檻

| 代號 | 白話 | 來源 |
|---|---|---|
| noise floor | 單 seed 改善必須 > max(σ_seed, 0.05) 才算 Keep | `_common.md` §5.3 |
| label-shuffle null | 打亂標籤後的讀數分佈（p95） | `principles/evidence_rules.md` |
| circular-roll null（循環滾動） | 標籤整體時間位移後的讀數，保留自相關；對長 run 標籤失鑑別力 | L-S6-02 |
| shuffled-z | regime 條件化的 null：把 regime z 打亂 | L-RC01 |
| 同 f 隨機 / random-K null | 與模型同交易頻率（或同 K 檔）的隨機選取 | 台股 campaigns |
| junk（junk-permuted-sequence） | A 層特徵 + 同日置換的序列：測 B 層路徑是否真有增量 | HD006–HD008 |
| oracle-MI gate（0.3 nats） | 離線互資訊門檻：obs 對 oracle 標籤 MI ≥ 0.3 才准進 RL；只判「標籤攜帶未來資訊」假說 | `_common.md` §★、L-S6-02 |
| MI_LB | 模型層互資訊下界（HGB 分類器估） | Stage 5 G2 |
| P-METHO-01 | 唯一會阻止訓練的硬 gate：監督式可預測性未過即禁 RL campaign | `_common.md` §3.1、`methodology_robin_comparison.md` |
| P-RL-01～10 | 十條 RL 設計要領（對齊原則表用） | `rl_design_principles.md` |
| hold-out 雙向 gate | `test_sharpe / valid_sharpe ∈ [0.7, 1.3]` 通過；< 0.7 過擬合；> 1.3 疑 leak | `_common.md` §7 |

## BTC 線

| 代號 | 白話 | 來源 |
|---|---|---|
| 1min v5 / v3_mtf / 15min v5 | processor 版本的 observation 快取（`Datas/BTCUSDT_<freq>_<ver>.npy`）；v5 = OHLC-only + MTF + time features，139 特徵 | `CLAUDE.md`（RLHF_Quant）、device_bench |
| dev / frozen | BTC：dev < 2022-01-01；test ≥ 2022-01-01 凍結不碰 | `wf_folds.json` |
| F1–F4 | walk-forward 折：train_end 2020-07 / 2021-01 / …；F1 valid 含 2020-03 崩盤；F4 = nofold 全 dev 幾何 | `wf_folds.json` |
| ft / mfe / he | 成本倍數 demo 的三種標籤家族：first_touch（先碰哪邊）/ MFE（最大有利偏移出場）/ horizon_end（到期看方向） | `PROMPT_stage5_costmult_demo.md` |
| d1W300 / d15W20 | Δ = 1 min 或 15 min 決策格 × 視窗 W 根 bar（d1W300 = 300 分鐘） | 同上 |
| n2 / n3 / n5、B | 成本倍數 n：障礙 B = n × 14 bp 來回成本 | 同上 |
| κ（kappa） | Stage 6 Track B 段內逆行約束比例（κ·B） | `PROMPT_stage6_ta_demo.md` |
| he_d1W300_n3 | 一個「臂」（arm）的全名：家族_決策格視窗_成本倍數 | Stage 5 |
| BC / DQfD | 行為克隆 / 示範強化學習注入（Stage 4 起） | Stage 4 reports |
| clone / recall@n / chance baseline | 克隆率（逐 bar 一致）/ 轉換層召回 / 隨機命中底線 = 頻率 × (2n+1) | L-S6B-03 |
| U9 | crypto_universal 的 9 標的 4h universe | `crypto_universal/closure.md` |
| W1 / W2 / W3 / W4（井） | 活井：W1 crypto_universal TSMOM 4H；W2 cross_asset_alloc tilt；W3 R-CT01 maker-chain；W4 cross_asset_equity sleeve；候選 = well_carry1 funding carry | `baseline.md` L600 |
| W1v2_full | W1 的第二版完整段級評估面（棄權 meta-label 測試用） | well_gen8–11 |
| TSMOM | 時序動能（time-series momentum）規則載體 | crypto_universal |
| saga | funding / 持倉成本實測序列的來源 campaign（`待確認` 目錄） | `well_bcretest1` PROMPT |
| maker-chain | 出場先掛限價單（maker）、掛不到就退回吃單（taker）的兩段式出場會計；R-L201 / R-CT01 / R-FB01 共用這套 tape | `btcusdt_1min_l2_exec/closure.md` |
| fallback（taker fallback） | maker-chain 裡「出場限價 300 秒沒成交 ⇒ 退回 taker」那一支；其**計價時點**是 R-FB01 攻擊的假設 | `btcusdt_1min_fbtime/design.md` |
| chain_med / chain_mean / chain_q1 | maker-chain 會計下逐事件淨值（bps）的中位數 / 平均 / 第一四分位；q1 是看肥左尾的那一欄（L-TM01） | `l2_exec_pilot.py`、`btcusdt_1min_l2_exec/closure.md` |
| med₄ | 四折中位數：先在每折內取中位數，再取四折的中位數。**它會把事件數最多的折去權重**（R-FB01：f1 佔 72% 事件卻只有 1/4 權重），與等權彙總可給出相反的號 | `btcusdt_1min_fbtime/reports/T1_brief.md` |
| @mk2 / @tk10 | BTC 執行線的兩個成本檔：往返 2 bps（maker，主讀、樂觀端）/ 往返 10 bps（taker，壓力端） | `btcusdt_1min_frozen_test/report.md` L14 |
| h_ref | K1 kill 條件的參照 break-even haircut：6.25%/yr（p = 1/8 年一次 FTX 級交易所信用／提領凍結事件 × LGD 50%）；`h* < h_ref` ⇒ kill | `well_carry2/design.md` §6.3 |
| band_binding（exit_band_binding） | P1 null 的出場排名帶咬合率：合格標的數 `> EXIT_MULT·k` 的 bar 佔比；非 0 代表隨機進場臂的出場仍部分由真實排名驅動，null 增量讀作下界 | `well_carry2/tools/wcr2_p1.py`、L-CR2-01 |

## BTC 執行線交叉索引（maker-chain 家族）

> 這一族的代號只在彼此的 `claim` 內文互相點名，這張表把血緣攤平。權威來源是各 `campaign.yaml` 的 `parent` 欄與 `lessons.yaml`；本表只做導覽，不改任何裁決。

| 代號 | campaign | 裁決 | 它說了什麼（一句） | 與誰相連 |
|---|---|---|---|---|
| R-L201 | BTC1M-EXE-001 | Go | L2 執行面全解：maker 兩腿 definite-fill 0.89–0.99 + Close 會計的 tape 誠實；E2 = R-DC01 是當時唯一 med + mean 雙正載體 | 建立這一族共用的 maker-chain tape；留下的 `chain_q1` 肥尾交棒 L-TM01，maker-chain 會計由 R-CT01 全量重讀 |
| L-TM01 | BTC1M-EXE-003 | NoGo | 肥左尾是方向錯誤的固有分佈、不是 vol 可分離的；尾部管理宣稱須先過歸因集中度 ≥ 50% 線 | 回答 R-L201 留下的肥尾問題；R-CT01 與 R-FB01 的左尾此後皆「原樣未解」即指本條 |
| R-DC01 | BTC1M-LBL-018 | Keep | 極值事件軸的 tape 基線載體：立案但不改既有 tape 競爭檢定判準 | R-L201 的 E2；在 R-CT01 被換位下來；在 L-FT01 的 frozen test 上讀數為負 |
| R-CT01 | BTC1M-EXE-005 | Go | `calib_pi0.5107` 全量 tape 單讀（9,398 events / 264 全事件日，maker-chain 會計）G1 + G2 全過，`chain_med` med₄ +8.324 勝 R-DC01 +7.481、容量 2× | 換位 R-DC01；是 BTC1M-EXE-007 的 `parent`；其 fallback 計價時點被 R-FB01 回歸；部署結論由 L-FT01 終結 |
| L-FT01 | BTC1M-EXE-006 | NoGo | frozen test（2022-01→2025-05）已花費：靜態 f3 部署 @mk2 下 R-CT01 ≈ 打平、R-DC01 負，@tk10 兩者全滅；重訓不可修 | 消費 R-CT01 / R-DC01 的真 OOS；此後 2022+ 任何調參／選點＝in-sample。R-FB01 不重新裁決部署，正是因為本條已終局 |
| R-FB01 | BTC1M-EXE-007 | GREY | R-CT01 所用 maker-chain 的 taker fallback 帶 300 秒 look-ahead；改在決策時點計價後 G1 / G2 在 A / B1 / B2 三變體仍全為 True，但 G2 餘裕 +0.844 → +0.375 bps，等權彙總淨值由 +2,829.5 翻為 −2,753.7 bps | `parent` = BTC1M-EXE-005（R-CT01）：不推翻其立案（預測 P4 命中），只縮小餘裕並釘死偏差量級；左尾仍是 L-TM01 的結論；部署面不動（L-FT01）；為 tape 成交儀器留下 K1b 逐列回歸基準 |

## 台股線

| 代號 | 白話 | 來源 |
|---|---|---|
| aprime（A′ 池） | Study A′ 的台股可交易池：衛生篩（上市／價格 ≥ 5 元／20 日中位成交額 ≥ 2,000 萬）再加三道執行可行性條件（pm 窗 VWAP 齊備、過去 20 日 bar 完備、非 13:00 鎖死）後的每日名單 | `tw_pool_exposure_calib/reports/t1_brief.md` |
| HD002 | handbook_dl 的隔夜 LightGBM 臂（HH-775 E3 的位移量測對象） | `hh775_pool_fix_displacement/reports/t1_brief.md` |
| W004 | 台股微結構的監督式上界臂 | `tw_stock_microstructure/reports/w004_supervised_bound.md` |
| E1 | 前向登錄表（`forward_register.md`）E 組第 1 條：台股橫斷面 N100k5 rank f=0（HGB），來源 TWD-LBL-002；錨點 +52.6（HH-830 20 種子中位） | `forward_register.md`；`tw_e1_seed_noise/reports/t2_report.md` |
| E3 | 前向登錄 E 組：handbook_dl F001（HD002＋HD011 兩條 LightGBM 臂），來源 TWD-LBL-001 | `forward_register.md` |
| E5a | 前向登錄 E 組：隔夜 selector W004（微結構 GBDT 隔夜臂），來源 TWI-MIC-001 | `forward_register.md` |
| E5b | 前向登錄 E 組：隔夜 selector T001 gainer-1300 rank1-10（規則臂，非預註冊參考臂），來源 TWD-LBL-004 | `forward_register.md` |
| E6 | 前向登錄 E 組：台股當沖空方「路線 B gap k=10」——09:00 依開盤跳空（gap）取池內前 10 檔，空 09:01–09:30 VWAP、補 13:00–13:25 VWAP，成本 58.5 bps；來源 TWI-EXE-001 | `forward_register.md`；`tw_stock_daytrading_operator/reports/gap_v3/T1.md` |
| 路線 A／路線 B | 台股當沖放空的兩條制度路線：A = 現股當沖放空（稅減半，來回 43.5 bps，尾部是鎖漲停買不回的借券費）；B = 融券（資券當沖，稅不減半，來回 58.5 bps，尾部是標借） | `tw_stock_daytrading_operator/design.md` §1 |
| leg A（gap 腿） | 日內 census 的 A 腿：09:00 已知的開盤跳空訊號，買賣窗 09:01–09:30 VWAP → 13:00–13:25 VWAP（另有 B 腿 = 09:30 訊號、C 腿 = 前日收盤訊號） | `tools/tw_strong_move/g3_intraday_census.py` docstring |
| census 池／雙邊池 | census 池 = `am_pool`：衛生篩＋20 日 1min 完備＋早盤漲幅 `vw30/vwpc(t−1) − 1 < +9.5%`，設計上只用 09:30 前已知資訊（凍結的舊池 `LEGACY_POOL` 另有兩個同日項，見 design §8.5）；雙邊池 = census 池再加 `> −9.5%` | `tw_stock_daytrading_operator/design.md` §3.1 |
| gap v1／v3／v3_daily | gap 訊號版本：v1 = 日線還原軌 `adj_open/adj_close(t−1) − 1`（事件日有前視）；v3 = 1min 原始軌 `當日 09:01–09:30 第一根 1min bar 的 open / px_last(t−1) − 1`，gap 絕對值 > 10.5% 先剔除（開盤偵測）；v3_daily = 第 1 輪誤用 `tw_daily` Close（非原始價）的版本，只作拆解 | `tw_stock_daytrading_operator/design.md` §8 |
| T001 | tristate 的 A1 隔日沖 handbook 載體任務（四池臂全死）；HH-775 E5b 引用其非預註冊參考臂 gainer-1300 rank1-10 | `tw_stock_tristate/design.md`（2026-09-16 T001 條）、`hh775_pool_fix_displacement/reports/t1_brief.md` |
| xboard100 | 標的定義：明日進交易所（衛生名單內）漲幅榜 top-100 且 13:00 可買 | `tw_stock_xsec_daily/design.md` §5.10.3（定義處）；`tw_xsec_gainer_track/design.md`（P2）引用 |
| 隔夜腿 / 日內腿 | 隔日沖（買 13:00–13:25 VWAP → 賣隔日 09:01–09:15 VWAP）/ 當沖（τ 買 → 13:00–13:25 賣） | `tw_stock_tristate/design.md` |
| τ（tau） | 決策時點：當沖 09:30 / 10:00，隔日沖 13:00 | 同上 |
| vwap_cNN | 5 分 bin 的 VWAP：c01 = 09:01–09:05 … c10 = 13:00–13:25 窗（`待確認` 對應表） | tristate §0 |
| 58.5 / 47.1 / 38.0；43.5 / 32.1 / 23.0 | 成本檔（bps）：隔日沖三檔（稅 30 bps）/ 當沖三檔（稅 15 bps）；`net@38` = 扣 38 bps 後淨利 | `principles/cost_model.md` |
| 帶滑價線 | 每腿 0.5 × 窗內 sd/mean 的滑價後淨值；< 0 = 階 3 未過 | 同上 |
| rank-IC / IR | 分數與淨利的 Spearman 相關 / 其 t 統計；IC −0.12 = 反向 | tw campaigns |
| ECE | expected calibration error：p̂ 校準品質 | HD002 |
| vol20 rank | 被選名字的 20 日波動分位（0.86 = 模型在買最高波動） | HD001+ |
| K_max | 資本中性會計的最大同時部位數（隔夜 10 / 當沖 5） | handbook_dl §0.2 |
| f（/日） | 實現交易頻率；θ 由目標 f 在 inner-val 反推 | HD009 |
| A 層 / B 層 / C 層 | 表徵層：A = handbook 狀態特徵（LightGBM）；B = 5 分 bin 路徑序列編碼器；C = 同日池內 rank-pct + 族群 | handbook_dl §1 |
| HB-ID | handbook 條目編號（如 HB-07-05） | tristate |
| W4 錨 | 台股 campaign 的對帳錨臂（來自 tw_stock_xsec_daily 的 W4 配方；**與 BTC 的「W4 井」不同物**，`待確認` 改名） | handbook_dl HD000 |
| pseudo-test | 以全 DEV 重訓後在既定面上的讀數；只看同號不看量 | handbook_dl §0.2 |
| 0050 | 台股基準（元大台灣 50）；「輸 0050」= 未超越被動持有 | tw_xsec |
| breadth | 橫斷面廣度：`breadth(t) = #{池內 mom20 > 0} / #{池內}`，已知於 close(t−1)（`mom20` 由 `adj_close.shift(1)` 建構） | `tw_breadth_sizing/design.md` §4.1 |
| u（分位） | `breadth(t)` 在「只含過去」的經驗 CDF 上的分位（causal expanding percentile，`min_periods=250`）；只能用 `{breadth(s): s≤t}` 算，用全樣本分位數＝洩漏 | 同上 |
| λ tilt（w = 1+λ(1−2u)） | 連續 sizing tilt：弱市（u 低）加碼、強市（u 高）減碼；λ=0 退化回 baseline（正控制）、λ=1 時 w∈[0,2]（最低日 2× 曝險、最高日 0×） | 同上 §4.2 |
| N2 circular roll | breadth 序列在 DEV 上環狀位移 20 個 offset（25…500；最小的 25 < 2H = 40，見 `tw_breadth_sizing/reports/t2_full.md` §8.1）後重算 w，取逐折 p95；保留自相關與邊際分布、只破壞對齊 | 同上、L-RC01 |
| gainer-1300 | 13:00 盤中漲幅榜的參考選股臂：每日選當下漲幅排名前 k 檔 | `tw_xsec_gainer_track/design.md` |
| p1300 榜 | 13:00 決策時點最後一筆成交價建出的漲幅榜（換算分母可跨軌／同軌）；與 production `board_change_intraday` 用的 `ppc_a`（13:00–13:25 均價）是不同口徑，兩者位移不可互代 | `tw_xsec_gainer_track/reports/t2_report.md` §1.1 |
| net@38.0（台股橫斷面榜線） | 隔日沖成本檔 `net@38`（見上列 58.5/47.1/38.0）套用在漲幅榜臂上的淨值讀數 | `tw_xsec_gainer_track/reports/t2_report.md` |
| aprime 池 | 衛生篩（`hygiene_mask`）＋鎖漲停篩（`locked_at_1300`）之後的可交易候選池 | `tw_stock_daytrading_operator/closure.md`、L-OP07 |
| binding null | 預註冊假說卡裁決所綁定、不可替換的那個 null（相對於事後另尋的替代 null） | `tw_xsec_gainer_track/design.md` §裁決草案 |
| roll 面 | circular-roll null（見上「對照（null）與門檻」）位移運算所在的資料面（如價格面／收益率面）；須與計分窗同一面，否則負 offset 會把計分窗尾端的 null 訊號取自窗外 | `tw_xsec_gainer_track/reports/t2_report.md` §9（L-GTK04） |
| 裕度 m | 讀數到 claim 所依賴的門檻、比較對象或號誌的距離，用讀數自己的單位（例：L-TSM04 mom20 +15.3 對 LightGBM +12.5，m = 2.8 pp/yr）；只有定性說法的寫「號誌」。S1 登錄時凍結、事後不准改；分級看 Δ 對 m 的比例（< 0.25·m 穩、< m 動搖、≥ m 翻） | `tw_pool_fix_triage/design.md` §0 |
| T0／T1／T2（分流層） | TWD-DAT-005 對讀數性質的分層，與上列報告層級 T0–T3 無關：T0 = 讀數路徑不經池，不重算；T1 = 零參數、決定性，直接比 Δ；T2 = 需 refit，看 20 種子中位 Δ | `tw_pool_fix_triage/design.md` §0 |
| R（選股籍比值） | `R = sel_rate / rate(full)`：選股籍變動（(日, 入選名字) 對稱差 ÷ 舊入選數）除以同面池籍對稱差；R ≥ 2 表示池修正集中在選股尾端。以後任何池定義變更的便宜前哨，R ≤ 1 的載體可免量 | `tw_pool_fix_triage/design.md` §7.4 |
| C-5 | 把 `hygiene_mask()`／`pool_mask` 的預設改成修正池（`POOL_FIXES`）的 A 級 PR；TWD-DAT-005 有任一條 lesson「翻」即升為必要（D2 觸發），不在該 campaign 內執行 | `tw_pool_fix_triage/design.md` §0、§7.4 |
| dev_all／dev_wvalid／inner_val | 台股研究的評估面名稱：dev_all = DEV 中 breadth 有效日（`b_dev.index`）、dev_wvalid = 1184 日的 breadth＋載體皆有效面（K1 凍結面）、inner_val = 內層驗證面（4 × 175 = 700 日，L-TSM05／L-TSM06 的原算面）；三者都是已花面 | `tw_breadth_sizing/tools/s1_k1_feasibility.py` L127、`tw_breadth_sizing/design.md` §評估面、`tw_shape_resolvability/design.md` §7.1 |
| mom60／mom20 | 台股動能載體：過去 60／20 日報酬排名選股的零參數規則；L-TSM06 的分位形狀宣稱的是 mom60，mom20 是姊妹載體 | `tw_breadth_sizing/design.md` §4.3、L-TSM06 |
| 已花面 | 已被前序 campaign 的 test 檢定用掉的資料面；在其上的新讀數屬 in-sample，不能宣稱，只能只報 | `tw_breadth_sizing/design.md` §評估面（L-TWX09） |
| 負步 | 五分位階梯中相鄰兩格差為負的個數（共 4 步）；「近單調」宣稱以 ≥ 3/4 負步為準，P(負步≥3) 為其 bootstrap 機率 | `tw_shape_resolvability/design.md`、L-TSM06 |

## 資料與平台

| 代號 | 白話 | 來源 |
|---|---|---|
| MANIFEST | `Datas/MANIFEST.yaml`：每個快取的 producer / config_hash / sha256 | `principles/data_contracts.md` |
| code_hash / data_manifest_hash / platform_version | T0 必帶三個 hash | `principles/platform_version.md` |
| job card | `$HOME/jobs/<run-id>/job.yaml`：detached 長任務的狀態 | 內部營運文件，未公開 |
| knee N | 一台機器同時跑幾個 trial 後開始降速（device_bench DB-1） | 內部營運文件，未公開 |
| campaign id | `<universe>-<family>-<seq>`，如 `TWD-LBL-014` | `schemas/campaign.schema.yaml` |

## 外匯線（FX1H）

| 代號 | 白話 | 來源 |
|---|---|---|
| FX1H / fx_1h | universe：yfinance 外匯 1 小時線（EUR、GBP、JPY、ILS、KRW、MXN 等） | `fx_handoff_exitpoll/campaign.yaml` |
| 換班點（handoff） | 兩個交易時區交接的整點（當地時間、隨 DST）：東京 09:00、台北 14:00、倫敦 08:00、紐約 08:00、紐約 09:00（含 09:30 美股開盤那根）。假說：換班前 9 小時的漂移會在換班後 3 小時被修正 | `fx_handoff_exitpoll/design.md` §3 |
| 漂移／修正 | 漂移 = 換班點前 9h 的報酬 P(h)/P(h−9h)；修正 = 換班點後 3h 的報酬 P(h+3h)/P(h)；反向比例 = 修正與漂移異號的日子占比 | 同上 |
| gap −1／0／1 | （與台股「gap v1／v3」不同：那是開盤跳空訊號的版本，此處是換班點窗口的偏移）分辨「真修正」與「邊界報價雜訊」的三個版本：gap 0 漂移與修正共用換班價 P(h)；gap −1 漂移提前 1h 結束、不共用報價；gap 1 跳過換班後第一小時（修正窗 h+1→h+4） | 同上 |
| hub | 以色列開票夜行情觀察（hub 原定義：換班點含台北 14:00；其「10-28」是台北日期） | `fx_handoff_exitpoll/design.md` §1、§3 |
| adj／raw | adj = 逐根報酬減去「紐約當地小時」平均，去掉 NY 17:00 rollover 的報價假象（台北 04–06 點約 −3 bp）；raw = 未調整 | 同上 |
| 最深回吐 p50/p75/p90 | 修正窗內價格逆著漂移方向走的最大幅度（High/Low，bp）的第 50/75/90 百分位；用於決定停損要放在哪 | 同上 |
| fade_net_bp | 反向單（逆漂移方向做修正窗）扣成本後的平均 bp = 平均損益 − 2 ×（單邊成本 cost_side_bp） | `fx_handoff_exitpoll/tools/handoff.py` |
| perm_p／perm_q_bh | 每格 1000 次打亂修正報酬的置換檢定 p（0 表示 < 0.001）；q = 每個 (variant, gap) 的 30 格內做 Benjamini-Hochberg 多重檢定校正 | `fx_handoff_exitpoll/design.md` §3 |
| 出口民調順勢 | 選舉出口民調公布後，順著第一段價格方向進場；觸發條件為事件 bar 的絕對報酬 > 前 60 個工作日同 UTC 小時絕對報酬中位 × 3 | `fx_handoff_exitpoll/design.md` §4 |
