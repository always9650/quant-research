# GLOSSARY — 研究代號字典

> 規則：T1 簡報與 issue 留言中，任何代號**首次出現**必須展開或連到本檔。Librarian 維護；缺的代號開 `[Librarian] 補 GLOSSARY` issue。
> v0（2026-09-21）：由 `_common.md`、各 campaign design / spec 抽出；「來源」欄指向定義所在檔。標 `待確認` 者尚未對回原文。

## 裁決與階段

| 代號 | 白話 | 來源 |
|---|---|---|
| Keep / Noise / Refine / Saturate / Converge / Crash / GateFail | TSV `decision` 單詞：保留 / 未過 noise floor / 有改善但未達 / 該軸飽和 / campaign 收斂 / 訓練崩潰 / 未過預註冊 gate | `_common.md` §0.2 |
| NoGo / Go | campaign 或臂的最終裁決：不進下一階段 / 進 | closure |
| exploratory / confirmatory / forward / live | campaign 的 `stage`：探索（不預註冊）/ 確認（預註冊）/ 前向紙上交易 / 實單 | `principles/evidence_rules.md` |
| 階 0 / 1 / 2 / 3 | 台股 DL campaign 的四級證據階梯：0 = MI 未過 null；1 = MI 過 null（P-METHO-01 本模態版）；2 = 算術判準四項全過（rank-IC / IR / net@主成本檔 / Q1）且贏 junk；3 = 帶滑價線 > 0 | `tw_stock_handbook_dl/design.md` |
| G0 / G1 / G2 / G3（G0' / G1' / G2'） | 離線→RL 的漏斗閘門：G0 sanity（每段 gross ≥ B）；G1 容錯／retention（進出場延遲後保留多少）；G2 可預測性（MI probe）；G3 RL 注入裁決。加 ' 為 Stage 6 的 observable 版 | `PROMPT_stage5_costmult_demo.md`、`PROMPT_stage6_ta_demo.md` |
| K1 / K2 | 預註冊 kill 條件編號（如 K1 retention 下限） | 各 stage PROMPT |
| P-S5-1、P-HD-06、P-BP-01 … | 凍結預測 ID：`P-<campaign 縮寫>-<序>`；report 必逐條對照命中／未命中 | 各 design |
| L-XXnn | Lesson ID：`L-<campaign 縮寫><序>`（L-S5-03、L-TWX09、L-RC01…）；一行一 ID 在 `baseline.md` §C，結構化版在 `lessons.yaml` | `baseline.md` |
| R-CT01 / R-DC01 | 部署候選配方（Recipe）：R-CT01 = 校準 + 棄權的 maker-chain（唯一 mean 雙正部署冠軍）；R-DC01 同族 | `baseline.md` §A（`待確認` 全名） |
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

## 台股線

| 代號 | 白話 | 來源 |
|---|---|---|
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

## 資料與平台

| 代號 | 白話 | 來源 |
|---|---|---|
| MANIFEST | `Datas/MANIFEST.yaml`：每個快取的 producer / config_hash / sha256 | `principles/data_contracts.md` |
| code_hash / data_manifest_hash / platform_version | T0 必帶三個 hash | `principles/platform_version.md` |
| job card | `$HOME/jobs/<run-id>/job.yaml`：detached 長任務的狀態 | 內部營運文件，未公開 |
| knee N | 一台機器同時跑幾個 trial 後開始降速（device_bench DB-1） | 內部營運文件，未公開 |
| campaign id | `<universe>-<family>-<seq>`，如 `TWD-LBL-014` | `schemas/campaign.schema.yaml` |
