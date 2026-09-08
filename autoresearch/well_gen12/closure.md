# Closure — well_gen12（新 observation 模態 gate：C1 DVOL / C2 COT / C3 穩定幣 / C4 鏈上 / C5 Vision 簿深）

> **Status: CLOSED — GateFail at Phase 1（2026-09-08）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 88abcf8。
> 價格內模態窮盡後第一口「價格外」候選井：五個免費模態同框單一預登記，對齊 W1 段決策時刻，以 wg8 K1 為基線、y_net / cs24 為主 label、同構平移 null 為廣播膨脹防線。**主 label 12 格 0 格 ≥ +0.005，無模態立案，P2 不開。**

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | C1–C4 + C5 bookDepth 免費可得（無 key）；**C5 liquidationSnapshot 不可得**（Vision daily / monthly 皆空）→ C5 剩簿深 2 特徵、強平 / spread 不補替代；C1 dvol_term 無 tenor 端點；PIT 自檢全 PASS（COT 自持倉日 ≥ 96h、日線 ≥ 24 / 28h、C1 / C5 bar 收盤 ≤ 決策）；覆蓋 C2 / C3 / C4 ≈ 全 dev、C1 2021-04 起（fold 0 無 train）、C5 2023-01 起（只 fold 2）；價格冗餘 R²_K1 最大 C3 0.49 / C2 0.47 / C1 0.40 / C4 0.14 / C5 0.16 |
| P1 | **y_net / cs24 共 12 格（含 K1+all）Δ 中位 −0.055 ～ +0.002，過報讀折 0/12**；vs5 只 C1 fold 2 單折 +0.017（fold 1 −0.025）；C2 / C3 / C4 於 y_net / vs5 深負 −0.02 ～ −0.08 而噪音錨 N0（6 條 iid 高斯）Δ ≈ 0 → 慢頻 market-level 模態是「比噪音更差」的 regime 代理（train 內 regime 切分、valid 端換位錯配）；同構 null Δ p95 正 +0.01 ～ +0.05 = L-MG01 廣播膨脹實證；P1_flat +0.34 ～ +0.73、P3 弱植入 +0.005 ～ +0.04 全折可讀；K1+all ≤ 單模態 |
| P2 | 不開（無模態過立案線） |

## 預測對照（凍結 P-1 ～ P-5）
| 預測 | 結果 |
|---|---|
| P-1 C1 對 vs5 ≥ +0.01；對 y_net / cs24 < +0.005 | 前半**不成立**（單折 +0.017、另折 −0.025）；後半成立 |
| P-2 C2 / C3 / C4 皆 < +0.005 | **成立且更強**（深負、非零） |
| P-3 C5 強平 y_net ≥ +0.005；簿深 cs24 < +0.005 | 強平不可得（不可檢驗）；簿深成立（+0.000） |
| P-4 K1+all ≤ max 單模態 + 0.002 | **成立** |
| P-5 出水 = 立案 ∧ P2 過 gate | **不出水** |

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**免費價格外 observation 模態 × W1 段級 label**（DVOL / COT / 穩定幣 / 鏈上 / 簿深）。與 L-MG01（1MIN OI / aggTrades / DXY）合併 → 免費模態域於 1MIN 與 4h 段級兩尺度皆關閉。
- Lesson：**L-WG12-01**（見 baseline §C）。

## 待裁決（北極星第五步）
1. **付費模態是否進採購評估**（Glassnode / CryptoQuant 交易所流量、MVRV / SOPR；Tardis 選擇權逐筆 / L2；Kaiko）：本輪證據顯示慢頻 market-level 序列的問題是 regime 代理性（負邊際），付費鏈上指標同為慢頻日線，先驗不利；唯一機制不同的是選擇權 skew / 逐筆強平（事件級、非慢頻），但 Deribit 免費 DVOL 已對 vol 狀態單折不穩。建議：**不進採購**，除非以「事件級、逐幣、非 ffill」資料為條件。
2. **全 null 是否轉 live-forward**：依 L-MG01 判定樹與 baseline 結構性結論，研究線建議轉 **live-forward 累積 OOS 讀數**（W1v2 + 三項 shadow：FOMC 棄權 / keep vs no-keep / band336），並列常設淨 funding 暴露欄；或 pivot 至 tw_stock 線。
3. worktree `worktree/well-gen12-modality-gate` 合併需裁決。

## 工具 / 資料
`tools/well_gen/wg12_{fetch,common,p0_audit,p1_gate,p2_econ}.py`（flag-gated；import wg8 / wg9 / wg10 / wg11 common，不複製）；資料 `Datas/external/wg12/`（gitignored；`fetch_log.tsv` 記來源 / 窗口 / 抓取時間；c1_dvol_1h / c2_cot_tff / c3_stablecoins / c4_chain_daily + mempool_15m / c5_bookdepth_4h parquet，13 MB）。輸出 `reports/p1_main/`、`reports/p1_noise/`、`reports/p0_tables/`。方法學：Vision `--resolve 65.9.180.6` 繞 DNS；cftc.gov 憑證鏈不在 venv CA bundle → curl。
