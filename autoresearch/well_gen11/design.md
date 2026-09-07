# Design — well_gen11（多尺度一致井；北極星生成清單 (d)，用戶裁決 2026-09-07 開井）

> **預登記凍結（2026-09-07；設計選項採建議欄，由執行 agent 決定——用戶裁決「開 well_gen11 多尺度一致」授權）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10；W1 段 ts + 24h ≤ 2024-12-11）。
> 打破的共同假設：「單 horizon 訊號」→ **只在多 horizon 同號時算訊號**（一致性濾網 / 投票強度加權）。W1v2_full 已含一例（agree = sig168 與 sig720 同號，wg2 G-A1b +0.39 存活 shifted-sig720 null）；本井問：把 agree 一般化為 K=5 horizon 投票，對 **W1v2_full 之上**是否仍有增量。
> 定位：規則載體變體（零模型）；統計層 = 投票單調性 + shifted-sign null；經濟層 = ΔSharpe(mf) 對 shuffled-multiplier / shifted-sign 兩種 null。

## 承接
- wg2：agree(168, 720) 單項 Δ +0.39、full 1.530；臂 7（agree+abstain 無 overlay）點估計最高但噪音級。
- L-UNI-03（crypto_universal）：momentum 衰減有 lookback 結構——L=72h 於 2025-26 結構性失效、L≥168h 健在、L≥720h 家族最健康 → 投票中 72h 預期為拖累。
- L-WG8-01 / L-WG9-01 / L-WG10-01：W1 段級第二模型與編碼軸全收口；本井不用模型，只用符號投票。
- L-WG6-01：U9 帳面含倖存者成分；本井只做 dev 相對比較（同載體同段集合），不宣稱絕對 Sharpe。

## 設計選項（採用）
| # | 問題 | 採用 |
|---|---|---|
| Q1 horizon 集合 | H = {72, 168, 336, 720, 1440}h（4h bar 18 / 42 / 84 / 180 / 360 根）；sig_h = sign(C_t − C_{t−h})；方向永遠由 sig168 決定（W1 不變） |
| Q2 臂（皆疊在 sig168 × vol_size × keep_wg2 上 = 對 W1v2_full 的替換 / 加乘；另報 nokeep 載體） | **A0** = agree720（= W1v2_full，參照）；**A3 vote**（主）= 乘數 n_agree/5（n_agree = 與 sig168 同號的 horizon 數，含自身，連續投票強度，取代二元 agree）；**A2** = 1[n_agree ≥ 4]；**A1** = 1[n_agree = 5]（unanimity）；**A4 band** = 1[sig336 = sig720 = sig168]；**A5 slow** = 1[sig720 = sig1440 = sig168]；**A6 vote_ex72**（消融）= n_agree 排除 72h /4；**A7 vote_on_agree** = agree720 × (n_agree/5)（疊加不替換） |
| Q3 null | (i) shuffled-multiplier（各幣內置換 300，wg7/8 標準）；(ii) **shifted-sign**（每個額外 horizon 的符號序列於各幣內循環平移 30–90 日，保留自相關、破壞對時，300 次）；ex-2021 專屬 null 各一 |
| Q4 gate | 主判定只認 **A3 vs A0 於 W1v2_full 載體**；Δ > 兩種 null p95 ∧ ex-2021 Δ > ex-2021 null p95 ∧ 逐年多數改善 ∧ 曝險（\|pos\|>0 比例）≥ 0.35 ∧ 逐幣 Δ ≥ 6/9 正；其他臂只報（多重比較） |

## 預先登記（凍結）
### 資料 / 單位
W1 dev 段表（`wg8_common.load_segments`，19,978 段）；額外符號由 W1 同源 4h Close（`wg9_common.load_ohlc`）於段 bar i 計算（C[i] − C[i−k]，PIT）；比較窗 = wg8 valid 聯集（2021-01-01 → 2024-12-09，12,9xx 段），keep_wg2 沿用 wg2 年度 WF；會計 = maker 2 bps + funding 實算（mf 主讀數），成本解耦 gross / maker / taker。
### 統計層（P1）
- 投票單調性：net_mf（bps/段）與 Sharpe 依 n_agree（1..5）分組；預期單調上升；同時報排除 72h 的 n_agree4 分組。
- 各 horizon 單獨 agree 濾網（sig168 ∧ sig_h）的 Δ vs sig168-only 及 shifted-sign null（horizon 結構）。
- P1 Go = A3 乘數與段 net_mf 的 Spearman > 0 且 n_agree 分組單調（≥ 4/5 相鄰組遞增）——否則 P2 不進。
### 經濟層（P2）
八臂 × 三載體（w1v2 / nokeep / full）；ΔSharpe_mf 對兩種 null、四檢查、成本解耦、CVaR5、尾共現、曝險、換手、逐幣 Δ；主判定 A3@full。
### 預測（凍結，不得事後改）
- **P-1** n_agree 單調性成立（agree720 已證有效）；但增量幾乎全來自 720h：A4（+336）與 A5（+1440）vs A0 的 Δ ≤ null。
- **P-2** A3 vote @full Δ ≤ +0.05 且 ≤ null p95（連續投票 ≈ 二元 agree 的平滑版，W1v2_full 已吸收）；A7 疊加同判。
- **P-3** 72h 為拖累：A6 vote_ex72 > A3；單獨 agree(168∧72) Δ ≤ 0（L-UNI-03）。
- **P-4** A1 unanimity Sharpe 可能 > A0 但曝險 < 0.35、ann% 下降 ≥ 20%（容量換 Sharpe，不立案）；A2（≥4/5）介於 A0 與 A1 之間、Δ ≤ null。
- **P-5** 出水條件：A3（或 A2 / A4 / A5 任一但需自帶確認）@full 過 Q4 全部條件 → 多尺度一致 = W1 家族新增組件（非新井，屬載體強化）。
### STOP
P0 符號對齊審計（sig168 = 段表 sig1、sig720 = sig7 逐段相等；1440h 覆蓋；shifted-sign null 平移範圍不跨 dev 界）→ P1 統計層 → P2 經濟層 → 每 Phase report 後 STOP。工具 `tools/well_gen/wg11_*.py`（import wg8/wg9 common），`/worktree` 執行，合併需裁決。
