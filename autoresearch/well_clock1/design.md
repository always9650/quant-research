# Design — well_clock1（兩時鐘井：1-min 反應速度對 W1 的經濟價值 × oracle-conditional 稀有事件可辨識性 × 事件驅動觀測時鐘）

> **預登記凍結（2026-09-07；依用戶六點裁決開井，設計選項採建議欄，由執行 agent 決定）**。零 RL、零 frozen 讀取（**dev ≤ 2024-12-10**；1-min 序列只用到 2024-12-10 23:59；W1 段 ts + 24h ≤ 2024-12-11）。
> 打破的共同假設：「決策時鐘 = 觀測時鐘 = 執行時鐘（同一個 1-min MDP）」。本井把三個時鐘拆開各自量測：**執行時鐘**（P1：把 W1 的整個決策 / 執行時刻在分鐘尺度平移，看損益是否動）、**觀測時鐘**（P3：以 vol / 成交額 / CUSUM 事件時鐘取代固定 4h 時鐘作決策時點）、**稀有事件的可辨識性**（P2：oracle-conditional 三分解，重測「九成噪點稀釋 IC / MI」命題）。
> 定位：零模型（P1 / P3）+ HGB 讀出（P2）。全程 dev 相對比較，不宣稱絕對 Sharpe（L-WG6-01）。

## 用戶裁決（2026-09-07）→ Phase 對應
| 裁決 | 內容 | 落點 |
|---|---|---|
| 1 | 同意兩時鐘設計（慢時鐘決策、快時鐘執行） | P4 裁決表（本井結論的解讀框架，不另做實驗） |
| 2 | 事件驅動採樣加入實驗 | P3（作**觀測 / 決策時鐘**測，非標籤母體——L-LR01 已測標籤母體 NoGo） |
| 3 | 同意其餘脈絡評估（加權重採樣不做、W1 段級第二模型不重做） | 本井不設加權臂、不設 meta-label 臂 |
| 4 | 量測 1-min 反應速度對 W1 的經濟價值 | **P1 相位掃描**（主判定） |
| 5 | oracle-conditional IC 重測，過去量法含噪點 | **P2 三分解**（事件內方向 MI / 事件可辨識 MI / pooled 稀釋比） |
| 6 | 「機會」在時間軸與 vol-time 軸皆稀疏 | P3 的先驗 = 事件時鐘只改樣本數不改資訊 → 凍結為 P-4 預測 |

## 承接
- **L-MO13**：跨 TF oracle-MI 1MIN 0.0135 → 1D 0.059，皆 ≪ 0.3；為 pooled 量法（所有 bar 平均），未分解「事件內 MI」與「事件可辨識 MI」→ 裁決 5 重測對象。
- **L-S6B-01 / Stage 6b**：進場可定位（hit 3–10× null）但好壞觸發不可分（mi ≈ 0）→ P2 Q_B 的先驗。
- **L-WG7-01 / L-WG9-01**：統計可預測的都是 vol timing（weekend / hl_ratio / |r_168h|）→ P2 的事件可辨識 MI 必配 **vol-matched 對照** 與 **去 vol 家族**兩種讀法，否則只會再量到 vol 聚集。
- **L-LR01**：CUSUM 事件抽樣作為**標籤 / 進場母體**只砍容量不加 edge → P3 改測「決策時鐘」，null 用同計數隨機時鐘（T4），把「計數效應」與「時鐘資訊」分開。
- **R-L201**：執行域非瓶頸（maker fill 0.89–0.99、計價縫隙 ≤ 0.7 bps）→ P1 用 Close 會計 maker 2 bps，不建 tape。
- **loso_probe 24-offset null**（crypto_universal）：小時級 offset 已作 pooled null；本井把相位推到分鐘級並改為主讀數。
- **L-UNI-03**：W1 直接沿用 sig168 / agree720 / vol_size（W1v2_nokeep 為主載體；keep 是 4h 模型，平移時鐘後不重算，僅作副載體固定值）。

## 設計選項（建議欄 = 採用）
| # | 問題 | 採用 |
|---|---|---|
| Q1 資料 | U9 1-min：`Datas/{SYM}_1min_OHLCV.npy`（2017/2018 → 2026-06-11；**只用 ≤ 2024-12-10**）；4h：`Datas/universal/{SYM}_4hour.npy`（W1 同源）；funding：`wf1_funding_supp.load_funding`；BTC 1-min 特徵：`Datas/BTCUSDT_1min_v5.npy`（139 欄，mmap；若含尾端 fill 則於 P0 以 `diag_skip_tail_fill` 重建 dev 段）。價格約定 **C(t) = 開盤時間 t−1min 之 1-min bar 的 Close**（= 時刻 t 已知的價）；4h bar ts 之 Close 應 = C(ts + 4h) |
| Q2 P1 載體 | 主 **W1v2_nokeep** = sig168 × agree720 × vol_size；副 W1v2_full（keep 取 wg2 年度 WF 於原 ts 的值，不隨相位重算）；另報 sig168-only |
| Q3 P1 相位集合 | Φ = {−240, −120, −60, −15, −5, −1, 0, +1, +5, +15, +60, +120, +240} 分鐘；兩種平移：**(a) 整體相位** = 訊號與執行同在 t_φ = dec_time + φ（訊號以 1-min Close 重算：sig168 = sign(C(t_φ) − C(t_φ − 168h))、sig720 同）；**(b) 純執行延遲**（δ ≥ 0）= 訊號固定於 dec_time、成交於 dec_time + δ。段報酬 = C(t_φ + 24h)/C(t_φ) − 1；成本 maker 2 bps × \|Δpos\|；funding = (t_φ, t_φ + 24h] 內實際結算事件 × pos |
| Q4 P2 事件定義 | 1-min 格點、H ∈ {24h, 168h}、q ∈ {0.90, 0.95}：事件 bar = \|log C(t+H)/C(t)\| ≥ fold-train 的 q 分位；**onset** = 事件 bar 連續 run 的第一根，onset 間距 ≥ H 去重；對照 onset = \|r_fwd\| < 中位數的隨機 bar，**依 trailing RV_240 三分位 vol-matched**、同計數 |
| Q5 P2 讀出 | 同 wg8：HGB + 85/15 時序 temperature 校準；mi_lb（log-loss 對熵的下界）+ one-vs-rest AUC；label-shuffle null 20；折 = wg8 `seg_folds` 日切點（valid 2021-01-01 / 2022-04-26 / 2023-08-19，purge 1 日）；X = onset − 1min 的 v5 139 欄（PIT）；**去 vol 家族**版 = 移除 Trailing_RV_* / Resid_* / Volatility* / ATR* / BB_Width* / Regime_VolHigh_* / MS_Range* / Band_Power* / Wavelet_*_Energy（P0 列清單） |
| Q6 P3 時鐘 | 每幣 1-min：**T0** 固定 4h（= W1 參照）；**T1** vol 時鐘（自上一 epoch 起 Σ r² ≥ θ_v）；**T2** 成交額時鐘（Σ Close×Volume ≥ θ_d）；**T3** CUSUM 時鐘（\|Σ log r\| ≥ θ_c 即觸發並歸零）；θ 於 fold-train 校準使**平均間距 = 4h**（同計數）；**T4 null** = 更新過程隨機時鐘：T1 的 inter-arrival 序列於幣內置換（保留分佈、破壞與價格的對時），300 次 |
| Q7 P3 策略 | 每個時鐘上跑 W1 規則兩種變體：**(i) epoch 單位** sig = sign(C_k − C_{k−42})、agree 對 180 epoch、每 6 epoch 換倉、σ 用 epoch 報酬 EWMA(span 180)、σ* fold-train 中位；**(ii) wall-clock 單位** sig / agree 用 168h / 720h wall-clock lookback、只把換倉時點放在 epoch 上（每 6 epoch）。損益按日聚合（`wf1_run.daily`）後算 Sharpe_mf，跨時鐘可比 |

## 預先登記（凍結）
### P0 審計（STOP）
1. 1-min ↔ 4h 對齊：對全部 W1 段，4h Close(ts) 與 C(ts + 4h) 相等（相對誤差 < 1e-9）比例 ≥ 0.99；列出不等段（資料缺口）並剔除；每幣缺口分鐘數與最長缺口。
2. funding 事件對齊：段內 fund_sum（wg7）與 (dec_time, dec_time + 24h] 事件重算相等比例 ≥ 0.99。
3. v5 cache：欄名 139、dev 段無 NaN 尾填（若有 → 重建）；列出 vol 家族欄位清單（Q5）；抽樣 5 欄比對由 raw 重算（PIT 無前視）。
4. 事件基率：H × q 四組的 onset 數（每折、每幣）；BTC 1-min 至少每折 ≥ 150 onsets 否則該格降級為觀察。
5. 時鐘校準：T1/T2/T3 於 fold-train 的 θ 與實際 valid 平均間距（應在 4h ± 25%）。

### P1 相位掃描（裁決 4；主判定）
- 讀數：Sharpe_mf(φ)、net bps/段(φ)、曝險、換手，三載體 × 兩種平移 × 13 相位；逐年、逐幣、ex-2021。
- **翻倉子集**：只取 Δpos > 0 的段（訊號改變），報每次翻倉的 Δbps 對 δ（純執行延遲）——這是 1-min 反應速度真正作用的母體。
- 不確定性：段級 **paired block bootstrap**（區塊 7 日、1000 次）於 Δ(φ) = ret_φ − ret_0 → CI95；參照帶 = sig 於幣內置換的 shuffled-sign 載體之相位曲線（無訊號時純 timing 噪音的幅度）。
- **判定「1-min 反應速度有經濟價值」** 需同時：\|ΔSharpe(±60)\| > bootstrap CI95 ∧ 曲線於 \|φ\| 單調 ∧ ex-2021 同號 ∧ 逐幣 ≥ 6/9 同號。否則 = 平坦 → 1-min 於 W1 方向層零價值。
- 附帶輸出（live 工程用，不進 gate）：純執行延遲斜率 bps/小時（翻倉子集）。

### P2 oracle-conditional 三分解（裁決 5）
以 BTC 1-min v5 為主（「1-min 噪點」命題所在），U9 4h S0（wg10）為副：
- **Q_A 事件內方向 MI**：樣本 = 事件 onset；y = sign(r_fwd)；X = onset − 1min。問「若已知事件此刻開始，看得出方向嗎」。
- **Q_B 事件可辨識 MI**：樣本 = 事件 onset ∪ vol-matched 對照 onset；y = is_event。**兩種讀法**：全 139 欄；去 vol 家族。另報 **lead-time 曲線** X 取 onset − L，L ∈ {1, 15, 60, 240} 分鐘。
- **Q_C 稀釋比**：pooled（全 bar，y = sign r_fwd）之 MI 與 Spearman IC，對照 p_event × MI_A；報 IC_pooled vs IC_onset-only。直接回答「IC 因噪點稀釋而低」是否成立。
- 控制：P1_flat（線性植入）；**P3_plant** = 於非 vol 欄（MS_Return_5）在 onset 加 0.5σ 偏移 → Q_B 去 vol 版三折必 ≥ +0.05（讀出器有力）。
- Go 線（沿用）：mi_lb > null95 ∧ > +0.002 ∧ folds_pass ≥ 2；**Q_B 主判定只認「去 vol 家族 + vol-matched 對照」讀法**。

### P3 事件驅動觀測時鐘（裁決 2、6）
- 四時鐘 × 兩變體 × U9；主讀數 = 日聚合 Sharpe_mf(Tk) − Sharpe_mf(T0)；null = T4 三百次 p95（計數效應）+ ex-2021 專屬 null；逐年、逐幣、曝險、換手。
- **P3b**：把 P2 的 Q_B（去 vol、vol-matched）改在 T1 epoch 樣本上重跑，報 ΔMI 對 bar 樣本。
- Gate：T1 或 T3（變體任一）Δ > T4 p95 ∧ ex-2021 > 專屬 null ∧ ≥ 2/3 折 ∧ 逐幣 ≥ 6/9；T2 只報（Volume 品質）。

### P4 兩時鐘裁決表（裁決 1、3；純文件）
| P1 | P2 Q_B（去 vol） | P3 | 結論 / 動作 |
|---|---|---|---|
| 平坦 | ≤ null | ≤ null | **1-min 於方向層收口（L-WC1-01）**：快時鐘合法角色 = 執行（R-L201）+ 日曆棄權 shadow + 風控；1-min 訓練母體問題不是「稀釋」而是「無訊號」；前進 = 新 observation 模態 gate（`observation_modality_inventory.md` 的 well_gen12 候選） |
| 有斜率 | — | — | 反應速度值 = bps/小時 → 交 live 執行工程（不是新井） |
| — | > null 且 lead ≥ 15min | — | **事件偵測器 = 新井**：設計分層 semi-MDP（慢 option 決策 / 快 policy 執行），先過 oracle-MI gate 再議 RL |
| — | — | > null | 時間重參數化井（與裁決 6 相反的意外讀數，須 T4 與鄰域 θ 平滑檢查後才立案） |

### 預測（凍結，不得事後改）
- **P-1** P1 整體相位曲線於 ±240 min 內平坦：\|ΔSharpe\| < CI95、無單調；純執行延遲翻倉子集斜率 \|bps/小時\| ≤ 2 bps（≈ maker 成本量級）。
- **P-2** Q_A ≤ null（H = 24h 與 168h 皆是）：即使事後告知事件起點，1-min 觀測也讀不出方向（L-S6B-01 / oracle 複現）→ 「稀釋」命題沒有可被稀釋的東西。
- **P-3** Q_B 全欄 > null（事件聚集於高 vol，已知），**去 vol + vol-matched 版 ≤ +0.01**；lead-time 曲線於 L ≥ 15 min 全 ≤ null；P3_plant 三折可解。
- **P-4** P3 T1/T2/T3 兩變體 Δ 皆 ≤ T4 p95（事件時鐘只改計數）；P3b ΔMI ≤ +0.01。
- **P-5** Q_C：IC_onset-only 與 IC_pooled 同為噪音級（\|IC\| < 0.02），稀釋比無法定義為「訊號被稀釋」。
- **P-6 出水條件**（唯一反預測路徑）：Q_B 去 vol 版於 ≥ 2 折 > +0.02 且 lead ≥ 15 min，**或** P3 任一時鐘過全 gate 且 θ 鄰域（×0.5 / ×2）同號。

### STOP
P0 審計 → P1 相位掃描 → P2 三分解 → P3 時鐘 + P3b → P4 裁決表 → 每 Phase report 後 STOP。工具 `tools/well_gen/wc1_{common,p0_audit,p1_phase,p2_oracle,p3_clock}.py`（import 重用 wf1_run / wg7_common / wg8_common / wg9_common / wg10_common S0），`/worktree` 執行，合併需裁決。預估：P1 秒級、P2 分鐘級（HGB × 20 null × 3 折 × 4 格）、P3 分鐘級（每幣一次 1-min cumsum 掃描）。
