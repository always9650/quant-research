# Design — well_trendsess1（趨勢方向 × 冷門 / 熱門時段 × Stage 6b he / mfe 出場的順勢 replay；零訓練）

> **預登記凍結（2026-09-17；用戶指令「以趨勢分析冷門 / 熱門時段，套用 Stage 6b he / mfe 跟著趨勢做（漲只多、跌只空），檢視有無效益」）**。零 RL、零訓練、零 frozen 讀取（dev < 2024-12-11；統計窗 2020–24）。
> 承接：**rulelib_htf1**（趨勢規則在 4h–1D 有經濟效益、全為 W1 = TSMOM 168h 同載體，L-RL1-01～06）+ **Stage 6b**（出場族 he = 決策格時間出場 / mfe = 窗內最大有利偏移出場；可觀測進場源 donch N20 / zz kz3 @15min）+ 時段軸（L-WS1-01 / L-SD1-01：方向層無時段漂移、每日兩腿殺死時段策略）。
> 打破的共同假設：先前時段井（sd1 E1/E2、ws1 P4）都是**方向未知**下測時段；先前段內衛星井（wsat1）是 W1 之上的**固定價格規則 overlay**、不分時段。本井是「**方向由 168h 趨勢給定 → 只順勢進場 → 6b 出場族 → 依冷 / 熱時段分層**」這個從未量測的交叉格。

## 問題
- **Q-A（順勢有無效益）**：在 168h 趨勢方向已知下，只做順勢的 15min 規則進場（donch / zz）+ he / mfe 出場，淨值是否為正、是否顯著優於逆勢（同規則、反向子集）與趨勢 placebo？
- **Q-B（冷 / 熱時段）**：同一順勢交易在熱門（高成交量小時）與冷門（低成交量小時）時段的淨值 / Sharpe 是否有差、差是否超過時段標籤 null？
- **Q-C（對 W1 的增量）**：任何過 econ 的 cell 是否為 W1 之外的獨立來源（corr / 左尾共現），或只是 W1 漂移的重新包裝？

## 資料與座標
- U9 1-min OHLCV（`Datas/wsat1_cache/{SYM}_1min_ohlcv.npz`，由 `Datas/{SYM}_1min_OHLCV.npy` 建；Date = open time），dev < 2024-12-11；統計窗 2020-01-01 → 2024-12-10。
- **趨勢 T**：4h bar 收盤（`Datas/universal/{SYM}_4hour.npy`；index = open time，收盤 = open + 4h）計算 `T168 = sign(C_t − C_{t−42})`（W1 sig1 載體）、`T720 = sign(C_t − C_{t−180})`、`Tagree = T168·1[T168 = T720]`（W1v2 agree720）。分鐘 m 的趨勢 = 最後一根**已收盤** 4h bar 的 T（因果）。
- **時段**：(i) **主定義（volume-defined，因果）**：逐幣、逐 UTC 小時，以 trailing 60 日的該小時平均成交量排名 → **hot = 前 8 小時、cold = 後 8 小時、mid = 其餘 8**（每日 00:00 UTC 更新，只用前 60 日）；(ii) 副定義（報告層）：UTC 固定四時段 ASIA 00–08 / EU 08–13:30 / US 13:30–20 / LATE 20–24（sd1 慣例）。交易歸類以**進場分鐘**所屬時段為準。
- **進場源（Stage 6b 可觀測源，canonical）**：`donch`（Donchian N20 @15min，`s6_ta_scanner.card_scan`）、`zz`（zigzag kz=3 @15min）；15min bar k 收盤確認 → **次 1min bar 收盤成交**（S6 保守一根延遲）；**順勢過濾：只保留 entry 方向 d = T 的觸發**（逆勢子集 d = −T 作對照臂，T = 0 者丟棄）。逐幣貪婪無重疊（持倉期間的新觸發跳過；同 6b）。第三進場源 `sess_open`：時段（hot / cold 連續區塊）起點順勢進場、區塊終點出場（純「在該時段順勢持有」）。
- **出場族（6b）**：`he_W60`（60 min 時間出場）、`he_W300`（300 min）；`mfe_W300`（**未來定義**：窗 (s, s+300] 內 v·(C_u − C_s) 極值首現格出場，`future_exit=true`，**只作天花板記錄件不進 gate**）；可執行代理 `tp1_W300` / `tp2_W300`：目標 = 進場價 ± k × ATR15(20)（k ∈ {1, 2}，ATR 取進場前最後已收盤 15min bar），**以 1-min Close 穿越判定成交**（保守；不用 H/L 觸價，L-WV1-01 (ii)），未達則 300 min 時間出場。
- **會計**：對數報酬 v·(ln C_exit − ln C_entry)；每筆兩腿 × maker 2 / taker 7 bps；**gate 用 taker**（L-S6M-01：maker 重放有效成本 ≈ taker），maker 併報。逐日跨幣等權 basket（每日各幣交易淨值加總後跨幣平均）→ Sharpe 年化 √365；逐年 2020–24、逐幣 9。

## Cells
| 維度 | 值 |
|---|---|
| 趨勢 T | T168、Tagree（T720 報告層） |
| 進場源 | donch、zz、sess_open |
| 出場 | he_W60、he_W300、tp1_W300、tp2_W300（sess_open 只有「區塊終點」） |
| 時段 | hot、cold（mid / all-day / UTC 四時段報告層） |

gate cells = 2 T × (2 src × 4 exit + 1 sess_open) × 2 sess = **36 cells**。家族 = (T, src)，α_family = 0.05 / 該家族 cell 數（donch / zz 8、sess_open 2）。

## Null 與判準
- **N1 趨勢 placebo（Q-A 主 null）**：逐幣把 T 序列 circular shift k ∈ [30 日, N − 30 日]，重做順勢子集選擇（交易損益不變、只改選哪些觸發），400 抽 → 順勢 cell 的 net taker Sharpe null；p = 抽樣 ≥ 實際的比例。**同時報**順勢 − 逆勢 Δ Sharpe 與其 N1 分佈。sess_open 的 N1 = 同 shift 下每區塊方向改用 shifted T。
- **N2 時段標籤 null（Q-B）**：逐幣把小時 → {hot, cold, mid} 的映射整體循環旋轉 r ∈ U{1..23} 小時（保留 8/8/8 結構、破壞與成交量時鐘的對齊），400 抽 → hot − cold Δ Sharpe 的 null。
- **econ gate（cell）**：net **taker** Sharpe > 0.5 ∧ p_N1 < α_family ∧ 逐年 ≥ 4/5 ∧ 逐幣 ≥ 6/9。
- **時段效益宣稱**：hot − cold Δ Sharpe 超 N2 p95 **且** 該側 cell 過 econ；否則只是「時段內 vol 不同」。
- **indep gate**：econ ∧ corr(W1 日損益，對齊 ts+1 日；L-RL1-01) < 0.5 ∧ 最差 5% 日共現 < 2×（[1.5, 2.5] 依 L-RL1-04 配起點掃描）。並報疊加 W1（等權）ΔSharpe。
- **孤立峰不立案**：鄰 exit（W60↔W300、tp1↔tp2）或鄰 T（T168↔Tagree）至少一格同過。
- **mfe 天花板**：記錄 mfe_W300 gross 與 tp_k / he 的 capture 比（可執行 / 天花板），不進 gate。

## 凍結預測（寫入後不得改）
- **P-1（順勢 he 淨值）**：donch / zz × he_W60 / he_W300 的順勢 cells taker net Sharpe **≤ 0.5 於 ≥ 15/16**；he_W60 每筆 taker 淨值平均 < 0（168h 趨勢漂移 ≈ 0.3–1 bps/h × 1h ≪ 14 bps 來回）；he_W300 gross 每筆 +2～+6 bps、taker 後 ≤ 0。
- **P-2（順勢 vs 逆勢）**：順勢 − 逆勢 Δ gross Sharpe **> 0 於 ≥ 12/16 cells**（趨勢條件性真實：順勢子集吃到 168h 漂移；wsat1 PB− 與 L-AA01 同構的「方向已知有資訊」），但 Δ 量級 ≈ 漂移 × 持有時間，taker 後順勢 cell 仍 ≤ 0。N1 p < α 的 cell **≤ 4/32**（方向漂移在 1–5 h 尺度可辨識但薄）。
- **P-3（冷 / 熱）**：hot 時段每筆 |gross| 與 std 大於 cold（vol 時鐘，L-WS1-01），但 **hot − cold Δ net Sharpe 落 N2 null 內於 ≥ 30/36 cells**；沒有任何 cell 因時段分層由負翻正過 econ。若有方向性差異，預測 **cold 側 Sharpe ≥ hot 側**（低 vol 時段趨勢漂移佔比較高、成本佔比固定）。
- **P-4（mfe 天花板 vs 可執行代理）**：mfe_W300 gross 每筆 ≥ +40 bps（未來定義、恆 ≥ 0）；tp1 / tp2 capture 比 < 0.3；tp_k taker net **不優於 he_W300**（TP 提早出場放棄漂移、被截斷的損失側保留；wv1 (d) 成本幾何同構）。
- **P-5（sess_open）**：時段順勢持有 taker net Sharpe **< W1 全日持有**（sd1 E2 同構：每日多兩腿）；hot / cold 兩側皆 < 0.5；hot vs cold Δ 落 N2 null。
- **P-6（立案）**：**0/36**；任何形式過 econ 的 cell corr(W1) ≥ 0.5 或共現 ≥ 3×（順勢子集 = W1 方向的稀疏採樣，必然共尾）。
- **P-7（對用戶問題的預答）**：「跟著趨勢做」在 1–5 h 尺度有**統計上**可見的方向條件性，但**經濟上**不可變現；冷熱時段只改變波動，不改變順勢交易的期望淨值。

## STOP
P0 對齊審計（1-min ↔ 4h 收盤逐 bit、T 因果性、時段標籤因果性、mfe ≥ he 恆等）→ P1 36 cells + 對照 + N1 / N2 + W1 獨立性 → report → STOP。工具 `tools/well_gen/wts1_common.py` / `wts1_p0_audit.py` / `wts1_p1_run.py`。

## P2 — 趨勢 gate 能否減少 6b 壞觸發（標籤層；預註冊 2026-09-17，用戶裁決開啟）

P1 把 he / mfe 當出場規則量淨損益，沒有回答用戶原設計的問題：**以 Stage 6b 的標籤模型（① R ≥ B = n×c_rt、② MAE ≤ κ·R、③ 持單 ≥ L_min）判好 / 壞觸發，趨勢方向 gate（漲只多、跌只空）能否降低壞觸發比例？** 本補格逐字沿 6b §2 構造（`s6b_labels.eval_trigger` / `classify` / 貪婪 claim），把 6b 的 (n, κ, Δ, W) 參數格全部保留，加上趨勢 gate 與時段分層。零訓練、零 frozen。

### 座標
- 資料 / 進場 / 時段 / 趨勢因果同 P1；進場源加回 **engulf**（6b 三個可觀測源全納入：donch N20 / zz kz3 / kline engulf @15min，`card_scan` canonical entries，次 1-min bar 執行）。
- **標籤參數（6b 凍結格逐字）**：c_rt = 14 bp；n ∈ {2, 3, 5} → B = n×c_rt ∈ {28, 42, 70} bp；κ ∈ {0.3, 0.4, 0.5}；(Δ,W) ∈ {d1W60（1-min 格、W = 60、L_min = 9 bar）、d15W300（15-min 格、exec bar snap 至下一 block 邊界、W = 20 block、L_min = 9 block）}；出場族 he / mfe。三條件依序 ① 成本 ② 潔淨度 ③ 持單下限，任一違反 = 壞觸發（vio ∈ {1, 2, 3}）。貪婪 claim 沿 6b（好觸發 claim 至 e、壞觸發 claim 至 s+W），**在未過濾的觸發流上做**；趨勢 gate = 對 claim 後的觸發流取子集（與 P1 N1 同理，趨勢 placebo 只重選子集）。
- **arms** = 3 src × 2 exit × 2 ΔW × 3 n × 3 κ = **108**（= 6b 144 扣 demo 源 36）。
- **趨勢集合（過去研究的 TF 調整）**：`T168`（W1 sig1）、`T336`、`T720`（P3 高原慢側）、`Tagree`（168∧720，W1v2）、`Tmacd168`（EMA 差核縮放至 168h：4h bar 上 (12k, 26k, 9k)、k = 168/(28.6·4)，sign(DIF)；L-RL1-02 時鐘不敏感核）。皆由已收盤 4h bar 計算。
- **時段**：volume-defined hot / cold / mid（P1 主定義）+ UTC 四時段（報告層）。

### 讀數
- 主讀數 **Δbad = bad%_with − bad%_all**（順勢子集壞觸發比例 − 全部觸發壞觸發比例；pp），附 bad%_against；分解 ①/②/③ 各自的 Δ。
- **N1 趨勢 placebo**：逐幣趨勢序列 circular shift（≥ 30 日）重選順勢子集，400 抽 → Δbad 的 null；p = P(null Δbad ≤ 實際 Δbad)（單側「有減少」）。α_family = 0.05 / 9（每 (src, exit, ΔW) 家族 9 個 (n, κ) 格）。
- **減少宣稱成立** ⇔ Δbad < 0 ∧ p < α ∧ 逐年 Δbad < 0 ≥ 4/5 ∧ 逐幣 ≥ 6/9；並附 **好觸發絕對數保留率** = good_with / good_all（趨勢 gate 機械上丟掉約半數觸發；保留率 < 0.4 時「減少壞事件」= 篩光交易，標記 `thin`）。
- 密度對照（6b K-6b-D 精神）：順勢流重跑貪婪後的好觸發 **每幣每年** 段數（6b 帶 [30, 1200] 段/fold 為 BTC 單幣 ~2 年折，不可直接套用，僅報告）。
- 時段：Δbad 於 hot / cold 各算；hot − cold 差配 N2 時段旋轉 null（P1 同構）。
- 模型層：單一「順勢旗標」作好 / 壞二分類的 AUC（= Δbad 的秩統計）；**不重跑 6b Part C GBDT**（其 obs = BTC 1-min v5 dev < 2022 cache，與本井 U9 2020–24 座標不同；若本補格成立再開）。

### 凍結預測（寫入後不得改）
- **P2-1（he 族）**：T168 gate 使 he 臂 bad% 下降 **1–4 pp**（絕對），減少幾乎全在 **①成本**（R < B：順勢子集多吃 168h 漂移 ≈ 0.7 bps/h × 持單時間）；②MAE 的 Δ 在 ±1 pp 內；③ 對 he 不 bind。d15W300 的 Δ（絕對值）> d1W60（漂移 × 5 h vs 1 h）。
- **P2-2（mfe 族）**：Δbad 較 he 小（|Δ| < 2 pp）——mfe 的 R 取窗內極值，兩個方向都有極值，方向資訊被出場定義吃掉；mfe 壞觸發以 ③short 為主。
- **P2-3（顯著性）**：he 家族 Δbad 過 α 的臂 ≤ 1/3（d15W300 多於 d1W60）；**T336 / T720 的 Δ 與 T168 差 ≤ 1 pp**（P3：168h 在高原快側，方向一致率高）；Tagree 減少幅度最大但保留率最低（≈ 0.3–0.35，`thin`）；Tmacd168 ≈ T168（P4 P4-4 同形）。
- **P2-4（時段）**：cold 的 Δbad 減少 ≥ hot；hot − cold 的差落 N2 null 於 ≥ 80% 的臂。
- **P2-5（engulf）**：engulf 全部觸發 bad% 最高（三源中；6b G2′ engulf obs 缺口 + 反轉語義）；順勢 gate 對 engulf 的 Δbad（pp）**≥ donch / zz**（逆勢 engulf = 逆 168h 趨勢做反轉，最壞子集）；但 engulf 順勢子集 bad% 仍 > donch / zz 順勢子集。
- **P2-6（上限）**：任何臂 Δbad 絕對值 ≤ 10 pp；順勢子集 good% 最高的臂仍 < 60%（n=2, κ=0.5, he_d1W60）；**「減少壞事件」不翻轉 P1 的經濟讀數**（順勢 he 執行 net taker 仍 < 0，P1 已量；本補格不重測經濟面）。
- **P2-7（立案）**：本補格不產生可立案載體（標籤為未來驗證、非可執行）；產出 = 趨勢 gate 對 6b 教材品質的量化 + L-WTS1-01 的 (e) 條。

工具 `tools/well_gen/wts1_p2_labels.py`；STOP：108 arms × 5 trends × 3 sessions → report → STOP。
