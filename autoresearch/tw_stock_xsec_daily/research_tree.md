# Research Tree — tw_stock_xsec_daily（2026-09-07 結案 NoGo，見 [closure.md](closure.md)）

> 壓縮格式見 [_common.md §0.3](../_common.md)。每 trial 一行；詳述在 `reports/`。

```
root (繼承)
│  baseline.md §A：tw_stock 尚無 campaign → 無冠軍參數可繼承
│  跨 config 先驗：L-CAA02/04（選股天花板）、L-CAE02（成本×turnover）、
│                  tw_dist_stable（TW h1 統計 GO / 經濟未過）、L-UNI-02（規則勝 ML）
│  假設：橫斷面 × session 分解 × 深尾 三軸同時打破 saga 共同假設
│
├─✓ G0 | 母體普查：成本方程式能否先驗判死？ | IC_need=0.064 vs 既有 IC 0.024-0.044＝缺口 1.5-3× 非數量級；
│       隔夜/日內分離（+32.6 / −37.6）；k=1 分布右偏是 L-CAA02 的分布學根源 | Keep → [report](reports/g0_census.md)
│  │
│  ├─ 副產物 a：漲停 55.2% 於 09:30 後才鎖 → 日線 close==high 剔除法作廢，改 1min 判定
│  ├─ 副產物 b：榜新鮮度無差異（+31.51 vs +30.67）→ 免建盤中即時排榜
│  ├─ 副產物 c：日線 proxy 逐日 rank corr 僅 0.662 → universe 綁 1min 408 檔
│  ├─ 副產物 d：共同因子佔 label 方差 31% → 雙模組（selector demeaned / gate day-mean）
│  ├─ 副產物 e：集中優於分散（k=1 預設）——固定成本不隨 k 變、共同因子擋住分散
│  ├─ 副產物 f：oracle 棄權上界 +58%/年 @f≈0.3-0.5 vs selector@IC0.064 僅打平 → G2.5 優先於 G2
│  └─ 副產物 g：外部模態實測——美股 gate 軸有料（IC −0.09~−0.14，t 至 −6.0；U>V 50%）、
│               selector 橫斷面臂**否證**（beta split-half rho +0.097）；同期 corr 0.64=方差天花板
│
├─✓ 儀器 | 重建榜 vs 交易所實榜（rank.snapshots_twse 265 天 × 6 榜，權威來源）| overlap|coverage
│         0.991-1.000、rank_corr 0.979-1.000 → **重建邏輯無誤**；原始 overlap 高低完全由 coverage 決定 |
│         Keep → [report](reports/board_recon.md)
│  │
│  ├─ 缺口成分：turnoverK 只缺 5.4% 且**八成是 ETF**（選股 universe 本應排除）；volume 榜 98% 是 ETF
│  │             （事後正當化裁決 3 選 turnoverK）；漲幅榜缺 21.3% 且 **57% 是上櫃小型股**
│  ├─ 7769（鴻勁）168/265 天在成交額榜 top-100 卻**不在 tw_daily.bars** → Study B 要補的不只 1min，日線本身就有洞
│  └─ 單位正確（turnover 比值 0.975）但 tw_daily 成交量系統性低於交易所 ~1.8%（p5 −9.3%）；排序不受影響
│
├─✓ G1 | 三條基準線：隨機選股 bootstrap / 0050 buy-and-hold / 零參數規則載體 | 三條線量出，binding 是 0050
│       （+27.4%/yr、SR 1.26）而非隨機 null（−24.36 bps/day）→ selector 門檻 IC 0.064→0.093＝L-CAA04 天花板 1.86×；
│       三條規則載體 alpha 全部顯著負（|t| 2.4-24.1）| Keep → [report](reports/g1_baselines.md)
│  │
│  ├─ 副產物 a：成交額榜 rank1-10 贏隨機 null（z=+8.96）卻贏不了 roll null（z=+0.10）→ 可用資訊是
│  │             **靜態名單傾斜非動態排序**，而靜態傾斜已有 0050 這個近零成本載體
│  ├─ 副產物 b：成交額榜 rank#1 = 台積電 77.5%（40 檔、前 5 佔 85.9%）→「買榜首」根本不是選股規則
│  ├─ 副產物 c：漲幅榜 rank#1 +16.05 過了 roll null，但 14.13% 選股在 13:00-13:25 買入窗鎖漲停
│  │             → 繞開後 −23.78（落在隨機 null 內）；**執行可行性洩漏**（有別於 G0 的資訊時序洩漏）
│  ├─ 副產物 d：U 臂隱含 IC 0.060→0.003 → 成交額榜的排序資訊**只存在於隔夜段**（P-TWX-5 更強版）
│  ├─ 副產物 e：日均值序列 54-76% 由 0050 隔夜段解釋 → G2.5 要預測的大半是「0050 今晚漲不漲」，
│  │             直接接上 design §6.5 B 的前一晚美股臂（t=−3.9~−6.0）
│  └─ 副產物 f：positive control 實測確認 IC_need 算術（IC +0.0684 → k=1 net +0.64 ≈ 打平）；
│               k=1 在全 IC 區間優於 k=3/5，G0 §6 由解析式升級為實測
│  └─ 副產物 g：**更正（2026-09-02）**——binding 線原取 0050 24h＝曝險不匹配。改用
│               曝險匹配的「0050 同窗隔夜」後：池 +30.01 vs 0050 +5.65 bps/day，
│               **gross 超額 +24.4 bps/day、四折 4/4 全正、SR 4.94 vs 0.87**；
│               缺口 100% 是交易成本。門檻 IC 0.093 → **0.086**
│
├─✗ G2.5 | 【優先】棄權層（學 day-mean，棄權=續抱）：條件期望 > 58.5bps 的子集是否存在？| **軸成立、
│         gate 不成立**。旋轉本身值 −33.59 bps/day（日內段 −24.91 躲不掉 58.5 的成本）→ 價值全在
│         「少旋轉」而非「選日」。**補上 saga 分級協定（4 折 + inner-val 選擇）重跑後裁決翻轉**：
│         median +12.3% vs roll-null p95 +12.7% FAIL、per-fold Q1 −7.0% FAIL、對 0050 逐折 0/4
│         | GateFail → [audit](reports/data_grading_audit.md) / [第一版](reports/g2_5_gate.md)
│  │
│  ├─ 副產物 a：**規格衝突攤開**——design §5 與 g0 §7 的 oracle 用空手語意，裁決 9 凍結的是續抱；
│  │             資訊集不同（flat 決策在 13:00 可見早盤；hold 決策在 09:00 只到 close(t-1)），兩套並報
│  ├─ 副產物 b：**預註冊判準退化**——「年化淨 > 不棄權且 turnover 降 ≥50%」隨機 gate 同樣滿足；
│  │             正確分母是**同 f 隨機 gate**，非 f=1
│  ├─ 副產物 c：美股特徵確有增量（rank-IC 0.124→0.197、capture 11.2%→18.0%），獨立確證 §6.5 B
│  ├─ 副產物 d：flat 臂**先驗判死**——positive control 顯示 IC 0.28 僅 −2.9%，要贏 0050 需 IC≈0.7
│  ├─ 副產物 e：L-UNI-02 第四次確證（零參數永不旋轉 勝 訓練 gate），同構於 G1 §2
│  └─ 副產物 f：**session 分解的前提在成本下不成立**——躲開日內段的價值 24.9 < 執行代價 58.5
│  └─ 副產物 g：**方法學稽核（2026-09-02）**——第一版在 OOS 面上挑 f（4 臂 × 6 f 取 argmax）＝
│               在 test 面上做選擇；+14.8% 是選擇性最大值非估計值。折間異質性大到變號
│               （inner-val fold2 −39.0 vs fold3 +41.3），pooled 讀數把它平均掉了
│
├─◐ G2   | **第三臂 Phase 0 探針過關立項**（2026-09-02，spec 57fea1b 跑前凍結）：尾端隸屬 label
│          AUC 0.62-0.76 四折一致（null 0.52、junk 0.4988）、hit@1 達隨機 3.9×（**unfiltered；Phase 2 對帳後降級為 2.5×**）；但 Y2 最佳僅
│          inner-val +9.3% < 曝險匹配 benchmark +13.9% | Keep → [report](reports/g2_arm3_phase0.md)
│  │
│  ├─ 副產物 a：**k=1 是最差選項**（四組態全部 k=1<k=3<k=5）→ 推翻 G0 §6「集中優於分散」；
│  │             top-K 隸屬 label 教集合不教集合內排序，部署 k 應貼近 K_label
│  ├─ 副產物 b：**瓶頸是「沒濾掉昂貴的錯」不是「找不到贏家」**——命中時 mean +342.6bps、
│  │             98.3% 覆蓋成本、真實名次中位數 4（非下緣）；未命中時 −58.8bps（比池平均差 88.8）
│  │             → 修法是 **meta-label/棄權**（接 R-CT01/R-DC01 活井），不是加特徵
│  ├─ 副產物 c：window label 兩面皆勝 board（P-TWX-13 反向）→ 不必為「更可學」遷就榜定義
│  └─ 副產物 d：AUC 不可跨 N 比較（池大＝問題簡單）；N 面很吵（相鄰 N 差 33pp），
│               挑 N=60 本身是高變異選擇 → **建議先不花 test 面**
│
├─✗ G2-P2 | **第三臂 Phase 2**（2026-09-02，spec 455d263 / b6762ae / c7df059 皆跑前凍結）：對帳 → 棄權層 →
│          產業對映 → v5 → **test 面單次消費**。inner-val 唯一過 §5.6 三條件的組態（N=60/k=5/續抱會計）
│          在 test：median +27.7%、四折全勝同持續率隨機選股 p95（−16.5）與 roll p95（−30.3）40–95 pp，
│          **但 Q1 −11.5%（2022 熊市折 −57.3）、對 0050 24h 勝 2/4** | GateFail → [report](reports/g2_arm3_phase2.md)
│  │
│  ├─ 副產物 a：**對帳**——hit@1 0.394→0.251 的差距 94% 來自 buyable filter；模型 top-1 有 33% 日子是鎖漲停
│  │             （池基率 1.6%，20×；命中率 0.687 vs 買得到 0.263）→ **棄權規則 #1**；所有 hit@k 改報 filtered
│  ├─ 副產物 b：**棄權層 GateFail**——s1-thresh / meta-slot / meta-day × 2N × 2k × 4f = 48/48 過不了同 f 隨機 p95；
│  │             junk 臂走同一選擇協定 +76.6% > 真臂冠軍 +55.2%（curse ≈ +20 pp）；positive control（AUC 0.65）
│  │             也過不了 p95 → 4×175 天下設計無 power；Stage 1 機率對 V>0 無鑑別力（AUC 0.46–0.56）
│  ├─ 副產物 c：**續抱會計**（再提名者不賣掉重買）= 零參數把 N60/k5 由 +9.3%→+38.7%（inner-val）；腿拆解
│  │             隔夜腿 ≈+158% 毛 / 成本 −76% / 續抱日內腿 −32%；曝險 47% slot-day 變 24h → benchmark 換 0050 24h
│  ├─ 副產物 d：**同持續率隨機選股 null 深負**（−38%/yr）→ 「哪天換」不重要、「換成誰」重要 50 pp；
│  │             selector 排序能力首次以 null 對照量出（test 面亦 4/4）
│  ├─ 副產物 e：產業對映美股 CLOSE（ΔAUC ≤ +0.004 = junk 置換臂）；v5 日線 143 欄 CLOSE（ΔAUC ≤ +0.002，
│  │             v5-only 劣 0.08；junk-v5 把 Q1 +21.9→−5.7 = L-HP02 在 TW 實測）
│  ├─ 副產物 f：預測 8 條 6 中 2 反（P-TWX-18、23 皆「高估少旋轉紅利的穩定性」）
│  └─ ★ **四個 TEST 面已花**（design §5.7.5）：arm-3 任何變體此後 DEV 只剩 inner-val；乾淨 hold-out 只剩 FROZEN
│       （檢疫區、需另立條文）、2026-09-02 後前向、Study B +51 檔。**待用戶裁決：續抱會計是否屬裁決 9 範圍**
│
├─✗ 儀器 2 | **上櫃代號正規化 bug**（2026-09-04，fix f33da26）：`norm_symbol` 先剝 .TW 再剝 .TWO → `3081.two`→`3081O`，
│           572 檔上櫃股全部對不上 tw_min；universe 408 → **580**（+172 檔本就有 1min）；board-slot 覆蓋 0.584 → 0.712；
│           Study B「缺 51」中 19 檔早已有資料 | 全部既有讀數重定名 **Study A(408)**；Study A′ 等 batch 2 補齊後重跑
│           → [report](reports/symbol_norm_bug.md)
│  ├─ Study B batch 1（32 檔真缺）2026-09-03 完成，tw_min 612 檔，覆蓋 0.852；batch 2 = 581 檔常客 → 1.000，**2026-09-06 完成**（tw_min 1,189 檔）
│  └─ 池定義三條（20 日完備 / 13:00 鎖漲停雙邊剔除 / 禁日線規則）併入 Study A′（design §5.8）
│
├─◐ Study A′ | **修正 universe（1,189 檔）+ §5.8 池定義逐字重跑**（2026-09-07，batch 2 於 09-06 補齊、exec cache 重建含 13:00 快照；
│           全部 inner-val，`--pool-def aprime`）：池變便宜（隨機 null −24.4 → −17.7 bps/day、池 gross +34.2 → +41.1）、
│           selector 變弱（Phase 0 AUC 0.733 → 0.679 = 8×IQR；G2.5 20 格 median 全負，同格 Δ −29.5 > IQR 23.3）、
│           續抱會計 N60k5 median +38.7 → +30.0 但 Q1 +21.9 → −10.6（N100k5 +44.1 / Q1 +30.6 反成最佳格）、旋轉率 0.53 → 0.67；
│           §5.8.2 在池層剔除鎖漲停後 G1 漲幅榜幻影邊際消失（rank#1 +16.05 → −2.28）、Phase 0 hit@1 buyable 0.251 → 0.257 不變
│           → **universe 偏誤方向 = A(408) 高估 selector、低估池** | 消融：§5.10.3 xboard100 1.12×（P-TWX-25 成立）、U 口徑 −288%/yr
│           （26 半成立）、池軸 gainer > turnover > vol20（27 前半否）；§5.10.9 混合池不優於端點；§5.10.7 四修法 Δgap ≤ 0.01、
│           唯 rank-ize hold f=0 +12～+17 pp 但逐折重洗（P-TWX-28 形式 FAIL）；§5.10.8 hedge-24h/β=1 median −21.9 pp、Q1 −3.5
│           （P-TWX-29 三條 FAIL：三折溢價換一折保險）| 儀器：20 日完備規則會遮到 0050 基準（已修 fb1d83b）；4 檔下市無資料、
│           實榜另 141 檔（1.8% 榜位日）不在 tw_daily | **Noise**（A′ 不改變 G2.5/G2-P2 的 GateFail；exposure 層無效）
│           → [report](reports/study_a_prime.md)
│  │
│  └─✗ 附錄 A′-pool-stability（2026-09-08，design §5.11 跑前凍結 41a3789）：**池變動速度不是旋轉成本主因**——常客名單
│        （W=60 d≥10 / W=120 d≥20）把池每日進出 16.6 → 2.9 檔（−83%），旋轉率只降 0.67 → 0.47–0.58、成本腿縮 18–29 pp
│        （P-TWX-31 預測 ≥30 未達）；V 腿反增 +20～+43 pp、W 腿（日內）崩 −19～−47 pp 全數抵銷，fold 2 更深負（−69～−93）；
│        最佳格 regular-W60 N100k5 median +51.6 / **Q1 +20.5 < +30.6**；top-360 把 selector 隔夜邊際歸零（V 腿 −0.2、Q1 −23.3）；
│        (a) 在新工具逐位復現 A′ §4.1 | **GateFail**（kill criterion 成立 → 池定義軸關閉，不接前向）→ [report](reports/pool_stability.md)
│
├─⏸ G2   | 原雙臂：橫斷面監督雙臂（pointwise 主 / listwise softmax 副，禁先上序列模型 L-CAA09）。**G2.5 後需
│          重新定向**：最佳旋轉頻率趨近 0 → 問題不是「今晚買哪檔」而是「挑一籃子持有一段時間」；
│          立項前先重算低頻版 IC 門檻（G1 的 0.093 是在 turnover 245 下算的，會大幅下修）；
│          評估須加掛 G1 §8 的 buyable filter | — | —
└─⏸ G3   | RL 僅做 sizing/棄權（L-CAA02：模型只在 sizing 軸加值） | 需 G2 或 G2.5 先過 | —
```

## 兩階段（§10）

```
Study A（408 檔，覆蓋 0.591）── 立即執行 ──┐
                                          ├─→ A/B 差異 = universe 偏誤量級（P-TWX-10）
Study B → **Study A′（1,189 檔，覆蓋 1.00）── 2026-09-07 已跑 ──┘**   協定逐字相同、起點齊頭（L-UG02 成立）→ [report](reports/study_a_prime.md)
```

## 廢棄分支

| 分支 | 廢棄理由 | Lesson |
|---|---|---|
| cc 口徑（收盤買→隔日收盤賣，原始構想） | 11 年 gross −3.5 bps（t=−1.17），未扣成本已負 | G0 §1 |
| `rank.snapshots` 作 universe 來源 | 僅 227 天且停更 13 個月；降級為儀器驗證集 | G0 §0 |
| G0 §0 的 changePercent_up 重建對帳 0.498 | 探索階段未工具化、程式碼未留；工具化重測 Yahoo 0.794 / TWSE 0.785，條件重疊 0.998 | 儀器 §2 |
| 日線 proxy label（擴大到全市場 1443 檔） | 逐日 rank corr 0.662 → IC_need 0.064→0.097 | G0 §5 |
| 日線 `close==high` 剔除漲停 | 過度保守；55.2% 於 09:30 後才鎖、過半可買到 | G0 §2 |
| G2.5 第一版的 +14.8% 頭條 | 在 OOS 面上挑 f，違反「選擇只在 inner-val」；協定下 median 過不了自己的 roll null | 稽核 §4 |
| flat（空手）棄權臂 | positive control：IC 0.28 只給 −2.9%，要贏 0050 需 IC≈0.7；實得 0.09 | G2.5 §4.3 |
| 分散部署（k=3/5/10 為主形式） | 固定成本不隨 k 變、共同因子擋住分散 → k=1 全區間佔優（IC<0.12） | G0 §6 |
| listwise argmax（一天一樣本、label=買哪檔） | 樣本數 1811 vs 180107（100×）、argmax 丟棄排序資訊；改用 softmax 加權形式 | L-CAA02 |
| 漲幅榜零參數規則載體（rank#1 / rank1-10） | as-quoted +16.05 過 roll null，但 14.13% 選股在買入窗鎖漲停；繞開後 −23.78，與隨機 null 無異 | G1 §8（紅線 4）|
| 成交額榜 rank#1 作為「選股規則」 | 77.5% 是台積電、贏不了隨機 null（第 10 百分位）；它是單標的持有，不是橫斷面選擇 | G1 §2.3 |
| selector 的美股 beta 橫斷面臂 | beta spread 0.106 看似有料，但 split-half rho +0.097 不顯著＝估計噪音／時變 beta | §6.5 C |
| meta-label 棄權層（s1-thresh / meta-slot / meta-day） | 48/48 過不了同 f 隨機棄權 p95；junk 臂經同一選擇協定更高；positive control 亦過不了 → 無 power 亦無訊號 | Phase 2 §2 |
| 產業對映美股（SOXX/AAPL/SPY 類別型） | ΔAUC +0.0001/+0.0036 = junk 置換臂；econ 反降 | Phase 2 §5 |
| v5 日線 143 欄（+v5 / v5-only） | ΔAUC ≤ +0.002 在 junk 帶寬內；v5-only 劣 base 0.08 AUC、econ −70 pp | Phase 2 §6 |
| Phase 0 的 unfiltered hit@k（0.394 / 3.9×） | 33% 的 top-1 鎖漲停買不到；filtered 口徑 0.251 / 2.5× | Phase 2 §1 |
