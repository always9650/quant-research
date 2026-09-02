# Research Tree — tw_stock_xsec_daily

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
│          AUC 0.62-0.76 四折一致（null 0.52、junk 0.4988）、hit@1 達隨機 3.9×；但 Y2 最佳僅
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
Study B（459 檔，覆蓋 0.80）── 補資料後 ──┘   協定逐字相同、起點必須齊頭（L-UG02）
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
