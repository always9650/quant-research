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
│
├─⌛ G2.5 | 【優先】棄權層（學 day-mean，棄權=續抱）：條件期望 > 58.5bps 的子集是否存在？
│         oracle 上界 +58%/年；第一版限內部特徵（市場狀態/波動/breadth） | — | —
├─⏸ G2   | 橫斷面監督雙臂（pointwise 主 / listwise softmax 副，禁先上序列模型 L-CAA09）：rank-IC 能否
│          >= 0.093？（G1 把打平門檻 0.064 抬到贏 0050 的 0.093）；評估須加掛 G1 §8 的 buyable filter | — | —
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
| 分散部署（k=3/5/10 為主形式） | 固定成本不隨 k 變、共同因子擋住分散 → k=1 全區間佔優（IC<0.12） | G0 §6 |
| listwise argmax（一天一樣本、label=買哪檔） | 樣本數 1811 vs 180107（100×）、argmax 丟棄排序資訊；改用 softmax 加權形式 | L-CAA02 |
| 漲幅榜零參數規則載體（rank#1 / rank1-10） | as-quoted +16.05 過 roll null，但 14.13% 選股在買入窗鎖漲停；繞開後 −23.78，與隨機 null 無異 | G1 §8（紅線 4）|
| 成交額榜 rank#1 作為「選股規則」 | 77.5% 是台積電、贏不了隨機 null（第 10 百分位）；它是單標的持有，不是橫斷面選擇 | G1 §2.3 |
| selector 的美股 beta 橫斷面臂 | beta spread 0.106 看似有料，但 split-half rho +0.097 不顯著＝估計噪音／時變 beta | §6.5 C |
