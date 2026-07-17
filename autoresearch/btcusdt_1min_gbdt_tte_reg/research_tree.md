# research_tree — btcusdt_1min_gbdt_tte_reg(gbdt 監督 probe 第六輪)

```
btcusdt_1min_gbdt_tte(L-TT01 期望值收縮 / L-TT02 oracle=噪音溢價+同源表)
└── 本 campaign(gbdt 第六輪,用戶指示定向重開):操作變因 = 標籤形態(序數→回歸,loss sq/abs 雙臂)× 通道結構(dual side-matched vs single τ_u)× c-過濾(|r_W|>10bps)
    ├── 假說(否證性):第五輪收縮是否源於標籤形態/通道結構設計選擇,而非條件分佈本身高熵
    ├── 七項議定(design 凍結 b41bcf2):τ_u=argmax|C[t+k]−C[t]| 最早位(方向不可知平倉鐘)/ 有號編碼三候選設計層否決(cosource 幾何=方向 proxy)/ y=τ/W∈(0,1] W{30,60} / c-過濾=幅度事件條件化(非方向)/ GT-D span≥0.4 正式 gate + posctrl 雙讀數 / G0 per-(structure,W) 拆組 / 判定樹 K0/K1/K2a/K2b/GO 預登記(任何 NoGo 不推翻 L-TT01)
    ├── Stage 0(smoke + cosource + G0,4.2min)
    │   ├── smoke:τ₊ cosource 與第五輪位元重合;RW 下 τ_u null 幾何右偏(med 47/60,非反正弦)
    │   ├── cosource 預測 3/3 命中:τ_u 同源翻面(|r_W| +0.46/方向≈0);tau_diff=+0.79(有號編碼否決證據);過濾後 τ± 方向同源 0.70→0.73
    │   └── G0 3/4 PASS:ORACLE_dual W60 +17.89(=第五輪)/W30 +7.65;ORACLE_single W60 +3.81、W30 −2.11(G0a fail 該面出局)→ Q-E:side-matching=headroom 大宗
    └── Stage 1 判定:NoGo,K2b(21min,72 full+360 null+4 posctrl+qdiag)
        ├── GT1 18/18(IC 0.082–0.156 vs null 0.024–0.050)——統計層第三次全活
        ├── GT2 雙分層 18/18(有號+|r_W| 並取,較 A1 更嚴)
        ├── GT-D 1/18:squared span 0.170–0.171 = 第五輪 0.17 精確複製(標籤形態假說否證+c-過濾無效);absolute ×1.3–1.9 系統性(L-TT03)但僅 v5/W60/τ₊ 貼線 0.414 過
        │   └── qdiag:predicted IQR p50 0.667 ≈ 邊際 0.700(95%)→ 條件分佈≈邊際=高熵是標籤性質,離散度天花板封死
        ├── GT3 0/8:TAU rt −8.4~−9.7;TAU−MARG |差|≤0.7bps/RT(abs 臂略優=離散度×1.8 兌換的全部);第十次經濟死
        └── posctrl_reg 4/4 雙讀數過(GT-D fail 歸因訊號非讀數)
```

結論:**L-TT01 不推翻、機制精修**(K2b)+ **L-TT03**(條件中位數
比條件均值離散 ×1.3–1.9 但天花板被條件≈邊際封死;GT-D 必要非充分;
side-matching=出場 headroom 大宗且本質是方向資訊)。
詳見 [closure.md](closure.md)。
