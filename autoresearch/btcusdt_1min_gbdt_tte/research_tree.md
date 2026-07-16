# Research Tree — btcusdt_1min_gbdt_tte

```
btcusdt_1min_gbdt_3class(L-3C01 robust label ✓ / L-3C02 weighting 關)
btcusdt_1min_gbdt_3class_v5(L-3C03 表徵軸關 / L-3C04 E2 邊界格降級)
btcusdt_1min_gbdt_3class_w1v5(L-3C05 交互 null,不平衡軸終局)
btcusdt_1min_gbdt_actionlabel(L-AL01 出場=進場重推導 / L-AL02 MI null 負帶)
└── 本 campaign(gbdt 第五輪):操作變因 = 極值時點 τ(路徑泛函,L-AL01 未覆蓋的最後標籤資訊面)× 特徵集(v3-94/v5-139)
    ├── 假說:τ* = argmax/argmin_{1..W} C[t+k] 若可預測且經濟可用(τ̂ 出場),打開執行層;否則 r_h 端點 + 路徑時點雙面窮盡
    ├── 六項議定(design 凍結):無條件雙通道 τ₊/τ₋(c-解耦)/ 5-bin 序數(反正弦近平衡,窗端=censored)/ rank-based gate(L-AL02 前置)/ G0 oracle kill switch / 網格大砍(c 面與 3C backfill 全免,32 full fits)/ E2 純擇時隔離(四臂只差出場)
    ├── Stage 0(G0 + 零 fit 同源基線)
    │   ├── 同源基線:corr(τ*, 有號 r_W)=±0.70、|r_W|≈0、RV≈0 → 同源通道=方向非幅度
    │   │   └── A1 記名修訂(Stage 1 前,零 peeking,收緊):GT2 分層 |r_W| → 有號 r_W
    │   └── G0 PASS(兩 h):ORACLE med +77k/+84k bps;但 ORACLE−MARG ≈ +29bps/RT ≈ 全部 headroom = 噪音 selection premium(Q-D)
    └── Stage 1 判定:NoGo,K2(GT1 6/6、GT2 6/6、GT3 0/2)
        ├── GT1:IC med 0.091–0.137 vs null 0.022–0.046(6/6 過)
        ├── GT2:有號分層 IC med 0.063–0.072 vs null 0.019–0.035(6/6 過)
        ├── post-hoc 三重控制:corr(τ̂,方向score)=0.80(八成重推導)但 partial IC(控方向+r_W)= +0.085、20 層不衰減 → 獨立成分為真
        ├── GT3 0/2:TAU ≈ MARG(差 <0.5bps/RT),E2 全負 rt −7.6~−10.1(第九次經濟死)
        │   └── 機制:U 型條件分佈期望值收縮——τ̂ std 2.9 vs τ* 20.3,IC 轉不成出場決策離散度
        ├── MI null 帶 6/6 全負(L-AL02 二次複現,rank-based 設計預先免疫)
        └── Q-B/C/E:W240 較 W60 弱 1/3;τ₊/τ₋ 對稱;v5 零交互(L-3C03 第四次)
```

結論:**L-TT01**(出場時點軸關閉;獨立路徑時點成分真實但經濟不可執行;
單源 OHLCV 標籤資訊軸——端點+路徑——整體終局)+ **L-TT02**(oracle-exit
上界=噪音 selection premium 只可當 kill switch;同源基線先於 gate 凍結;
時點 probe 必配 decision-dispersion 讀數)。
詳見 [closure.md](closure.md)。
