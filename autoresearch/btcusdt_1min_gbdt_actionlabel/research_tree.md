# Research Tree — btcusdt_1min_gbdt_actionlabel

```
btcusdt_1min_gbdt_3class(L-3C01 robust label ✓ / L-3C02 weighting 關)
btcusdt_1min_gbdt_3class_v5(L-3C03 表徵軸關 / L-3C04 E2 邊界格降級)
btcusdt_1min_gbdt_3class_w1v5(L-3C05 交互 null,不平衡軸終局)
└── 本 campaign(gbdt 第四輪):操作變因 = 標籤形態(4C/5C 動作型含平倉類)× 特徵集(v3-94/v5-139)
    ├── 假說:顯式平倉類補 3C 缺的出場自由度;出場時機若含獨立資訊,統計(X 通道)與經濟(E2 tim/rt_net)同時受益
    ├── 標籤議定:方案 (a) 位置條件 ≡ (c) r_h 條件式,收斂為 r_h 四切點量化 {−c,−c/2,+c/2,+c}(ε=c/2=單邊出場成本邏輯;零洩漏零路徑依賴;外圈 bin 與 3C 逐字同構);方案 (b) DP oracle 依 MCTS NoGo 剔除
    ├── 前置
    │   ├── probe --label-form {3c,4c,5c} flag-gated(K 類 prior correction/MI/null/posctrl/hier + X/XD 通道 + E2 close 映射);預設路徑 A/B 實跑 byte-identical
    │   └── smoke:posctrl 收回 ln4/ln5 各 ~93%(全網格 99%+);44 欄 schema 落地
    ├── 主網格 144 cell:錨定面 c10 × {4C,5C} × {v3,v5} × 4h × 4 折(64)+ c 面 {5,20} × v3(64)+ 3CV3 c20 backfill(16);null 36 組重校準 + x_null_p95(null fits 零成本副產品)
    └── 判定:0/16 GO;K2 機械落點,K1 誠實語意
        ├── G1+G2 0/16:主 score dQ1 全負 = 細分稀釋不增益,robust-label 效應 3 bins 飽和
        ├── GX 機械 16/16 = 假象:x_null_p95 全負(fast-HGB 校準不對稱,L-AL02);h≥5 觀測 mi_lb_X 亦負;h1 唯一正值 = 3C(c/2) 進場資訊重推導(5CV3/h1 score_ic_full 與 3C c5 score_ic 逐折同值 f1/f2 至小數 4 位)
        ├── operating point:close_pred_frac 15/16 < 0.5%(5C 全 0)= argmax 從不出場,E2 ≡ 3C hysteresis
        ├── G3 0/16:E2 全負、結構性改善 0/16、rt_net −8~−10bps/RT、follow-up trigger 未觸發(第八次經濟死)
        └── Q-B:4C vs 5C 無實質差異;mi_lb_XD 只 h1/h5 微正且同源
```

結論:**L-AL01**(動作型標籤/r_h 類別工程軸關閉,出場資訊與進場同源)+
**L-AL02**(binary MI null 帶負 p95 方法學教訓)。
詳見 [closure.md](closure.md)。
