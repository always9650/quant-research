# Research Tree — tw_stock_strong_move（2026-09-08 立案）

> 壓縮格式見 [_common.md §0.3](../_common.md)。每 trial 一行；詳述在 `reports/`。規格 [design.md](design.md)。

```
root (繼承)
│  tw_stock_xsec_daily 結案 NoGo（L-TWX01~09）：隔夜段訊號真，死於 H=1 旋轉成本 + 續抱日內段 + regime
│  儀器全部沿用：aprime 池、exec cache 1,189 檔、雙軌價格、folds 協定、0050 未遮罩
│  唯一新軸：持有期 H；label 隨之改為 H 日尾部隸屬
│
├─✓ G0 | 持有期掃描：H=1 的成本牆能否靠拉長 H 攤掉？| H=1 全載體 −122~−155%/yr（L-TWX01 再證）；
│       mom20/mom60 top-10 於 H=20 淨 +38/+43%/yr、四折過 null p95、mom20 四折贏 0050；H≥40 由 2024 折撐起不採
│       | Keep → [report](reports/g0_hsweep.md)
│  │
│  ├─ 副產物 a：訊號**只在尾部**——全池 rank IC 零或負、D1–D9 平、D10 跳起、top1% 為 D10 2~3×；k 5>10>20>50>100
│  │             → label 改尾部隸屬、評估用 precision@k，IC/lambdarank 會判死它（解釋 L1 診斷從未見到動能）
│  ├─ 副產物 b：逐筆彩票型（med −50~−140 bps、%pos 0.48、q1 −1,100 / q3 +1,300）；日組合 %days>0 0.59–0.63
│  ├─ 副產物 c：多日持有下收益仍全在隔夜腿（H=20 on +900~+980 / in −540~−590）→ 只在 pm 窗進場
│  ├─ 副產物 d：熊市折 f1 動能尾部絕對 ≈ 0、相對 0050 +30 pp（與 H=1 selector 跟市場崩相反）
│  └─ 副產物 e：hi250 IC 最高但尾部小；gain1300（漲幅榜訊號）任何 H 皆不過；rev5 / lowvol20 為負 spread
│
├─⏸ G1 | 規則載體基準線：PURGE 41 + sticky + 滑價後 mom20/mom60 top-10 H=20 是否仍過 null / 0050 / Q1>0 | 待跑
├─⏸ G2 | LightGBM 尾部分類器（前 2%）+ junk 臂 + positive control，inner-val 選點 | 需 G1 過
├─⏸ G2.5 | 市場層棄權（單變數 gate） | 需 G1 過
└─⏸ G3 | RL sizing | 需 G2 過，依 L-CAA02 不預立
```
