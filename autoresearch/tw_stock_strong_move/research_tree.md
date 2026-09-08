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
├─✓ G1 | 規則載體基準線：PURGE 41 + sticky + 滑價後 mom20/mom60 top-10 H=20 是否仍過 null / 0050 / Q1>0 |
│       **雙 PASS**：mom20 四折中位 +34.4 / Q1 +30.4、mom60 +29.7 / +19.4；4/4 過隨機 null p95（中位 +9.6）與 roll null p95；
│       相對 0050 各 3/4；P-TSM-01（−9% / 0%）、P-TSM-02（f1 +23.5 / +37.1 pp）成立 | Keep → [report](reports/g1_rules.md)
│  │
│  ├─ 副產物 a：會計階梯每步都小——sticky 對 mom20 無效（roll 0.05）、對 mom60 +2.5（roll 0.35）；滑價 −2.4~−3.9；unbuyable 1.6–2.2%
│  ├─ 副產物 b：**點估計過、區間不過**——每折 ~9 個獨立視窗，block-boot 90% CI 寬 ±40~60 pp，f1 兩載體皆含 0
│  ├─ 副產物 c：roll null 四折中位 p95 僅 +10 → 增量來自動態排序非靜態名單（與 tw_xsec G1-a 相反）
│  ├─ 副產物 d：相對 0050 的優勢集中於熊市折與 2023 上半；f3 兩載體輸/平、f4 mom60 −14 pp → 多頭平穩段不贏指數
│  ├─ 副產物 e：路徑很痛——日組合 maxDD −44/−47%、水下最長 696/477 天、逐筆 med-per-sym −220/−345 bps
│  └─ 副產物 f：對照格同 G0 形狀（k=5 更高但集中、k=20 衰減、H=10 f1 崩、H=40 靠 f4）→ H=20 k=10 主軸維持
├─⏸ G2 | LightGBM 尾部分類器（前 2%）+ junk 臂 + positive control，inner-val 選點；門檻 = mom20 k=10 H=20 +34.4 / Q1 +30.4 | G1 已過，待跑
├─⏸ G2.5 | 市場層棄權（單變數 gate）；目標壓 maxDD / 水下期而非抬中位 | G1 已過，可與 G2 平行
└─⏸ G3 | RL sizing | 需 G2 過，依 L-CAA02 不預立
```
