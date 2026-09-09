# Research Tree — tw_stock_strong_move（2026-09-08 立案 → **2026-09-09 結案 Converge**，見 [closure.md](closure.md)）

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
├─✗ G2 | LightGBM 尾部分類器（前 2%）能否贏規則載體？| **FAIL（precision 過、econ 不過）**：inner-val 四折 precision@10 中位
│       0.095（4.54× 基準、junk p95 0.027）> 同面載體 0.089，但 econ 中位 **+12.5 < 同面載體 +15.3**、僅高過 junk p95 中位 +11.6 0.9 pp，
│       且第二道欄（G1 test 面 +34.4 / +30.4）差距更大；P-TSM-03 成立（+6% ≤ +30%，未觸洩漏審計）、P-TSM-04 部分成立（2% 維持）
│       | Drop（ML 無立項資格）→ [report](reports/g2_tail_clf.md)
│  │
│  ├─ 副產物 a：**尾部命中率不是瓶頸**（L-TSM01）——positive control 把 precision 拉到 0.389（18.7× 基準）econ 仍只有 +14.8，
│  │             與 precision 0.095 的主臂、0.089 的規則載體同一檔 → 要 econ 就得把 econ 放進 label 或改成 sizing 層問題
│  ├─ 副產物 b：對尾部隸屬訓練的 GBDT **退化成買最高波動**（L-TSM02）——gain 44.9% 在 vol20、入選名字 vol20 池內 rank 0.936、
│  │             逐筆 q1 −1,430 bps（載體 −1,345）；高 vol 同等放大左右尾
│  ├─ 副產物 c：增量是**靜態傾斜非時點**（L-TSM03）——主臂只 1/4 折過自己的 roll null（慢速特徵 vol20/mom60/mom120 佔 gain 71.7%），
│  │             與 G1 副產物 c 相反
│  ├─ 副產物 d：模型 3/4 折贏載體（+6.3/+5.0/+13.0/−20.1）卻輸四折中位——載體靠 f4 撐；差距完全落在 CI 內（每折 ±50~85 pp），
│  │             即「分不出來」，這正是 NoGo 的理由
│  └─ 副產物 e：洩漏 tripwire 乾淨（label-shuffle precision 0.025 ≈ 基準×1.2 = junk 池偏差；ES 偷看孿生臂 0.024）；
│                ES 樂觀由 fixed-tree 量出 = +0.009 prec / +3.9 pp econ；ES 選中樹數僅 9/12/57/30 → 訊號薄
├─✗ G2.5 | 市場層二元棄權（breadth / 0050-vs-MA60，單變數、自由度 1）能否壓 maxDD 與水下期？|
│       **FAIL 且方向相反**：24/24 格四折中位下降、maxDD **比同比例隨機棄權更深**（24/24）也比純降曝險更深（24/24）、
│       水下期 481→633~696 天；0/24 過隨機 null 與 roll null p95 | Drop（棄權軸關閉）→ [report](reports/g2_5_market_gate.md)
│  │
│  ├─ 副產物 a：**進場日報酬對市場強度負相關**（L-TSM06）——Spearman −0.10~−0.22，四組合同號；
│  │             mom60×breadth 近單調 Q1 +735 → Q5 −63 bps/trade → 載體本質 =「市場普遍走弱時買相對強勢股」
│  ├─ 副產物 b：閘門錯過反彈卻沒躲掉下跌 → 水下期反而拉長；連 f=0.13 的極端稀疏格 maxDD 仍是對照的兩倍深
│  ├─ 副產物 c：**資本中性會計是必要條件**（L-TSM07）——只對有交易日年化會把 f=0.13 灌成「品質提升」假象；
│  │             必配同比例隨機棄權 null 與 scaled（同平均曝險、零時點）線
│  ├─ 副產物 d：反向臂（事後、非證據）四折全正、maxDD −13.7/−14.7、水下 104/164 天、中位/maxDD 0.39→0.92、0.74→1.51；
│  │             **但只 8/24 格贏過 scaled 線、中位無一格贏自己的 roll null** → 多數是「持有較少」而非時點
│  └─ 副產物 e：inner-val 面 mom60（+33.9/Q1 +33.1）勝 mom20（+15.2/+6.5），與 test 面排序相反 → 載體差距不可分辨（同 G2 副產物 d）
├─✗ G3 | RL sizing | **不啟動**（需 G2 過；G2 FAIL → 依 design §5 與 L-CAA02 關閉）
├─✗ 盤中普查 | 當沖三大指標（跳空 / 動能漲幅 / 量能暴增）的日內腿值多少？（用戶 2026-09-09 指定，非 gate 階梯）|
│       **0/12 過 +43.5 bps kill line**，最佳格 −17.7 bps；池日內腿本身 −24.3 bps/場、勝率 0.417；
│       六條規則的 Q5 全是各自最負分位、**比隨機選股更差**；淨 −289~−470%/yr、六年皆負 | Drop（當沖軸關閉）→ [report](reports/g3_intraday_census.md)
│  │
│  ├─ 副產物 a：**日內腿系統性負漂移**（L-TSM09）——日線軌 close/open 獨立佐證 −28.9 bps；即 L-TWX01 的鏡像
│  ├─ 副產物 b：當沖選股指標是**單調反向指標**（L-TSM10）——gap Q1 −14 → Q5 −46；隨機 10 檔 −17.4 vs gap top-10 −86.4
│  ├─ 副產物 c：空方毛利為正但整個落在滑價假設上（L-TSM11）——gap top-10 零滑價 +105%/yr、帶滑價 −47%/yr；
│  │             借券/平盤下放空/處置股未建模 → 開放問題，非機會
│  └─ 副產物 d：（方法）exec cache 與日線 panel 是**兩條還原軌**（L-TSM12），跨軌相除必錯；
│                已查 `fwd_ret` 退路只觸發 0.033% → G0~G2.5 數字不受影響
└─◐ FROZEN | 單次具名消費 2025-01-02..2026-08-06（365 天、~18 視窗），3 個預註冊臂 |
        **主臂存活但無法歸因**：mom20 +117.2%/yr、過隨機 null（+25.2）、相對 0050 +65.4 pp（P-FZ-01 成立）；
        **但同期 0050 自己 +51.8%/yr**，且載體**輸給自己的 roll null**（+315.9）；P-FZ-02/03/04 三條全失敗
        | Spent（面已永久 in-sample，L-FT01）→ [prereg](reports/frozen_prereg.md) / [result](reports/frozen_result.md)
   │
   ├─ 副產物 a：**幅度是 regime 不是 alpha**（L-TSM13）——載體 3.4×、0050 2.8× 同向放大；洩漏審計通過（DEV 讀數逐項重現 G1）
   ├─ 副產物 b：**DEV 的「動態排序」歸因 OOS 沒重現**（L-TSM14）——DEV 4/4 過 roll null（p95 +10~13）→ frozen 輸給 roll null
   ├─ 副產物 c：**反向閘門在唯一一次預註冊檢定未過**（L-TSM15）——net −44 pp、maxDD 未達半數門檻、水下期 108→235 天惡化、1/4 過 null
   └─ 副產物 d：（方法）**幅度預測比方向預測有資訊量**（L-TSM16）——方向那條成立卻幾乎不含資訊，三條幅度/關係預測失敗才揭露 regime 主導
```
