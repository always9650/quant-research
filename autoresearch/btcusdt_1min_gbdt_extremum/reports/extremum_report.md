# gbdt_extremum 報告 — 極值事件進場軸(2026-07-23)

design FROZEN commit 1252ee6(裁決點 A–J,含用戶修訂 a/b);
code commits 762b09e(G0)→ eefd58c(S1)→ 244b9e5(frontier+scan fix)
→ 3f4c377(s1t)→ 66295a1(npz 對齊);results 0a92935 / 369f367。
L-TT01 終局軸的記名重開;新 fits = 24(貼 cap;重跑均 bit-identical
錨定,s1t 12 重生以 inner-val IC 5e-5 錨)。

## 1. 判定:R-XT01(記錄件)——極值事件進場軸通過一次性 test 驗證

```
G0 guard : 8/9 cells 標籤完美 oracle > vol-matched null(kill switch 未觸發;
           DEF2×1440 容量淘汰 min-fold 427<500)
S1 stat  : 6/6 過(rank IC vs roll null + partial + 分層)
S1b A/B  : 3/6 過(DEF1×240 / DEF2×30 / DEF2×240;B 面 real > vm p99,≥3 折)
s1t test : 3/3 comb 層過(預註冊判準);DEF2×240 四折逐折全勝 p99
```

**DEF2×240(雙邊置中窗 W=240,θ=10bps)為最強 cell**:test 面
叢集去重 med net@mk2 h60 四折 [+8.36, +8.00, +9.77, +8.78],
逐折皆 > 各自 vol-matched null p99 [−0.58, −0.90, +3.76, +1.99];
comb +8.57 vs p99 −0.43。**不加冕**;地位 = R-TQ01/R-TH01 後
saga 第三個記錄件、第二個 held-out 選點 gate 通過的軸。

## 2. 四階段數字

### G0(零 fit,<1 分鐘,smoke 6/6)

- guard(標籤完美 oracle vs vol-matched off-event null,p99 裁決
  p95 雙報):8/9 PASS——lookahead 標籤下的預期,僅為 kill switch。
- **G0b 方向重推導刻度**:corr(label, 有號 r_W)DEF1 = +0.50(W30)
  → +0.30(240)→ +0.20(1440);DEF2/DEF3 僅 0.02–0.18(遠低於
  tte 的 0.80)。
- **G0d nowcast 洩漏(本 campaign 的核心結構發現,L-XT01)**:
  DEF2×30 max|IC| 0.25、DEF3 0.44–0.57,頂部特徵全為過去腿
  (`Return_1`/`MS_Return_5`/`OC_Gap`)——置中窗/zigzag 標籤一半由
  過去決定,「現在處於 running extreme」是可觀測 nowcast;
  DEF1(純未來窗)無此污染但 IC 僅 0.02–0.10。

### S1(24 fits,C00 凍結,inner-val held-out)

| 問題 | ic med₄ | partial med₄ | 分層 med₄ | 判定 |
|---|---|---|---|---|
| DEF1×30 | +0.1003 | +0.0513 | +0.0528 | PASS |
| DEF1×240 | +0.0614 | +0.0493 | +0.0542 | PASS |
| DEF1×1440 | +0.0243 | +0.0249 | +0.0267 | PASS(f3 單折貼線) |
| DEF2×30 | +0.3157 | +0.3111 | +0.2913 | PASS |
| DEF2×240 | +0.1303 | +0.1279 | +0.1274 | PASS |
| DEF3 | +0.4825 | +0.4824 | +0.4810 | PASS(nowcast 主導) |

roll null p95 ≈ 0.004–0.013;partial 控有號 r_W 幾乎不衰減——
與 nowcast 洩漏相容(r_W 控不掉過去腿成分),**高 IC ≠ 高經濟**。

- 選點(min-τ 容量優先,med net@mk2 h60 ≥ +10bps 且 n_clu ≥ 200):
  frontier 為**高原非尖峰**(DEF2×240 f1 全部 22 個合格 τ 格 med
  ≥ +11.9);但選點面 med≈+10 是停止規則機械產物 → S1 econ 列降級
  為資訊件(L-XD01),裁決交給 S1b。

### S1b(A/B 硬化;A=56780/PURGE 1440/B=56780,exit_oracle E literal)

| 問題 | B 面 per-fold real(vs 各自 vm p99) | 有效折 | 判定 |
|---|---|---|---|
| DEF2×240 | f0 +11.67(−0.45)/f1 +14.99(+0.94)/f2 +11.17(+6.67) | 3/4 | **PASS** |
| DEF1×240 | f0 +3.53(−1.98)/f1 +12.91(+0.86)/f3 +18.23(+12.42 貼線) | 3/4 | **PASS** |
| DEF2×30 | f0 +3.80(+0.16)/f1 +13.93(+2.71)/f2 +8.53(+8.41 貼線) | 3/4 | **PASS** |
| DEF1×1440 | comb +2.91 ∈ [p95 +2.41, p99 +4.83) | 3/4 | GREY |
| DEF1×30 / DEF3 | 僅 f1 一折有效 | 1/4 | FAIL |

B 面 med 脫離 +10 機械值自由浮動(+3.5~+18.2)= 選點停止偏置被
控制後訊號仍在。

### s1t(一次性 test 驗證,單次消耗強制,零選擇回饋)

comb 層(vol-matched null):

| 問題 | 折 | h60 mk2 real | vs p95/p99 | h60 tk10 | hW mk2 | hW tk10 |
|---|---|---|---|---|---|---|
| DEF2×240 | 4/4 | **+8.57** | +/−1.14 / −0.43 | +0.57 | +8.30 | +0.30 |
| DEF2×30 | 3 | **+8.74** | +0.08 / +0.70 | +0.74 | +8.97 | +0.97 |
| DEF1×240 | 3 | **+4.84** | +0.37 / +1.65 | −3.16 | **+13.04**(p99 +6.32) | **+5.04** |

- DEF2×240 逐折 [+8.36, +8.00, +9.77, +8.78] 全 > 各折 p99——
  saga 首次在**叢集去重、四折、test 面**同時成立的正淨值
  (對照 R-TH01 net_clu 僅 2/4 正;注意會計差異:彼為叢集 mean、
  此為叢集 med)。
- DEF1×240 的 h60 臂 f2 (+3.52) 低於該折 p99(+6.87),comb 過
  但折層混合;其 **hW240 臂**反而最強(+13.04@mk2、+5.04@tk10
  皆勝 null)= DEF1 訊號在自身尺度出場時表達最好。
- **taker 敏感**:DEF2 兩臂 tk10 僅 +0.3~+1.0 = maker 依賴;
  唯 DEF1×240 hW240 在 taker 下仍 +5.04。

### 方向重疊讀數(記錄,不裁決)

corr(s, R-TH01 方向 score):DEF1×240 0.48–0.74/DEF2×240
0.22–0.65/DEF2×30 0.20–0.46(inner-val 與 test 面一致)——
**部分重疊、非獨立 alpha,也非純重推導**;與 R-TH01 訊號的邊際
增量(疊加或取代)是後續問題,本輪不裁決。

## 3. 事故記錄(三起,全部被守衛攔截,零污染)

1. **掃描 bug(run 1–2)**:τ=0 全選 → 單一巨型叢集 → n_clu=1
   提前 break →「24/24 選點無解」為 artifact;修正後規則不變、
   全網格掃描。教訓:**n_clu 對 τ 是駝峰型,任何 min-τ 掃描不可
   以容量作 break 條件**。
2. **npz f3 test 流短 58 列**(label-valid rows only):pre-flight
   在一次性 TSV 建立前攔截,test 零消耗;corr 讀數改 pos 對齊。
3. **背景指令 cwd 漂移**:一次誤對主 repo 舊版執行,argparse
   choices 立即拒絕;無讀寫發生。

## 4. 誠實邊界

1. **test 消耗範圍**:本輪 = 預註冊 3 問題 × 有 τ* 折的單次讀取;
   讀數為叢集 **med**(Q1/mean 未讀,保全單次性——如需補齊屬
   記名補充輪,gate 禁用)。
2. **方向重疊 0.2–0.7**:R-XT01 的「相對 R-TH01 淨增量」未量測;
   兩訊號叢集重合率、正交化後殘餘 edge 皆為開放問題。
3. **maker 依賴**(除 DEF1×240 hW):計價縫隙裁決仍屬 L2
   (R-XD01 規格書);L2 案現在有兩個客戶(R-TH01 + R-XT01)。
4. **DEF3/DEF1×30 的高 IC 無經濟**:nowcast 洩漏軸死於 S1b 折
   廣度(僅 f1),確認「知道現在是極值」不含可收割資訊——
   L-XT01 與 L-TT01 拼圖互補(位置編碼死於期望收縮、事件編碼的
   nowcast 半死於折廣度,活下來的是 DEF1/DEF2 的 forecast 半)。
5. θ=10、W 網格、null 構造皆凍結;92→(本案)9 cells 的多重比較
   以 p99 裁決 + 預註冊 3 問題 test 全過,無 cell 挑選自由度;
   但 **S1b 規則(A/B literal、≥3 折)在看過 S1 選點面數字後才
   釘死**——方向為收緊、B 面事前未讀,惟嚴格說非 design 原始
   凍結件,記名於此。

## 6. 正交化輪(design_ortho FROZEN 0212203;2026-07-23;inner-val,test 零耗)

**判定:R-XT01 重定位——非獨立資訊軸,而是方向訊號的
test-verified 高容量操作點**(design_ortho 預註冊降級條款觸發
於 ranking 層)。三讀數三角定位:

1. **R1/R2 重合**:對部署 R-TH01(τ*_TH)bar Jaccard 僅
   0.01–0.19(f1 0.38);交集上方向一致 0.84–1.00。
2. **R3 XT\TH**:med +4.3~+12.4,幾乎全折 > vol-matched null
   p95(多數 > p99;如 DEF2×240 f0 +11.28 vs p99 −0.54)——
   **部署方向叢集之外的收割是真的**。
3. **R4 RESID(rank 正交化,容量凍結)**:comb −0.6 / −3.8 /
   −0.6,per-fold 幾乎全在 null 帶內——**s 的非方向成分單獨
   零 edge**。
4. **R5 TH_capmatch(純方向、XT 等容量)**:+7.2~+20.4,
   全面 ≥ XT(comb +13.9/+18.9/+12.6 vs XT +11.0/+10.6/+10.9)。

**合成**:XT 的收割能力(rank-線性意義下)完全由方向成分中介;
XT\TH 為正不是資訊獨立性,而是**容量**——R-TH01 的 min-τ(+10bps)
部署點切在尾部太深,把大量可收割方向 bar 留在桌上,extremum
編碼恰好(經由自己的誠實管線)test 驗證了那個更高容量的操作點。
**副產品發現**:方向軸在 XT 等容量處的 inner-val 去重 med
(+12.6~+18.9)優於 R-TH01 自身部署點——但 TH_capmatch 未經
test 驗證且容量由 XT 導出,升級它需要新的 test 消耗,屬新決策。

誠實邊界:RESID 只排除 rank-線性中介(非線性殘餘未測,先驗低);
XT\TH 的 null 為 off-subset 構造,f2/f3 折 null 帶較高(+3~+9)
係 B 段高 vol 池;preds/ s_iv 流已落盤供零 fit 復用(不入 git)。
