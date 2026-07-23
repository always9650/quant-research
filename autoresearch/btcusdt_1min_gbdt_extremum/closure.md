# closure.md — btcusdt_1min_gbdt_extremum(極值事件進場軸,2026-07-23 結案)

**判定:R-XT01(記錄件,不加冕)+ L-XT01。**
L-TT01 終局軸的用戶指示記名重開(逃逸假說 = 事件編碼 + 幅度過濾
θ=10bps + 多尺度 + 進場語意)——**逃逸部分成立**:三個 cell 通過
A/B 硬化與一次性 test 驗證;nowcast 半(DEF3/DEF1×30)死於折廣度。
design FROZEN 1252ee6;新 fits 24(貼 cap);bit-identical 錨全過
(stat 三跑逐位、s1t 12 重生 IC 5e-5、G0 smoke 6/6)。

## 1. 一句話

「現在是不是極值」可學但不可收割(nowcast 洩漏,L-XT01);
「未來 W 內這裡會不會成為極值」的 forecast 半,在 DEF2×240 上
給出 saga 首個**叢集去重、四折全正、test 面、逐折勝 vol-matched
null p99** 的進場訊號(med net@mk2 h60 [+8.36, +8.00, +9.77,
+8.78]),但 taker 下僅 +0.57 = maker 依賴,且與 R-TH01 方向
score 相關 0.22–0.65 = 部分重疊非獨立 alpha。

## 2. R-XT01 內容(記錄件)

- **載體**:v3-94 + HGB C00(凍結)+ 3-class {min,max,0} 標籤;
  τ 選點 = R-TH01 min-τ 容量優先規則(inner-val held-out);
  τ literal 見 `results_s1_tau.tsv`(DEF2×240 四折 [0.02, 0.01,
  0.18, 0.10])。
- **test 讀數(一次性,med-based)**:DEF2×240 comb +8.57@mk2
  (null p99 −0.43)/+0.57@tk10;DEF2×30 +8.74/+0.74(3 折);
  DEF1×240 h60 +4.84(f2 折層未過)、**hW240 +13.04@mk2、
  +5.04@tk10 皆勝 null** = 唯一 taker-robust cell。
- **與 R-TH01 關係**:方向重疊 corr 0.2–0.7;R-TH01 去重會計
  2/4 折正(mean)vs 本案 4/4 正(med)——會計不同幣別,直接
  比較與正交化屬後續;兩者共享 L2 計價縫隙問題。

## 3. L-XT01(lesson)

1. **nowcast 洩漏**:置中窗/zigzag 極值標籤一半由過去腿決定,
   IC 高(0.25–0.57)但頂部特徵全為過去腿——「事件偵測型標籤的
   統計 GT 必附 G0d 特徵歸因檢查」,否則高 IC 是 nowcast 假 GO。
2. **min-τ 掃描不可以 n_clu 作 break**(駝峰型:τ=0 全選 = 單一
   巨型叢集);「選點無解」讀數必先排除掃描構造 artifact。
3. **選點面 med ≈ 門檻值 = 停止規則機械產物**(L-XD01 現場版);
   任何 min-τ 讀數必配 A/B(或等價 held-out)硬化後才可進 test。

## 4. 誠實邊界(節錄;全文見 report §4)

test 消耗 = 預註冊 3 問題單次 med 讀取(Q1/mean 未讀);
S1b 規則在 S1 選點面數字之後釘死(收緊方向、B 面事前未讀,記名);
方向正交化未做;maker 依賴(除 DEF1×240 hW);DEF2×1440 容量淘汰、
DEF1×1440 GREY、DEF3/DEF1×30 折廣度 FAIL。

## 4b. 正交化輪增補(2026-07-23,design_ortho 0212203,選項 a 已執行)

**R-XT01 重定位(預註冊降級條款觸發於 ranking 層)**:RESID
(rank 正交化非方向成分)全死(comb −0.6~−3.8)+ TH_capmatch
(純方向等容量)全面 ≥ XT → **XT 非獨立資訊軸,edge 完全由方向
成分中介**;但 XT\TH med +4.3~+12.4 > null p95/p99 = 部署
R-TH01 點外的收割是真的——性質為**容量非資訊**(R-TH01 min-τ
點切太深)。R-XT01 的存留價值 = **方向訊號唯一 test-verified
的高容量操作點(叢集去重 med 4/4 折正)**。副產品:方向軸等
容量 inner-val 讀數 +12.6~+18.9 優於 R-TH01 部署點(未 test
驗證,升級需新 test 消耗 = 新決策)。詳見 report §6。

## 4c. 記名補充輪增補(2026-07-23,design_supp 04f611d,選項 c 已執行)

- **R-DC01 立案(記錄件)**:方向軸高容量操作點 τ_dir^cap
  [0.618, 0.534, 0.646, 0.627],test comb med@mk2 **+7.44** >
  vm p99 +0.91(per-fold [+17.28, +8.98, +5.90, +4.55];f2 未過
  自身 null;tk10 comb −0.56 = maker 依賴)。
- **C1 補齊(錨 12/12)揭露肥左尾**:Q1 −11~−72;DEF2×240 h60
  mean per-fold [+0.86, −1.07, +7.66, +4.19]——**med 穩健、mean
  薄、2/4 折貼零/負**;尾部管理或 L2 計價改善為部署前置。
- test 消耗:C2 單次讀取(τ_dir^cap 點 ±0.01 鄰點);C1 為 s1t
  同批 entries 的深化統計(零新選擇)。

## 5. 下一步(不自動執行,列選項)

- (a) ~~**R-XT01 × R-TH01 正交化輪**~~(**已執行**,見 §4b:
  非獨立軸,重定位為方向訊號操作點);
- (b) **L2 執行裁決案**(既列前進項):現有兩個客戶(R-TH01 +
  R-XT01),maker 依賴與計價縫隙一併裁決;
- (c) 記名補充輪:test Q1/mean 補齊(gate 禁用)、
  DEF1×240 hW taker-robust cell 的深化讀數;
- (d) RL/部署:**不立案**——R-XT01 為監督訊號記錄件,RL 三度
  NoGo 閉環(L-XO01)不因此重開;若未來要開 gated 環境,先過
  (a)(b)。

## 6. 檔案

design.md / results_g0*.tsv / results_s1_{stat,tau,econ,taufrontier}.tsv
/ results_s1b.tsv / results_s1t{,_corr}.tsv /
reports/extremum_report.md / research_tree.md;
commits:design 1252ee6 → code 762b09e/eefd58c/244b9e5/3f4c377/66295a1
→ results 0a92935/369f367 → docs(本 commit)。
