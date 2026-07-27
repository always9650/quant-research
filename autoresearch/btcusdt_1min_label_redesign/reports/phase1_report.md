# Phase 1 報告 — 標籤層進場母體重設計(triple-barrier × CUSUM × uniqueness × hysteresis)

design FROZEN 2026-07-27;工具 `tools/feature_diagnostics/gbdt_labelredesign_probe.py`。
fits 消耗 46/46(Stage A 30 + Stage B 12 + champion 4),與 design §5 預登記一致。

## smoke(4/4 全過)

| 錨 | 結果 |
|---|---|
| raw↔v3 對齊 + H/L 包絡 | OK(close 於載入時逐位 assert) |
| 退化極限(barrier→∞/CUSUM off/uniq off) | fold0 TRAIN 460,000 rows 與凍結 3C h60 標籤 **bit-identical** |
| 手算玩具(TB 5 案例/CUSUM {3,5}/uniqueness 0.7) | OK |
| k=1 會計 vs 第十一輪 heldout literal | t9 模式 4/4 重現 net_clu [+4.13,+6.97,+7.61,+5.31]、n_clu {417,6231,517,1144} |

誠實註記:design 同向叢集語意與 t9 凍結定義(只看 pos 間隔)在 f1 分歧 **+27 clusters**
(相鄰 live bar 符號翻轉 27 處),f0/f2/f3 為 0;campaign 會計用 design 同向語意。

## Stage A(30 config × fold0 inner,30 fits)

排名前四(fold0 heldout net_clu@mk2 @ (τ*, best k)):

| config | k | τ* | net_clu | n_clu |
|---|---|---|---|---|
| tb2x1_cu0_uw0 | 3 | 0.650 | +27.90 | 279 |
| tb1.5x1.5_cu0_uw0 | 2 | 0.700 | +23.11 | 112 |
| tb1.5x1.5_cu0_uw1 | 3 | 0.680 | +21.22 | 123 |
| tb1x1_cu0_uw0 | 3 | 0.650 | +19.18 | 312 |

結構讀數:**top-4 全為 CUSUM OFF 臂**——event 抽樣(訓練/部署同框)只砍容量、
不加 edge;uniqueness 大致中性;不對稱緊 SL(tb2x1)fold0 領先。

## Stage B(top-4 × fold1-3,12 fits)→ 冠軍命名

- Stage A 領先者 tb2x1_cu0_uw0 在 **f2 全 k 選不出 τ**(net/n floor 不同時滿足)→
  被 4/4 有效折規則淘汰。
- **冠軍:tb1.5x1.5_cu0_uw1 k=3**(對稱 1.5σ barrier、全 bar 抽樣、uniqueness on),
  heldout med₄ **+19.17**,τ*=[0.680, 0.480, 0.600, 0.580]。
- 附註:heldout 面 30 config 中 best-k 系統性偏向 k=3——選擇層多重性訊號,
  冠軍 heldout 數字本身不作宣稱(見 design §9-1)。

## Champion test 讀(單一具名消費,4 full-TRAIN fits)

`results_test.tsv`;τ* 單點 + ±一格鄰點 + insample 同框臂:

| fold | face | τ* | n_live | n_clu | net_clu@mk2 | med | Q1 |
|---|---|---|---|---|---|---|---|
| 0 | test | 0.680 | 341 | **38** | NaN(< 50 floor) | — | — |
| 1 | test | 0.480 | 22,432 | 2,125 | **−1.21** | +5.77 | −22.89 |
| 2 | test | 0.600 | 311 | **36** | NaN(< 50 floor) | — | — |
| 3 | test | 0.580 | 2,238 | 237 | +7.85 | +5.90 | −41.45 |
| 1 | insample | 0.480 | 27,316 | 2,417 | **+27.53** | +25.48 | −16.15 |
| 3 | insample | 0.580 | 2,625 | 240 | **+61.09** | +45.46 | +14.51 |

**R1-a 判定(預註冊四條)**:
① Q1₄ > 0:**FAIL**(有效折 Q1 −22.89 / −41.45);
② tk10 med₄ > 0:因 ③ 先毀,med₄ 不可構成;
③ 4/4 折 n_clu ≥ 50:**FAIL**(f0=38、f2=36);
④ 鄰點:f0 lo(0.650)+22.76/n=110、f2 lo −3.34、f1 三點全負——方向不一致。

→ **判定樹分支一:NoGo(heldout→test 泛化破裂),記 L-LR01。**
tape 會計與競爭檢定依判定樹不再消費(0 fetch、0 co-tail);R2–R4 不立案。

## 橋接讀數(零 fit,`results_bridge.tsv`)

冠軍標籤族套用於 R-TH01 heldout 進場叢集(t9 模式 k=1,τ*_TH literal):

| fold | n_clu | SL-first(vs side)= 型態(a)代理 | TP-first(with side) | 0 |
|---|---|---|---|---|
| 0 | 417 | 0.314 | 0.588 | 0.098 |
| 1 | 6,231 | 0.361 | 0.524 | 0.114 |
| 2 | 517 | 0.288 | 0.495 | 0.217 |
| 3 | 1,144 | 0.379 | 0.494 | 0.127 |

**動機的前半被證實、後半被否證**:R-TH01 進場母體確實有 29–38% 屬「方向先錯、
先觸 SL」的型態 (a);但把這群在標籤層殺掉後,「乾淨」母體的選點在 test 面
反而更弱(容量崩 + f1 均值轉負)——(a) 型不是可移除的損耗,它與 (b) 型共享
同一個不可分離的機率質量(呼應 L-3C05:標籤/校準位移不帶新資訊)。

## in-sample 偏置(三面協定再度立功)

insample − test 同框差:f1 +27.53 vs −1.21(Δ≈29bps)、f3 +61.09 vs +7.85
(Δ≈53bps)——與第十一輪偏置刻度(τ 高端 Δ+47~+63)同量級;任何用 in-sample
面選標籤族的流程都會把這個冠軍加冕成 +60bps 級假黃金。
