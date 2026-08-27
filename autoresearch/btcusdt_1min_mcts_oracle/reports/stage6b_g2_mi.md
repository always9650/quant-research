# Stage 6b — G2：MI probe＋等量配對＋好/壞觸發配對鑑別報告

**執行：2026-08-26 ｜ spec：[PROMPT_stage6b.md](../PROMPT_stage6b.md) §5
（預註冊 27c660b；臂集規則預註冊、G1→G2 無中途裁決、G2 無臂級 kill）。
臂集＝14 代表臂（16 cells − 2 demo d1W60 空 cell）＋κ-sweep 2；smoke
（stride 20）316s 先行全過，全量 9,423s（≈2.6h）。dev < 2022-01-01。**

**一句話總結：6b 標籤層的統計面四象限收齊——(a) 進場可定位性成立
（donch/zz 8/8 代表臂交集 hit 超 null 4/4 folds，3–10×）；(b) 教材標籤不可
重建（全臂 mi_nat ≈ 0~−0.2，donch base 的 0.347 被未來驗證濾波完全稀釋）；
(c) **好/壞觸發於進場點不可分（12/14 臂，AUC 0.50–0.59）**——κ×R 尺度自由
設計拿掉 vol-regime 捷徑後，G2' Part C 的可分性（0.69–0.80）消失＝「教 0
統計基礎」的載體確認為 vol-regime 而非壞觸發預知，**G3 通道 B（否決壞觸發）
的可學性前提不成立**；(d) 經濟基準（ATR 閘可執行變體）18/18 全負。
P-S6b-5 雙臂對照完全反向（donch 不可分、engulf 反而可分）。**

---

## 1. Part A — MI probe（[stage6b_g2_mi.tsv](stage6b_g2_mi.tsv)，56 列）

valid 逐 fold 中位摘要（教材語意三類，active-0→0）：

| 臂（n3_c40 代表） | mi_nat med | AUC(+1) | hit vs null p95 | folds hit>null | flat |
|---|---|---|---|---|---|
| donch_he_d15W300 | −0.072 | 0.909 | **0.196 > 0.050** | **4/4** | 0.905 |
| donch_he_d1W60 | −0.009 | 0.955 | **0.082 > 0.008** | **4/4** | 0.983 |
| donch_mfe_d15W300 | −0.088 | 0.897 | **0.241 > 0.076** | **4/4** | 0.914 |
| donch_mfe_d1W60 | +0.010 | 0.952 | **0.055 > 0.009** | **4/4** | 0.982 |
| zz he/mfe ×2ΔW（4 臂） | −0.089~−0.006 | 0.90–0.93 | 0.054–0.215 全超 null | **4/4 ×4** | 0.91–0.99 |
| engulf 4 臂 | −0.208~−0.026 | 0.75–0.84 | 0.000–0.056 ≤ null | 0–1/4 | 0.93–0.99 |
| demo_he_d15W300 | +0.007 | 0.683 | 0.116 < 0.170 | 0/4 | 0.290 |
| demo_mfe_d15W300 | −0.014 | 0.635 | 0.162 < 0.217 | 0/4 | 0.119 |

- **(a) 進場可定位性以「交集 hit」面成立**：donch/zz 全部 8 個代表臂 hit
  超自身 circular-shift null 於 4/4 folds（3–10×）——觸發位置可由 obs 重建
  （nowcast 狀態族），與 demo 錨（hit<null 0/4，S5 連續性）及 engulf
  （hit≈0，obs 缺口）三向分裂。
- **(b) 教材標籤不可重建**：全 14 臂 mi_nat ≈ 0 至 −0.21——同 entry 的 S6
  base donch_N20 讀 +0.347，改為未來驗證教材標籤後歸零＝**±1/0 的分派
  （R≥B＋κ 濾波）是未來資訊，把「obs 確定函數」的可重建性完全稀釋**。
  「找得到觸發」≠「找得到標籤」。
- 讀數紀律（L-S6-02 照用）：mi_bal 深負（−0.02~−6.2）＝稀有類校準崩壞非
  負資訊；circular-roll null p95 中位全負＝超 null 恆真、量級比較才有意義；
  capture 全負（pred_net 全負）＝G2 無經濟宣稱、G3 引用須絕對 net 重述。

## 2. Part B — 等量下採樣配對（[stage6b_g2_pairtest.tsv](stage6b_g2_pairtest.tsv)，88 對）

Δmi_nat = 6b臂 − ref（逐 fold；主對照 s5_he_W300_n3、次對照 s5_he_W60_n3
掛 d1W60 臂、κ-sweep 對 c40）：

| 配對 | Δ med | folds Δ>0 | | 配對 | Δ med | folds Δ>0 |
|---|---|---|---|---|---|---|
| donch_mfe_d1W60 vs W300 | **+0.302** | 3/4 | | engulf he/mfe ×2ΔW | −0.65~−0.22 | 0–1/4 |
| donch_he_d1W60 vs W300 | +0.038 | 2/4 | | zz 4 臂 | −0.42~−0.06 | 1–2/4 |
| donch he/mfe d15W300 | −0.07~−0.01 | 1–2/4 | | demo_he_d15W300 | **+0.121** | 3/4 |
| donch d1W60 vs W60 次對照 | +0.02~+0.05 | 2–3/4 | | demo_mfe_d15W300 | +0.011 | 2/4 |
| κ-sweep c30/c50 vs c40 | −0.003/+0.002 | 0/4、3/4 | | | | |

- **可定位性優勢（G2' donch Δ+0.32 4/4）不轉移到教材標籤**：唯一殘存＝
  donch_mfe_d1W60（+0.30 med、3/4）；zz 全負中位、donch 其餘格點 ≤2/4。
  等量控制下 6b 教材標籤與 S5 純未來定義標籤大體同層。
- 儀器警示：小樣本下採樣使 MI_LB 被校準崩壞主導（F3 深負 −0.4~−3.8、F4
  轉正的 fold 間擺動），Δ 讀數噪音大——結論以「無穩定正 Δ」為限，不作
  更強推論。
- **κ-sweep Δ ≈ 0**（±0.005）：κ 格點在 MI 面不可區分（標籤重疊度高）。

## 3. Part C — 好/壞觸發配對鑑別（[stage6b_g2_pairdisc.tsv](stage6b_g2_pairdisc.tsv)，56 列）

樣本＝好觸發（±1）vs 壞觸發（active-0）於**進場格**（決策點）v5 特徵＋
方向欄；null = label-shuffled 20 draws p95；裁決規則（S6 §4 凍結）＝
AUC > null p95 於 ≥3/4 folds → 可分。

| 臂 | separable folds | AUC med | 裁定 |
|---|---|---|---|
| **12/14 臂**（donch ×4、zz ×4、engulf ×3、demo_mfe） | 0–2/4 | 0.50–0.56 | **不可分** |
| demo_he_d15W300 | 4/4 | 0.574 | 可分（弱） |
| engulf_he_d1W60 | 3/4 | 0.593 | 可分（弱） |

**本輪核心讀數：G2'（S6）Part C 的可分性 AUC 0.69–0.80 在 6b 消失。**
機制解讀：S6 的濾波判準是 κ·B **絕對逆行容忍**（6.3–21bp）——低 vol 段
天然易過濾、分類器可從 vol nowcast 判別（G2' 已預先揭露此 caveat）；6b 的
κ×R 是**尺度自由比率**（賺賠比），把 vol 捷徑拿掉後好/壞觸發在進場點
落回 null。**等於意外執行了 G2' caveat 的對照實驗：「教 0 有統計基礎」的
載體確認為 vol-regime，非壞觸發預知。** G3 通道 B（RL 學否決壞觸發）要求
的正是進場點可分性——**此前提於 obs 統計層不成立**。

兩個弱可分例外不改結論：demo_he（AUC 0.574，樣本最大、可分性或載於 S5
錨的段長/密度結構）與 engulf_he_d1W60（0.593，3/4 貼線）均遠低於 G2' 水位。

## 4. P-S6b 裁定彙總（G0/G1 部分見 stage6b_g0g1.md §5）

| 預測 | 裁定 |
|---|---|
| P-S6b-3（donch/zz 教材 MI ∈ (0.065, 0.35)；engulf 深負；demo ≈ S5 水位） | **主張反預測**：donch/zz 教材臂 mi_nat ≈ 0~−0.09——未來驗證濾波不是「稀釋到中間」而是**歸零**；可定位性移到 hit 面（8/8 臂 4/4 超 null）。engulf 深負 ✓、demo ≈ S5 水位 ✓ |
| P-S6b-4（donch/zz Δ>0 ≥3/4；engulf/demo Δ≤0） | **大體反預測**：僅 donch_mfe_d1W60 兌現（+0.30、3/4）；zz 全負中位；demo_he Δ+0.12（3/4）反向超出。engulf Δ≤0 ✓ |
| P-S6b-5（Part C donch 可分、engulf 不可分；κ 越鬆越弱） | **雙臂對照完全反向**：donch 1–2/4 不可分、engulf_he_d1W60 3/4 可分（弱）。κ 子項未測（Part C 僅跑 c40 代表臂，預註冊臂集規則所限）。反向的機制解讀見 §3——預測的底層假設「G2' 可分性=觸發可重建性的函數」錯誤，實際載體是 vol-regime |

## 5. 機制終局（與 G0/G1 合併）

Stage 6b 把 G3 通道 B 升級為標籤層構造的賭注，在統計層四象限收齊：

1. **進場可定位**：donch/zz 觸發位置 obs 可重建（hit 3–10× null）——
   6b 設計的「可觀測進場」面成立。
2. **標籤不可重建**：好/壞分派（未來驗證）使教材標籤 MI 歸零——
   L-S6-02「oracle-MI gate 裁決力限『標籤攜帶未來資訊』假說」的正向確認：
   6b 教材標籤確實攜帶未來資訊，也確實立即變得找不到。
3. **否決不可學**：好/壞觸發於進場點不可分（尺度自由 κ×R 移除 vol 捷徑
   後）——通道 B 的教學前提死於 obs 統計層；G2' 的「可積極教 0」讀數
   歸因修正為 vol-regime 載體。
4. **經濟基準負**：可執行 ATR 閘變體 18/18 全負且閘不 binding；教材臂
   淨值為構造保證、非經濟宣稱。

與根因 A 的關係：本 stage 將「找得到但不值錢 vs 值錢但找不到」雙面圖再
細分——**「找得到的是觸發時點，找不到的是觸發品質」**。方向/品質資訊
（哪個觸發會贏）仍鎖在未來，obs 只攜帶「這裡有個觸發」。

## 6. ⛔ STOP（依 spec §0/§5；G3 判準凍結未啟動）

G2 報告落盤即停。G3 桌面事實（僅列狀態不啟動、不建議）：
- G3 判準＝S6 spec §4 凍結原文（capture>1 嚴格版＋A/B 歸因＋教 0 vs 遮罩
  消融＋position 消融＋L-S2-04 三件套）。
- 本輪離線量尺：通道 A（提前）有正空間（donch/zz he 36/36 臂 r_m4>1，
  G0/G1 報告 §4）；通道 B（否決）統計前提不成立（本報告 §3）；
  capture 分母（規則 replay）為負。
- κ 擴充波未觸發；demo d1W60 cell 因密度上限無教材臂。

## 7. 資產

- 工具：tools/mcts_oracle/s6b_g2_mi_probe.py（Part A/B/C；--smoke stride 20）。
- 報表：stage6b_g2_mi.tsv（56）／stage6b_g2_pairtest.tsv（88）／
  stage6b_g2_pairdisc.tsv（56）／stage6b_g2_arms.json。
- 執行成本：smoke 316s；全量 9,423s（Part C→A→B，單進程離線）。
- 附註：TSV `verdict` 欄含字串 "null"——pandas 讀取須
  `keep_default_na=False`（否則誤讀 NaN）。

## 8. Addendum — demo d1W60 特許補跑（2026-08-27，用戶裁決；非預註冊 gate 內）

**Provenance**：用戶特許 18 個 demo d1W60 臂跳過 K-6b-D 密度上限（>1200 kill
維持在 verdicts.tsv 不回改；survivors.json 保持預註冊 123 臂原檔）。依 spec §5
cell 規則補選 2 代表臂 `s6b_demo_{he,mfe}_d1W60_n3_c40` 補跑 Part A/B/C，
新列併入三個 TSV（64／104／64）；臂集記於 arms.json
`supplement_exempt_20260827`。smoke 181s／全量 3,576s。

| 讀數 | demo_he_d1W60_n3_c40 | demo_mfe_d1W60_n3_c40 |
|---|---|---|
| A：mi_nat med／hit>null | +0.048／1/4 | +0.067／0/4 |
| B：Δ vs W300 主對照／vs W60 次對照 | +0.028 4/4／−0.023 1/4 | +0.045 4/4／+0.007 2/4 |
| C：AUC med／separable | 0.573／4/4 | **0.653／4/4** |

- **G2 結論全部不變**：Part A ≈ S5 水位、hit≤null（demo 錨不可定位，S5 連續
  性，與 d15W300 demo 臂同型）；Part B 對主對照的小正 Δ 在同座標次對照下歸零
  ＝ΔW 座標效應非 6b 構造增益（次對照設計兌現其用途）。
- **Part C 兩臂皆 4/4 可分**（he 0.573 與 d15W300 he 0.5736 幾乎同值；mfe
  0.653＝6b Part C 最高，仍低於 G2' 0.69–0.80）——強化「demo 錨可分性載於
  S5 錨段結構（mfe bad 以 ③短段為主）非觸發品質預知」解讀。**紀律註記**：
  demo 臂進場為 future-defined，G3 通道 B「否決可觀測觸發」命題不適用於
  demo 臂；此讀數不構成通道 B 復活。規則臂（donch/zz 8/8 不可分）結論不變。
