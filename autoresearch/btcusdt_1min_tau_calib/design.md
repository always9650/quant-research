# btcusdt_1min_tau_calib — design

**狀態:FROZEN 2026-07-27。凍結後不可事後改;heldout 面已於 label_redesign
Phase 0 消費完畢,本 campaign 的選擇已經做完,只剩驗證。**

監督 probe saga 收尾件:isotonic 校準 τ 選點三面驗證。
開題唯一合法性來源 = `btcusdt_1min_label_redesign/closure.md` 誠實邊界第三條:
「Phase 0 的『單一校準門檻四折全正』是 heldout 面讀數,未經 test 驗證;
若要立案『isotonic 校準 τ 選點』需新 campaign 走完整三面協定。」

**L-LR01 邊界聲明**:L-LR01 關閉的是進場母體重定義(TB/CUSUM/uniqueness/
hysteresis)。本 campaign 不改標籤、不改母體、不改模型——只改 τ 選點規則
(per-fold heldout 選 τ* → 單一校準門檻 π̄),屬選點層,不違反 L-LR01。

---

## 0. 核心假說

R-TH01 的 τ* 折間離散(spread 0.220)有 56% 是校準刻度假象(π* 座標下
f1–f3 spread 僅 0.031);改用單一校準門檻 π̄ = 0.5107(median π*),選點
規則從「每折一個自由度」降為「零自由度」,理論上更不易過擬合,且容量
重分配 10×(f0 n_live 342→10403 級)。問題:test 面站得住嗎?

---

## 1. 凍結載體(逐字沿用,零新 fit)

- **預測來源**:`autoresearch/btcusdt_1min_gbdt_topq/preds/v3_C00_h60_f{0..3}.npz`
  — `p/r/pos`(test 面,full-TRAIN fits)、`p_tr/r_tr/pos_tr`(insample 臂)、
  `p_iv/r_iv/pos_iv`(heldout 面)。各面 115,000 rows(f3 test n_total 114,942)。
- **fold 幾何 / HGB C00 / 3C h60 標籤(c=10bps)/ TAU_GRID 12 點**:
  同 label_redesign design.md §1 凍結值,不重訓、不重述。
- **座標機制**:score/sgn/p_side 逐字 `gbdt_execdom_probe.coord_streams`;
  live = (p_side ≥ τ) ∧ (sgn ≠ 0)。
- **P_GRID**:round-10 87 點 literal(0.340–0.770,步距 0.005);
  iso_inverse(π) = min{p ∈ P_GRID: iso(p) ≥ π}(labelcalib 逐字)。
- **會計**:叢集去重進場 + h60 Close 固定出場;`battery_coord`(execdom
  凍結體)產 bar 面(net@mk2/tk10)與 clu 面(net_clu@mk2;net_clu@tk10 =
  net_clu@mk2 − 8);MIN_CLU = 50 容量地板(n_clu < 50 → net_clu = NaN)。
- **isotonic**:`gbdt_labelcalib_probe.fit_iso` 逐字(heldout 面 live 母體,
  y = 1[3C₁₀ᵦₚₛ(r_iv) == side]);僅於 heldout 面 fit,零部署層 fit。
- **引擎**:新探針 `tools/feature_diagnostics/gbdt_taucalib_probe.py`
  僅 import 復用 g3/x10/th/labelcalib 鏈,不複製數學。

## 2. 零選擇自由度預註冊(champion 命名)

**π̄ 定義(逐字凍結)**:π̄ = median of iso_f(τ*_f),isotonic 於各折
heldout 面 fit(y = 1[3C(r_iv)==side]),τ* = R-TH01 literal
[0.700, 0.480, 0.620, 0.600] → **π̄ = 0.5107**(全精度 median,印出 0.5107)。

**禁止任何 π̄ 網格/重調**。heldout 面在 Phase 0 已消費完畢;若 test 敗,
不准回頭換 π̄(判定樹 a 敗 → NoGo 終局)。

**具名冠軍:`calib_pi0.5107`**(單一具名點),per-fold 實現門檻
τ_f(π̄) = iso_inverse(iso_f, π̄),Phase 0 已定案 = **[0.605, 0.475, 0.645, 0.645]**。
test 面單讀一次。

**鄰點 δ 凍結**:δ_π = 0.005(P_GRID 一格)。鄰點 = π̄ ± δ_π,per-fold 經
iso_inverse 映為 τ_f(π̄±δ) 後讀 test;若某折 τ_f(π̄±δ) == τ_f(π̄),該折
鄰點讀數即等於星點(合法,計入)。τ 空間 ±0.005 鄰點另作描述性記錄,不進 gate。

## 3. 三面協定

| face | 狀態 | 角色 |
|---|---|---|
| heldout(p_iv) | **已消費**(Phase 0) | iso fit 來源 + smoke 錨;不再產生任何選擇 |
| insample(p_tr) | 偏置臂 | τ(π̄) 同框讀,量化 Δ(insample − heldout / − test) |
| test(p) | **單讀** | 冠軍 battery + 鄰點,僅此 |

## 4. smoke 錨(bit-identical,失敗即停,全過才准碰 test 面)

1. **S1**:pos_iv==pos_tr、r_iv==r_tr 4/4 bit-identical(labelcalib A1 重跑)。
2. **S2**:重導出 π* 4/4 string-identical(g3._f)於 Phase 0 TSV literal
   [+0.5902, +0.5253, +0.4942, +0.4962];π̄ string = +0.5107。
3. **S3**:τ_f(π̄) string-identical [0.605, 0.475, 0.645, 0.645];heldout 面
   bar 會計 net@mk2 重現 [+5.59, +11.38, +19.42, +32.73](string)且 n_live
   [10403, 28246, 454, 866](精確)。
4. **S4**:heldout battery 12τ×4 折 vs 第十一輪 `results_frontier.tsv`
   48 行 string-identical(labelcalib A2 重跑;會計路徑未漂移之證)。
5. **S5**:isotonic 決定性 + 單調玩具(labelcalib A4 重跑)。

## 5. test 面消費清單(明文,僅此三項)

1. 冠軍 `calib_pi0.5107`:per-fold τ_f(π̄) 之 test battery(bar + clu 全欄)。
2. π̄ ± δ_π 鄰點之 test battery(§2;τ 空間鄰點描述性同批輸出)。
3. insample 臂:同 τ_f(π̄) 於 p_tr 流之 battery(偏置量化,不進 gate)。

R1-b tape 僅在 R1-a + R1-a′ 全過時才消費(l2_exec_pilot 逐字);否則零接觸。

## 6. 預註冊判準 R1(凍結後不可事後改)

**R1-a bar+clu 會計健全(test 面,仿 label_redesign design §7 R1-a)**:
① net_clu@mk2 Q1₄ > 0(np.quantile linear;NaN 折使 ③ 先 fail);
② net_clu@tk10 med₄ > 0;
③ 4/4 折 n_clu ≥ 50;
④ π̄ ± δ_π 鄰點 med₄(net_clu@mk2)與星點同號(n_clu<50 折不入鄰點 med;
   鄰點有效折 ≥ 2)。

**R1-a′ 對照優勢(立案必要條件)**:
net_clu@mk2 med₄(冠軍, test) ≥ **+0.795**(R-TH01 τ* 點 test clu literal
[+24.72, −1.45, −1.97, +3.04] 之 med₄)。
描述性對照(不進 gate):bar 面 net@mk2 med₄ vs **+10.43**(R-TH01 bar
[+30.62, −1.29, +14.39, +6.47]);tk10 med₄ vs +2.43;n vs [342, 29871, 523, 2510]。
特別回答:(i) f1(τ(π̄)=0.475 ≈ τ* 0.480)是否仍為負;(ii) f0 容量 30×
(342→~10k 級)後 edge 是否稀釋至死。

**R1-b tape 打敗 R-DC01(僅 a + a′ 全過才消費;R-L201 會計逐字)**:
① med₄(chain_med) > +7.481;② med₄(chain_mean) > +2.651;
③ chain_mean 4/4 折 > 0;④ 4/4 折 n_ev ≥ 100。

**判定樹(預註冊)**:
- R1-a 敗 → **NoGo(L-TC01)**:選點層(第五面)亦關,R-DC01 維持唯一存活;
  不准回頭換 π̄。
- R1-a 過、R1-a′ 敗 → **GREY**:校準選點可行但無對照優勢,不立案,
  R-TH01/R-DC01 不動。
- R1-a + a′ 過、R1-b 敗 → **GREY**(tape 打不過現任)。
- 全過 → **立案 R-TC01**(校準 τ 選點記錄件;仍不加冕、不可交易宣稱)。

## 7. 預算與紀律

- **HGB fits:0**(純 npz 消費);計算預算僅 isotonic 重導出 + battery 會計。
- 探針於 worktree 開發;sequential;commit 分層:design(FROZEN)→ code →
  results(TSV+report)→ docs(closure + baseline 一行 + research_tree + memory)。
- 產出:`autoresearch/btcusdt_1min_tau_calib/{design.md, research_tree.md,
  results_test.tsv, results_insample.tsv, reports/test_read.md, closure.md}`。

## 8. 已知風險(誠實預告)

1. **f1 大概率仍負**:τ(π̄)=0.475 與 τ* 0.480 幾乎同點,R-TH01 f1 test 已負
   (−1.29 bar / −1.45 clu);單門檻不修 regime 差(R-TH01 lesson 1),
   f1 拖累 Q1₄ 的機率高。
2. **f0 edge 攤薄**:heldout net 從 +30 級(τ* 點 +13.06@1028)掉到
   +5.59@10403;test 面可能貼 0 或翻負。
3. **net_clu@tk10 med₄ > 0 是高門檻**(= clu mk2 med₄ > +8);R-TH01 τ* 點
   自身僅 +0.795——R1-a② 敗即 NoGo,如實記錄不放寬。
4. 若 NoGo:結論寫法 =「監督鏈第五面(選點層)亦關,R-DC01 維持唯一存活」;
   saga 總表補一行;前進選項回到新模態(oracle-MI gate ~0.3)。
