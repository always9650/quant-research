# Round 9 Phase 2 報告 — 經濟判準選擇軸首測(GT-T)

**日期**:2026-07-20|**選擇判準**:inner net(top-5%@maker2) 4 折
median(部署誠實 inner-train 尾段門檻)|**搜索面**:H01–H30 + S31–S36
原文沿用,0 新採樣|**紅線**:junk-139 完整對稱協定先行

## 1. 執行摘要

**GT-T 0/4 FAIL → 判定樹落「Record + NoGo(選擇軸)」**:maker 執行域
可行性維持 Phase 1 的 C00 立案,經濟判準調參零加值。tail-selection
curse 首刻度完成:junk 零資訊臂在新判準下製造 **inner +3.86 bps /
test +1.36 bps** 表面增益(對照 L-HP02 score_ic 帶 +0.0045/+0.0020
——tail 統計量帶以 bps 計、相對訊號尺度寬一個量級)。

## 2. 選擇端(inner)

| 臂 | winner | inner net5 med | C00 med | Δ | f0-vs-f123 rank ρ |
|---|---|---|---|---|---|
| junk | H15 | +12.23 | +8.37 | **+3.86** | +0.467 |
| v5 | H02 | +11.46 | +4.65 | **+6.80** | **−0.120** |

- **盲區讀數**:fold-0 net5 vs score_ic 排序 Spearman——junk
  **+0.003**(零資訊下兩判準完全脫鉤=尾部判準此時是純抽籤)、v5
  **+0.457**(真訊號下中度耦合、盲區真實存在)。
- v5 winner H02 = depth8/108 葉/lr 0.29/l2 4.6(重而激進,score_ic
  排序後段班 sic_med +0.0795 < C00 +0.0883)——經濟判準確實選進
  score_ic 盲區,但見 §4 機制。
- v5 top-8 排序穩定性 **−0.120**(fold-0 MTF 死區 caveat 全開;S36
  ——Phase 1 記錄件中尾部最強的 config——fold-0 未晉級,其強度在
  f1–f3)。

## 3. Test 面(GT-T,h60 net@top5%maker2)

| 條件 | 數字 | 裁決 |
|---|---|---|
| T1 winner med > C00 且 tuned-gain > junk 帶 | +1.64 < +3.02;Δ −1.38 < junk +1.36 | **FAIL(雙重)** |
| T2 per-fold Δ Q1 > 0 | −3.08 / +6.66 / −4.96 / +0.33,Q1=−3.55 | **FAIL** |
| T3 taker10 同號 | Δmed −1.37 | **FAIL** |
| T4 h30 transfer | Δmed −2.23 | **FAIL** |

inner→test 收縮:v5 +6.80 → **−1.38**(收縮 −8.2 bps,幅度≈inner
增益的 120%);junk +3.86 → +1.36(收縮 −2.5)。v5 的表面增益連
junk 零資訊帶都進不去 = L-HP02 條件 4 模式在經濟判準下逐字重演。

## 4. 機制:inner 增益的來源是門檻賭博

H02 的部署誠實門檻 τ₅% ≈ **0.85–0.87**(C00 ≈ 0.25–0.38):激進
配置的 in-sample score 分佈極端外擴,train 尾段分位數被推高,test
實際入選數僅 1,184–2,646(名目 5,750 的 21–46%)。inner 選擇獎勵了
「in-sample 過信 → 門檻極端 → inner-val 恰好賭中窄尾」的配置;
test 上窄尾不複現。**tail 判準的選擇噪音不只來自 net 的折間方差,
還來自門檻分位數估計與 score 分佈形狀的交互**——這是 score_ic
(分佈形狀不變量)沒有的額外自由度,junk 帶因此必然更寬。

## 5. 產出物

- `results_p2_inner.tsv`(128 inner fits:雙臂 Stage A 37×2 + Stage B
  27×2)/`results_p2_test.tsv`(24 full fits:H02 8 + H15 8 + junk
  C00 8,junk C00 全 8 cells 對第三輪 literal bit-identical)。
- posctrl(v5 臂最重晉級 config)PASS;全程六度 bit-identical 零事故。
- Phase 2 fits 全程 ~95 min。
