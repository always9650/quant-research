# TWD-PTF-001 — 提議的 lesson（草案，由 ResearchReviewer 裁、Librarian 歸檔）

本檔**不直接寫入** `autoresearch/lessons.yaml`——那是 Librarian 的檔。以下為建議條目與建議的既有條目補註。

## 新增

```yaml
- id: L-BSZ01
  campaign: TWD-PTF-001
  legacy_dir: tw_breadth_sizing
  universe: tw_daily
  family: portfolio
  claim: "橫斷面 breadth 當 sizing 分母（弱市加碼、強市減碼，連續 tilt w=1+λ(1−2u)）在 H=20 動能尾部沒有擇時內容：主面 ΔSharpe +0.22 但落在環狀位移 null 的 p≈0.25（20 個 offset 有 5 個更好），對照面只剩 +0.03。K2 未觸發——加碼腿的 Q1／maxDD／水下期三項皆改善，故符號方向確比 L-TSM05 的棄權好，但 signed breadth 兩個符號都不帶擇時"
  verdict: Converge
  class: unclassified
  instruments: [autoresearch/tw_breadth_sizing/tools/s2_breadth_sizing.py]
  cost_assumptions: {universe: tw_daily, tier_bps: 58.5, slippage: "0.5*rspc per leg", accounting: "sticky + capital-neutral"}
  platform_version: "1.5.0 (d8d8a33)"
  code_hash: 4b952b4
  invalidated_by: null
  flips_if: "在未花過的 forward 面上，exposure-neutral tilt 的 ΔSharpe 超過環狀位移 null 的 p95"
  date: 2026-10-01

- id: L-BSZ02
  campaign: TWD-PTF-001
  legacy_dir: tw_breadth_sizing
  universe: tw_daily
  family: portfolio
  claim: "方法論：以單一評估面量到的「近單調」分位形狀，在放寬面後可能是 U 型——L-TSM06 的 mom60×breadth 單調遞減只在 inner-val（最低分位 85.7% 集中於 2021–22）成立，全 DEV 面為 U 型且 mom20 的 Spearman 翻正（−0.118 → +0.021）。分位形狀要立案，必須先讓該分位本身過 K1 式的樣本／年度集中度檢查"
  verdict: Converge
  class: unclassified
  instruments: [autoresearch/tw_breadth_sizing/tools/s1_k1_feasibility.py]
  cost_assumptions: {}
  platform_version: "1.5.0 (d8d8a33)"
  code_hash: 4b952b4
  invalidated_by: null
  flips_if: null
  date: 2026-10-01
```

## 建議補註既有條目

**L-TSM06**：claim 建議加面別限定。現行文字把 inner-val 面的形狀寫成載體的本質：

> 現行：「動能尾部的進場日報酬對市場強度負相關（Spearman −0.10~−0.22，四組合同號；mom60×breadth 近單調
> Q1 +735 → Q5 −63 bps）→ 載體本質 =「市場普遍走弱時買相對強勢股」」

> 建議改為：「**在 inner-val 面上**，動能尾部的進場日報酬對市場強度負相關（⋯⋯）。**此形狀為該面限定**：
> 全 DEV 面（1184 日）為 U 型，mom20 的 Spearman 翻正為 +0.021，且 inner-val 的最低 breadth 分位
> 85.7% 集中在 2021–2022 兩年（TWD-PTF-001 重測，錨點數字逐位重現）」

**不建議撤銷 L-TSM06**——它在它的面上逐位重現（Q1 +735 / Q5 −63 / Spearman −0.221），是外推範圍的問題，不是數字的問題。
