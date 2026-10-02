# TWD-PTF-001 — 提議的 lesson（草案，由 ResearchReviewer 裁、Librarian 歸檔）

本檔**不直接寫入** `autoresearch/lessons.yaml`——那是 Librarian 的檔。以下為建議條目與建議的既有條目補註。

## 新增

```yaml
- id: L-BSZ01
  campaign: TWD-PTF-001
  legacy_dir: tw_breadth_sizing
  universe: tw_daily
  family: portfolio
  claim: "橫斷面 breadth 當 sizing 分母（弱市加碼、強市減碼，連續 tilt w=1+λ(1−2u)）在 H=20 動能尾部沒有擇時內容：主載體 mom20 的 inner-val ΔSharpe +0.22 落在環狀位移 null 的 p≈0.25（20 個 offset 有 5 個更好），test 對照面只剩 +0.03。K2 未觸發——加碼腿的 Q1 與水下期在兩個面皆改善，故符號方向確比 L-TSM05 的棄權好；但 maxDD 僅 inner-val 改善，test 面隨 λ 單調惡化（mom20 −29.2%→−33.6%、mom60 −27.2%→−31.2%），故此讓步本身為 inner-val 面限定。結論：signed breadth 兩個符號都不帶擇時"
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
  claim: "方法論：分位形狀的 lesson 必須綁定載體與面，否則會被跨載體誤引。L-TSM06 的近單調遞減宣稱的是 mom60，而 mom60 在放寬面上仍成立（dev_wvalid／dev_all 皆 3/4 相鄰差為負、Spearman < 0）；真正衰減的是強度（Q1−Q5 跨度 +798 → +194、Q5 由 −63 翻為 +460、Spearman 落到自述 −0.10…−0.22 band 之外）。姊妹載體 mom20 則在四個面（含 inner-val）全部不具此形狀、寬面 Spearman 翻正（+0.021/+0.052）。另：L-TSM06 所在的 inner-val 面最低分位 140 日、85.7% 集中於 2021–22，若套 K1 式檢查會被擋下——分位形狀要立案，該分位本身須先過樣本／年度集中度檢查"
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

> ⚠ **本節已依 HH-210 finding 1 重寫。** 初稿建議把 L-TSM06 補註成「此形狀為 inner-val 面限定」，
> **那句話依本卡自己的 P-BSZ-02 判準是假的**：L-TSM06 宣稱的載體是 **mom60**，而 mom60 在放寬面上
> 仍然 3/4 相鄰差為負、Spearman < 0 ＝ HIT。初稿把 mom20 的 U 型誤當成 mom60 的反證。
> 若照初稿歸檔，會把一句不成立的話寫進 `lessons.yaml`。

**L-TSM06**：該補註的是**強度與外推範圍**，不是形狀的存廢。實測（TWD-PTF-001 重測，錨點數字逐位重現）：

| L-TSM06 的宣稱（載體＝mom60） | inner-val | dev_wvalid | dev_all | 是否仍成立 |
|---|---|---|---|---|
| 近單調遞減（≥3/4 相鄰差為負、ρ<0） | 3/4, −0.221 | **3/4, −0.082** | **3/4, −0.037** | **成立，不是面限定** |
| Q1−Q5 跨度 | +798 | +364 | **+194** | 強度衰減至約 1/4 |
| Q5 的符號 | −63 | **+421** | **+460** | **翻正** |
| Spearman 落在自述 −0.10…−0.22 band | 是 | **否** | **否** | **band 外** |

> 現行：「動能尾部的進場日報酬對市場強度負相關（Spearman −0.10~−0.22，四組合同號；mom60×breadth 近單調
> Q1 +735 → Q5 −63 bps）→ 載體本質 =「市場普遍走弱時買相對強勢股」」

> 建議改為：「動能尾部的進場日報酬對市場強度負相關（⋯⋯）。**形狀在放寬面後仍成立，但強度為 inner-val 面限定**：
> Q1−Q5 跨度 +798 → +194、Q5 由 −63 翻為 +460、Spearman 落到自述 band 之外。
> 因此『載體本質＝市場普遍走弱時買相對強勢股』屬**過度外推**——它把單面的**幅度**寫成了載體的**本質**。
> **且不可跨載體外推**：姊妹載體 mom20 在四個面（含 inner-val）都不具此形狀，寬面 Spearman 翻正。
> 另：本條所在的 inner-val 面，其最低 breadth 分位僅 140 日且 85.7% 集中在 2021–2022 兩年
> （TWD-PTF-001 重測，錨點數字逐位重現）」

**不建議撤銷 L-TSM06**——它在它的面上逐位重現（Q1 +735 / Q5 −63 / Spearman −0.221），是外推範圍的問題，不是數字的問題。
