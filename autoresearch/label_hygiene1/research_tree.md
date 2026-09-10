# label_hygiene1 研究樹 — 潔淨度（κ）標籤層診斷

繼承：well_cap1 closure（注入軸關閉強化版）＋ ws1 P2（密度洞是格點洞）。
問題：把 well_cap1 closure 裡「κ 濾波 + active-0 把成本曲線上移一個量級」這句**未量測的指名**變成量測。

```
label_hygiene1（Step 1 = 標籤層診斷；零訓練 / 零 RL / 零 frozen 讀取）
├─✓ P0 | 新工具能否逐 bit 重現凍結標籤？ | 56 S5 欄 + 672 教材欄 bitwise、672 列計數零不符、580,085 good 段零構造違反 | Keep → [report](reports/lh1_p0_audit.md)
├─✓ P1a | `good` 是不是「大段」的改寫？ | **不是**：ρ(good,R) 隨 n 由 +0.328 塌到 +0.040、good/bad 的 R 中位比 1.83→1.009；κ 在高 n 是近乎純路徑濾網（KS(MAE) 0.945） → P-LH1-1 推翻 | Refine → [report](reports/lh1_p1_collin.md)
├─✓ P1a′| 「n 高教材乾淨」是分母效應嗎？ | **是，100%**：MAE 中位 12.8→14.4 bp（不改善），容忍帶 18.1→49.9 bp（2.75×）；凍結絕對帶 26 bp 則 good% 72.5%→66.9% **不升反降** | Keep → [report](reports/lh1_p1_collin.md)
├─✓ P1d | active-0 是不是曝險虧損通道的標籤層對應？ | **方向相反**：demo act0/teach 0.28→0.12、span_act0 0.164→0.030；隨 n 暴增的是 flat 背景（0.249→0.723），±1 曝險砍 2.4× → P-LH1-2 推翻（規則源才是 4–27× 形狀） | Refine → [report](reports/lh1_p1_collin.md)
├─✓ P2 | κR → κ′B 換分母能否解耦？ | **解耦成立但幅度隨 n 塌掉**：κ′=0.5207 校準到同密度 940，n=8 Jaccard **0.947**（可動自由度只剩 5%）、MAE p90 40.2→40.1 完全無改善；收益全在低 n（n=2 Jaccard 0.746、MAE p90 27.7→12.2、ρ(good,R) +0.33→−0.08）；代價=幅度耦合換成 vol regime 耦合（r −0.087→−0.120） → P-LH1-3 於 n=8 推翻 | GateFail → [report](reports/lh1_p2_denom.md)
├─✓ P3 | good/bad 有無時段結構？（repo 空白） | **空的**：UTC 端 amp 2.72–3.41 pp < vol-matched 替身中位 4.04–4.62（p95 7.74）→ **0/3 超 N2**、形狀相關 0.40–0.50；DST 錨定因 placebo lag ≠ 0 **無解析力不可採信**（n=4.3k vs ws1 的 64k 窗）→ P-LH1-4 成立、L-S6B-01 於時段軸複現 | GateFail → [report](reports/lh1_p3_session.md)
└─✓ P4 | 4.8× 落差歸因分解 + 是否提請重開一格 | **主因是儀器不是標籤**：n=3 的「−406」是 Best-artifact、n=8 的「−231.16」是 ladder-argmax（**口徑混用**）→ 三個一致口徑無一給出改善、**1.76× 撤回**；內插的兩錨是 W=300 而被內插臂是 W=60；修掉後 median 口徑五臂中四臂共線（CV 0.08）、只有 n=8 臂離群 **2.1×** → **不構成重開格點條件，Step 2 不做** | Saturate → [report](reports/lh1_p4_verdict.md)

**結案**：κ 軸於 6b demo 家族收口（L-LH1-01）；待解釋的 2.1× 離群屬**訓練側**（bc_weight / reward 幾何），非標籤層 → [closure](closure.md)
```
