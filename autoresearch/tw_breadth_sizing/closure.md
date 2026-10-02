# TWD-PTF-001 — 結案

> issue **HH-103**｜parent `TWD-LBL-003`｜repo `4b952b4`｜platform `1.5.0 (d8d8a33)`｜host host-mac-a
> 開 2026-10-01，結 2026-10-01。**裁決 Converge（ResearchReviewer HH-218 三審 Approve，2026-10-02）。**

## 一句話

弱市加碼的**符號方向**確實比 L-TSM05 的弱市棄權好（**Q1 與水下期兩面皆改善**，K2 未觸發；
但 **maxDD 只有 inner-val 改善，test 面隨 λ 單調惡化**），
但 signed breadth **沒有擇時內容**——主面 ΔSharpe +0.22 落在環狀位移 null 的 **p ≈ 0.25**，
對照面只剩 +0.03，而主載體 **mom20 的 P-BSZ-02 在四個面全部未過**——連 L-TSM06 自己的 inner-val 面也沒過，
所以形狀前提從一開始就不存在，不是放寬面才失效。

> **載體分列**：L-TSM06 的分位形狀宣稱是 **mom60**。mom60 的近單調遞減在放寬面上**依然成立**
> （dev_wvalid／dev_all 皆 3/4 且 Spearman < 0）；衰減的是**強度**（Q1−Q5 跨度 +798 → +194、Q5 由 −63 翻成 +460、
> Spearman 落到自述 −0.10…−0.22 band 之外）。U 型與 Spearman 翻正是 **mom20** 的現象。

## 關鍵數字

| | baseline | tilt λ=1 |
|---|---|---|
| Sharpe（mom20 inner-val） | +0.206 | **+0.423**（Δ +0.217） |
| maxDD（inner-val） | −44.2% | −43.9%（改善） |
| **maxDD（test 對照面）** | −29.2% | **−33.6%（隨 λ 單調惡化）** |
| Q1（次低折） | +6.5 | +22.9（兩面皆改善） |
| 平均曝險 | 1.00 | 1.106（exposure-neutral 後 1.04，ΔSharpe +0.190） |
| **N2 環狀位移 null**（mom20） | — | med +0.190 / **p95 +0.726**，**25% 的 offset ≥ tilt** |
| test 對照面 ΔSharpe | — | **+0.03** |

五分位形狀（進場日淨值 bps/trade）。**兩個載體必須分開讀**：

| 載體 / 面 | Q1 | Q2 | Q3 | Q4 | Q5 | Spearman | P-BSZ-02 | 最低分位 top-2-year |
|---|---|---|---|---|---|---|---|---|
| **mom20** inner-val | +285 | +333 | −102 | −159 | +55 | −0.118 | **MISS**（2/4） | 85.7% |
| **mom20** `dev_wvalid`（1184 日） | +457 | +184 | +162 | +290 | +550 | **+0.021** | **MISS**（2/4） | 61.6% |
| **mom60** inner-val（L-TSM06 的面） | +735 | +480 | +90 | −180 | −63 | −0.221 | HIT（3/4） | 85.7% |
| **mom60** `dev_wvalid` | +785 | +327 | +250 | +176 | +421 | −0.082 | **HIT**（3/4） | 61.6% |

主載體 mom20 **四個面全部 MISS**；mom60 僅 test 面 MISS。U 型是 mom20 的現象，不是 L-TSM06 的反證。

## 凍結預測

| id | 命中 |
|---|---|
| P-BSZ-01 ΔSharpe ≥ +0.25 且 maxDD 不惡化 | **未命中**（+0.217，GREY 帶） |
| P-BSZ-02 五分位近單調遞減 | **未命中**（主載體 mom20 **四個面皆 2/4**，含 inner-val） |
| P-BSZ-03 λ 劑量反應 | 命中（3/3，但 null 同步升，不構成證據） |
| P-BSZ-04 L-TSM06 錨點重現 | 命中（Q1 +735 / Q5 −63 / Spearman −0.221，逐位） |
| P-BSZ-05 λ=0 正控制 | 命中（4/4） |

K1 PASS（凍結面 `dev_wvalid` 237 日／61.6%；design 原文的 `dev_all` 為 287 日／52.6%，**兩面皆 PASS**，
收窄已於 `reports/t2_full.md` §3 揭露）／**K2 未觸發**／K3 未觸發。依卡片明文「單調性斷裂 ⇒ 不成立」。

## 後果

- **關掉**「signed breadth 當 sizing 分母」整條軸。棄權方向由 L-TSM05 關，連續 tilt 由本卡關。
- **L-TSM06 補註**：補的是**強度與外推**，**不是**「單調性是 inner-val 面限定」——
  後者依本卡判準為假（mom60 在寬面上仍過 P-BSZ-02）。不撤銷。Librarian 已依 `reports/lessons_proposed.md`
  的建議文字抄錄進 `autoresearch/lessons.yaml`。
- **新 lesson** L-BSZ01（軸的結論）、L-BSZ02（方法論）：裁決核准前 `campaign.yaml` 的 `lessons` 欄暫留空
  （先宣告未登錄的 id 會讓 `build_index.py --check` 這個 repo 全域閘門紅掉）；Librarian 已於 PR #36 回填並重生 `index.md`。
- **不開 forward 卡**：沒有值得花 forward 面的候選。
- **未開的 thread**（in-sample 發現，本卡不宣稱）：mom20 的 U 型暗示有資訊量的可能是 `|breadth − 中位|`（市場分歧度）。
  **經驗地基主要來自 mom20**（mom60 在寬面上仍是遞減帶尾部翹起），開卡動機段須寫明以免繼承載體混淆。
  交 HypothesisLead 評估；若開卡，依 L-TWX09 只能在 forward 面測。

## 共用程式

`tools/`、`modules/` **一行未改**，`PLATFORM_VERSION` 未 bump（結論是「不動讀數」）。
本 campaign 的三支腳本留在 `autoresearch/tw_breadth_sizing/tools/`，未晉升。

## 連結

`design.md`（凍結於 `7ecac97`，早於第一筆結果）｜`research_tree.md`｜`reports/t1_brief.md`｜
`reports/t2_full.md`｜`reports/lessons_proposed.md`｜`t0/BSZ-A.yaml`、`t0/BSZ-1.yaml`｜`reports/fig/`（3 張）
