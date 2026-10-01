# TWD-PTF-001 — 結案

> issue **HH-103**｜parent `TWD-LBL-003`｜repo `4b952b4`｜platform `1.5.0 (d8d8a33)`｜host host-mac-a
> 開 2026-10-01，結 2026-10-01。**裁決草案 Converge，正式裁決由 ResearchReviewer 下。**

## 一句話

弱市加碼的**符號方向**確實比 L-TSM05 的弱市棄權好（Q1／maxDD／水下期三項皆改善，K2 未觸發），
但 signed breadth **沒有擇時內容**——主面 ΔSharpe +0.22 落在環狀位移 null 的 **p ≈ 0.25**，
對照面只剩 +0.03，而支撐整張卡的 L-TSM06 單調形狀是 **inner-val 面限定**（全 DEV 面是 U 型）。

## 關鍵數字

| | baseline | tilt λ=1 |
|---|---|---|
| Sharpe（mom20 inner-val） | +0.206 | **+0.423**（Δ +0.217） |
| maxDD | −44.2% | −43.9% |
| Q1（次低折） | +6.5 | +22.9 |
| 平均曝險 | 1.00 | 1.106（exposure-neutral 後 1.04，ΔSharpe +0.190） |
| **N2 環狀位移 null** | — | med +0.190 / **p95 +0.726**，**25% 的 offset ≥ tilt** |
| test 對照面 ΔSharpe | — | **+0.03** |

五分位形狀（mom20 進場日淨值 bps/trade）：

| 面 | Q1 | Q2 | Q3 | Q4 | Q5 | Spearman | 最低分位 top-2-year |
|---|---|---|---|---|---|---|---|
| inner-val（L-TSM06 的面） | +285 | +333 | −102 | −159 | +55 | −0.118 | **85.7%** |
| 全 DEV（1184 日） | +457 | +184 | +162 | +290 | +550 | **+0.021** | 61.6% |

## 凍結預測

| id | 命中 |
|---|---|
| P-BSZ-01 ΔSharpe ≥ +0.25 且 maxDD 不惡化 | **未命中**（+0.217，GREY 帶） |
| P-BSZ-02 五分位近單調遞減 | **未命中**（全 DEV U 型，2/4 相鄰差為負） |
| P-BSZ-03 λ 劑量反應 | 命中（3/3，但 null 同步升，不構成證據） |
| P-BSZ-04 L-TSM06 錨點重現 | 命中（Q1 +735 / Q5 −63 / Spearman −0.221，逐位） |
| P-BSZ-05 λ=0 正控制 | 命中（4/4） |

K1 PASS／**K2 未觸發**／K3 未觸發。依卡片明文「單調性斷裂 ⇒ 不成立」。

## 後果

- **關掉**「signed breadth 當 sizing 分母」整條軸。棄權方向由 L-TSM05 關，連續 tilt 由本卡關。
- **建議 Librarian 補註 L-TSM06**：加面別限定，不撤銷（數字逐位重現，問題在外推範圍）。細節見
  `reports/lessons_proposed.md`。
- **提議新 lesson** L-BSZ01（軸的結論）、L-BSZ02（方法論：分位形狀要立案，該分位本身須先過樣本／年度集中度檢查）。
- **不開 forward 卡**：沒有值得花 forward 面的候選。
- **未開的 thread**（in-sample 發現，本卡不宣稱）：U 型暗示有資訊量的可能是 `|breadth − 中位|`（市場分歧度）。
  交 HypothesisLead 評估；若開卡，依 L-TWX09 只能在 forward 面測。

## 共用程式

`tools/`、`modules/` **一行未改**，`PLATFORM_VERSION` 未 bump（結論是「不動讀數」）。
本 campaign 的三支腳本留在 `autoresearch/tw_breadth_sizing/tools/`，未晉升。

## 連結

`design.md`（凍結於 `7ecac97`，早於第一筆結果）｜`research_tree.md`｜`reports/t1_brief.md`｜
`reports/t2_full.md`｜`reports/lessons_proposed.md`｜`t0/BSZ-A.yaml`、`t0/BSZ-1.yaml`｜`reports/fig/`（3 張）
