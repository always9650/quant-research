# Closure — well_gen7（vol 狀態 label 井）

> **Status: CLOSED — GateFail at Phase 2（2026-09-07）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 b261ee0。
> 二階 label（vs5 相對 vol 狀態、rev24/72 W1 翻轉）在 A 臂統計上過 Go，但兩條 label 驅動的變現路（sizing / 模型棄權）於 W1 皆 ≤ shuffled null；唯一過經濟 gate 的是**零模型日曆規則**（FOMC D−1..D0 棄權），為 event_news_probe 記錄件的同資料複現、升息循環掛鉤。

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | 旗標全 PIT（工作日、≤ dev、日曆偏移）；折 cut 命中 S1 快取；surprise 無 PIT 來源不用 |
| P1 | vs5 A +0.015（2/3 折，fold2 null）、rev24 +0.046、rev72 +0.079（3/3）→ Go(A)；**A+ ≤ A**（旗標稀釋）、**S ≤ A**（P-4 成立）；fomc 分層無差；P1_flat 3/3、植入 vol regime 2.5× 三折可解 |
| P2 | sizing f(P_high) Δ −0.047 / −0.018；棄權 P(rev24/72)>τ Δ −0.149 / −0.027（皆 ≤ null）；**abst_fomc Δ +0.431 > null p95 0.086、ex-2021 +0.191 > 0.113、3/4 年、hike 段 −123 bps** |

## 預測對照（凍結 P-1～P-4）
| 預測 | 結果 |
|---|---|
| P-1 vs5 過 Go 增量薄；FOMC 旗標有邊際 | 前半成立（+0.015，fold2 null）；**後半不成立**（A+ − A = −0.005，fomc_in MI ≈ 0） |
| P-2 rev24 A ≈ null、A+ 只在 fomc 窗內 > null | **反預測**：A 三折 > null 且窗內外無差——翻轉可預測性來自 \|r_168h\| 幅度（訊號可靠度），非事件 |
| P-3 sizing ≤ +0.10；abstain-FOMC +0.1～+0.3（regime 掛鉤） | sizing 成立（實為負）；abstain-FOMC **+0.43 高於預測**、ex-2021 +0.19 落回帶內；2021 單年 Δ +1.18 = regime 集中 |
| P-4 S ≤ A+ | 成立（S ≤ A 於三 label） |

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**二階 vol 狀態 label × W1 sizing / 棄權**（vs5 為相對量，與絕對風險 \|報酬\| 相關 −0.008；W1v2 的 σ*/σ 已是 vol sizing 全部）。
- **用戶裁決（2026-09-07）**：FOMC D−1..D0 日曆棄權標記為 **W1 live 監測配方（shadow，live-forward 驗證）**，**不進入 live-forward 倉位**——只記錄「若迴避」的假想損益與實際損益並列，累積 OOS 讀數後再裁決是否啟用。

## 新增 Lesson
- **L-WG7-01**：見 baseline §C。

## Open threads
- 北極星順序下一井：棄權 meta-label 一般化（R-CT01 校準+棄權）→ path-signature → 多尺度一致。本井顯示「訊號翻轉」可預測但不可變現於 W1（正 carry 段被誤殺）；meta-label 若要立案需以**段損益符號**而非翻轉為目標且過同一 shuffled null。
- **事件旗標軸收口（用戶裁決 2026-09-07）**：三輪（L-FOMC、記錄件、本井）皆指向「FOMC 窗 = vol 放大 + 趨勢載體反轉風險」而無方向/vol 狀態預測力；不再開探針，只保留 live shadow 監測。

## 工具 / 資料
`tools/well_gen/wg7_{common,p0_audit,p1_probe,p2_econ,p2_supp}.py`（flag-gated、獨立於訓練 pipeline；讀出器沿用 xasset/ssl）；日曆檔 `autoresearch/event_news_probe/dates_*.txt`（本輪 force-add 入庫）。
