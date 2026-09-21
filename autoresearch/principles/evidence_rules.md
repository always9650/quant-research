# 證據規則（所有角色）

> 操作細節（公式、指令）在 `_common.md` §5.3 / §7 / §10；本檔只定義「什麼算證據」。

## 1. 探索 / 確認兩道

| 階段 | 預註冊 | 允許 | 產出 | 進 `lessons.yaml`？ |
|---|---|---|---|---|
| **exploratory** | 不需要 | 便宜、可錯、可改題 | 一份 T1 + ≤ 5 個值得預註冊的候選 | **否** |
| **confirmatory** | 必須：`design.md` 凍結段（預測 + kill 條件）commit **早於**第一筆結果 commit | 判準不可動 | 完整 DoD（T0/T1/T2、三張圖、對照表） | 是 |

`campaign.yaml` 的 `stage` 欄記錄所屬階段。探索結果不進地圖，避免把雜訊當邊界。

## 2. 每個讀數都要有對照

至少一種 null，且在 design 凍結段指定：

| null | 用途 | 常見於 |
|---|---|---|
| label-shuffle | 特徵對標籤有無資訊 | 可分性 / MI probe |
| circular-roll（循環滾動） | 保留自相關的時間錯位 null | 序列 label、MI；**對長 run 標籤失鑑別力**（L-S6-02） |
| shuffled-z | regime 條件化是否為真 | regime conditioning |
| 同 f 隨機（same-frequency random） | 選股／進場點是否優於同頻隨機 | 台股 selector、棄權模型 |
| seed-variance / noise floor | 單 seed 改善是否超過 seed 雜訊 | RL trial（`_common.md` §5.3） |

「贏隨機不算」：讀數必須同時超過 null 的 p95 **與** noise floor。

## 3. 凍結預測逐條對照

report 必含表：`預測 ID | 預測內容 | 實際讀數 | 命中/未命中`。未命中不是失敗，是資訊；**未列出才是失敗**。

## 4. GateFail 的修理必要性（硬規則，使用者裁決 2026-09-21）

GateFail 需要評估修理必要性，**但絕不硬修到 PASS**。重審請求必先寫：

```
## 修理必要性評估
- 儀器是否出錯？（是 / 否）
- 證據：<bug 的 commit / smoke test / 恆等式失敗紀錄>
- 結論：
  (a) 儀器正確 → GateFail 成立，原 lesson 不動
  (b) 儀器錯誤 → 修儀器後重跑；design 判準與凍結預測一字不改；
      重跑結果不論方向皆入 lessons.yaml，原 lesson 標 invalidated_by=<fix commit>
```

以下在跑完後**任何**改動 = ResearchReviewer CRITICAL Reject：threshold、fold 定義、null 種類、成本檔、樣本篩選。
允許：儀器修正（有 bug 證據）、事後補記（§13 型，不影響裁決）。

## 5. 儀器修正 vs 判準回改（嚴格區分）

| | 儀器修正 | 判準回改 |
|---|---|---|
| 定義 | 量測工具本身錯（lookahead、錯位、起點記憶） | 改變「什麼算過」 |
| 需要 | bug 證據 + CHANGELOG 條目 + `instrument_fixes.yaml` | 新 campaign（新 id、新預註冊） |
| 對舊 lesson | 標 `invalidated_by`，HypothesisLead 決定是否重測 | 舊 lesson 不動 |
| commit | 獨立 commit，`fix(<instrument>)` | 不存在 |

## 6. 克隆率／命中率宣稱

「模型學到 X」的宣稱一律：轉換層讀數（recall@n / precision@n）**配 chance baseline**、多視窗、train 主體與 valid 分列。
逐 bar 一致率只作輔助（L-S6B-03：0.99 一致率是起點記憶）。

## 7. 結論句的用字

- 「有收益」只准出現在 forward 面判準達標之後（歷史面只比相對優劣）
- 「統計活 / 經濟死」必須同時給統計讀數與成本檔
- 白話一句 + 代號展開；代號首次出現連 [GLOSSARY](../GLOSSARY.md)
