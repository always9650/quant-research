## T1：HH-775 E 組池修正位移量測（exploratory）

**動機**：hub forward-register 草稿 §10 finding #2 指出「修正池」（turnover 用 raw `volume × px_last`、`≥5 元` 用未調整前收、`locked_at_1300` 同軌）從未進共用碼，E 組讀數都建在舊池上，位移沒量過；#4 指出 TWD-LBL-005（GLOSSARY）的 P2 hit@1 因 `us_daily.pkl` 讀不到而沒重測。

**問題**：把池換成 PR #71（395ae57）的修正旗標後，各 E 讀數動多少？P2 補測是否命中凍結預測？

**方法**：每個讀數先用舊池（`fixes=()`）逐位重現，重現不了就不給 Δ；再換修正池（全部／逐項）重算，同時量池籍變動比例（對稱差 sym-days ÷ 舊池 sym-days）。只讀當初已花的面，不重新訓練 E3／E5 的模型。全部輸入 pkl 先過 `modules.input_pin` 的凍結 sha；DB 讀取以 `end=2026-09-04`（exec 快取最後一天）鎖定調整錨點，`content_sha256` 記進 T0。

```
舊池(fixes=()) ──重現 headline?──否→ 只報位移
        │是
        ├─ 修正池 full / turnover_raw / floor_raw_prev / lock_same_track（E1）
        └─ 只換 turnover 軸 raw volume×px_last（E3/E5，liq_2e7 + top-10 權重）
```

**結果**

| 讀數 | 指標（面） | 舊池（重現） | 修正池 | Δ | 池籍變動 |
|---|---|---|---|---|---|
| E1 aprime rank N100k5 | hold f=0 median 年化 %，inner-val 4 折 | +49.57（✓ 報告 +49.6，逐折同） | full +46.82 | −2.75 | 4.84% |
| 　└ 單項 turnover_raw | 同上 | | +49.91 | +0.34 | 2.93% |
| 　└ 單項 floor_raw_prev | 同上 | | +45.60 | −3.97 | 0.01% |
| 　└ 單項 lock_same_track | 同上 | | +36.75 | −12.82 | 1.79% |
| E3 HD002 | TEST net@38 4 折中位 bps | +28.54（✓） | +28.54* | 0.00 | 0.35% |
| E3 HD011 | 同上 | +33.23（✓） | +33.26* | +0.02 | 0.35% |
| E5a W004 | overnight net@38 inner-val 中位 | 無法重現（需重訓） | — | — | 0.49% |
| E5b T001 gainer-1300 rank1-10 | net@38 DEV 4 折中位 bps | +26.43（✓） | +26.41 | −0.02 | 0.57% |

\* E3 只能「exit-only」：快取分數只在舊池格，離池格可剔除、入池格（新 TEST 池 0.19%）無分數可評。

**TWD-LBL-005 P2**（凍結：「`xboard100` hit@1 比值由 1.12× 上修到 ≥ 1.30×」）

| 臂 | hit@1 倍數 | AUC 中位 | 對照凍結預測 |
|---|---|---|---|
| cross（原碼，重現錨點） | 1.12×（1.1226） | 0.5942 | — |
| same（`lock_same_track`） | 1.16×（1.1646） | 0.5924 | **未命中** |

敏感度：DB `end` 改成不設／2026-09-07 時 cross/same 為 1.30/1.27、1.14/1.21——same 臂三種讀法都 < 1.30，但 hit@1 倍數對調整錨點的擺幅（≤ 0.18）大於 P2 要檢的差距，這個指標本身噪音大。

**解讀（草案，不是裁決）**
- E1：全修正 Δ −2.75 落在 refit 雜訊內——`floor_raw_prev` 幾乎不動池籍（inner-val 0%）卻移動 −3.97，單種子 HGB 的擾動約 ±4。唯一明顯超出雜訊的是 `lock_same_track`（−12.8），但它與其他兩項合併後被抵銷；位移不是單調可加的。
- E3／E5：只換 turnover 軸的位移可忽略（≤ 0.03 bps，池籍 < 0.6%）；2024 起兩軌重合，變動集中在 2019–2022。
- P2：同軌修正把 hit@1 從 1.12× 拉到 1.16×，不到 1.30×；L-TWX06 的 NoGo 不因 P2 補測而翻轉。

**改變了什麼**：E3／E5a／E5b 的「turnover 軸未結」可以關（位移可忽略；W004 只量了池籍）。E1 的 lock 軸值得 ResearchReviewer 決定是否以多種子重量（目前單種子，未能與雜訊分離）。exploratory 結果不進 `lessons.yaml`。

T0：`t0/*.json`（14 筆＋P2 敏感度 4 筆，皆含 code_hash／data_manifest_hash／platform_version）；腳本：`tools/`。
