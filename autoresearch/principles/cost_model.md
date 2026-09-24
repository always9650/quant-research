# 成本模型與 break-even 篩子（P-ECON-01）

> **P-ECON-01**：任何新提案先報 (μ, c, h, W) 並過不等式；持倉成本 h 的可行性先探討，避開 h 的方法（現貨對沖、收 funding 腿）列為後續。條款細則見 §1 末。
> 來源：`well_bcretest1` P3 任務（使用者 2026-09-18 裁決）、saga 實測、L-S6M-01。
> 五口短單井（S6 反轉族 / S6 趨勢族 / s6_maker1 / wsat1 / wts1 ×2 / wv1）的事後對照與死因型 (i)/(ii) 分類：
> [well_bcretest1/closure.md §P-ECON-01 事後對照](../well_bcretest1/closure.md#p-econ-01-事後對照五井)。

## 1. break-even 持有長度

一筆單要打平，持有長度 W 必須滿足：

```
W* = 2c / (μ − h)        μ：持倉期間的條件漂移（bps/h，對提案的進場條件取條件均值）
                          c：單邊成本（bps；來回 = 2c）
                          h：每小時持倉成本（bps/h；funding、借券、資金成本）
```

**退化分支**：μ ≤ h ⇒ W\* = ∞，任何 W 皆不可行——這是最省算力的一票否決，先查這條再算表。

saga 實測：μ ≈ 0.7 bps/h、h（funding）≈ 0.02 bps/h → taker（c=7）≈ 20 h、maker（c=2）≈ 6 h。

| μ (bps/h) | c=2 maker, h=0 | c=2, h=0.02 | c=2, h=0.1 | c=7 taker, h=0 | c=7, h=0.02 | c=7, h=0.1 |
|---|---|---|---|---|---|---|
| 0.3 | 13.3 h | 14.3 h | 20.0 h | 46.7 h | 50.0 h | 70.0 h |
| 0.7 | 5.7 h | 5.9 h | 6.7 h | 20.0 h | 20.6 h | 23.3 h |
| 1.5 | 2.7 h | 2.7 h | 2.9 h | 9.3 h | 9.5 h | 10.0 h |

**來源註記**：
- μ：W1 家族的 bps/day ÷ 24——W1v2 dev 85.8 %/yr ≈ 0.98 bps/h（日曆時；cov 0.78 ⇒ 在倉 ≈ 1.25）、frozen 20.9 %/yr ≈ 0.24 bps/h（`well_frozen1/reports/wf1_funding.tsv`）；rulelib P3 60–800h 高原 Sharpe 1.1–1.8 同量級。三檔 0.3 / 0.7 / 1.5 = 弱年 / dev 中值 / 順勢好年。
- h：0.02 ≈ wf1 funding 拖累 1.66 %/yr ÷ 8760；0.1 ≈ 基準費率 0.01 %/8h 全程付方（0.125）或保證金利息量級。**高費率 regime（0.1 %/8h ≈ 1.25 bps/h）> 任一 μ ⇒ W\* = ∞**——h 不是小修正項，是可以單獨判死的軸。
- c：L-S6M-01 maker 被動成交的逆選擇 4–8 bps 使有效成本 ≈ taker ⇒ **gate 一律以 taker 7 報、maker 2 併報**；短 TF 執行宣稱須用 1-min 穿越成交模擬，禁以費率常數替換。

含義：**短單（< W*）在結構上必死**，與模型無關（L-S5-03 經濟排序跟隨換手）。maker 有效成本在實測中 ≈ taker（L-S6M-01），
所以 c=2 那欄是上限不是預設。

**P-ECON-01 預註冊條款**（執行對象：HypothesisLead，任何新提案在 `design.md` 預註冊時適用）：

1. 任何新提案（井 / 臂 / cell）在 `design.md` 預註冊時**先報 (μ, c, h, W) 並過不等式**；未報者不得進 P1。
2. μ 以**placebo 配對的條件均值**報（對進場條件取均值、減去 placebo 同構臂），**不得以全樣本均值頂替**（L-WTS1-01：順勢子集 μ 未增大，Δ 全來自逆勢子集虧損）；μ 須報在**提案的 W 上**——μ(W) 不是常數（wts1：he_W60 +3～+4.5 bps/筆 → he_W300 −5～+2，μ 隨 W 衰減），短視窗高 μ 不可外推到長 W。
3. **先在 h > 0 之下探討可行性**（h = 0 只作對照）；避開 h 的方法（現貨對沖收 funding 腿 R-CR1-01、保證金最小化、只在費率為負時持倉）列為**獨立的「持倉成本結構」提案類別**，不與方向提案混列、不用來把方向提案的 h 歸零。

## 2. 成本檔（各 universe 的固定口徑）

| universe | 成本檔 | 說明 |
|---|---|---|
| BTC perp 1min / 15min | 來回 **14 bp**（7 bp/腿 taker）；demo 標籤障礙 B = n × 14 bp | `n` = 成本倍數（n2/n3/n5） |
| BTC 4h universe9（W1） | maker 口徑 + funding | crypto_universal closure |
| 台股隔日沖（非當沖，稅 30 bps） | **58.5 / 47.1 / 38.0** bps 並報；主判準 58.5 與 38.0 雙欄 | 38.0 ≈ 手續費 2.8 折 |
| 台股當沖（稅減半 15 bps） | **43.5 / 32.1 / 23.0**；主判準 43.5 | |
| 台股滑價 | 每腿 0.5 × 窗內 sd/mean（census 慣例）；零滑價與帶滑價兩線都報 | 「帶滑價線」< 0 = 未過階 3 |
| 台股最低手續費 | 依券商 20 元地板；報 1 張與 ≥ 3 張兩線 | 法規數字 `needs_regulatory_check` |

`net@38` = 扣 38.0 bps 後的每筆淨利（bps）；`net@43.5` 同理。

## 3. cost_conditional lesson

「統計活 / 經濟死」的結論只在其成本檔下成立。`lessons.yaml` 的 `cost_assumptions` 與 `flips_if` 必填，
讓 HypothesisLead 在成本結構改變（新交易所、maker 結構、對沖掉 h）時能重新提案而不是重跑。
