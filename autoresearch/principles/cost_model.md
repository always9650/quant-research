# 成本模型與 break-even 篩子

> 任何新提案先報 (μ, c, h, W) 並過不等式；持倉成本 h 的可行性先探討，避開 h 的方法（現貨對沖、收 funding 腿）列為後續。
> 來源：`well_bcretest1` P3 任務（使用者 2026-09-18 裁決）、saga 實測、L-S6M-01。

## 1. break-even 持有長度

一筆單要打平，持有長度 W 必須滿足：

```
W* = 2c / (μ − h)        μ：每小時期望毛利（bps/h）
                          c：單邊成本（bps；來回 = 2c）
                          h：每小時持倉成本（bps/h；funding、借券、資金成本）
```

saga 實測：μ ≈ 0.7 bps/h、h（funding）≈ 0.02 bps/h → taker（c=7）≈ 20 h、maker（c=2）≈ 6 h。

| μ (bps/h) | c=2 maker, h=0 | c=2, h=0.02 | c=2, h=0.1 | c=7 taker, h=0 | c=7, h=0.02 | c=7, h=0.1 |
|---|---|---|---|---|---|---|
| 0.3 | 13.3 h | 14.3 h | 20.0 h | 46.7 h | 50.0 h | 70.0 h |
| 0.7 | 5.7 h | 5.9 h | 6.7 h | 20.0 h | 20.6 h | 23.3 h |
| 1.5 | 2.7 h | 2.7 h | 2.9 h | 9.3 h | 9.5 h | 10.0 h |

含義：**短單（< W*）在結構上必死**，與模型無關（L-S5-03 經濟排序跟隨換手）。maker 有效成本在實測中 ≈ taker（L-S6M-01），
所以 c=2 那欄是上限不是預設。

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
