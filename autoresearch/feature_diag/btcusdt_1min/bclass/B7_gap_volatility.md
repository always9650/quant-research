# B 類 IC/MI 研究 — B7：Gap_Volatility 正規化（非穩態修正）

> Config: `btcusdt_1min` ｜ processor_version: `v2` ｜ 2026-06-06
> Branch: `feat/bclass-ic-mi-features`
> PRE（B3 後）: `ic_full_b3.csv` ｜ POST: `ic_full_b7.csv`（皆 78 特徵，shape 不變）

## 結論（一句話）

**`Gap_Volatility` 由裸 `(High-Low).rolling.std()`（絕對價格單位、隨 BTC 價位機械放大 ×2.8）改為相對範圍 `((High-Low)/Close).rolling.std()`（scale-free、stationary）。IC 兩形式皆 no-power，但穩態缺陷確實修好 → 保留正規化版（衛生修正，用戶 2026-06-06 拍板）。**

## 問題

[price_features.py:29](../../../../modules/processors/core/price_features.py#L29) 原碼 `(High-Low).rolling(srw).std()` 在絕對價格單位 → 同樣的相對波動在不同價位給出不同數值（非穩態）。同檔姊妹特徵（HL_Gap/OC_Gap/Shadow/Body）皆用 relative/rank，唯獨它用裸 std。

## IC：兩形式皆 no-power（Spearman 抓不到全域非穩態）

| Test | h=1 | h=5 | h=30 | h=60 | h=240 |
|---|---|---|---|---|---|
| raw std IC | -0.0006 | +0.0017 | +0.0056 | +0.0038 | +0.0001 |
| rel std IC | -0.0005 | +0.0020 | +0.0060 | +0.0043 | +0.0005 |

幾乎相同：Spearman 是 rank-based，rolling 窗（srw=50）內 Close 近常數，除以它不改局部排序 → IC 看不出差別。**B7 是穩態修正，非 alpha 修正。**

## 穩態效益：直接量測跨時期分布漂移（IC 抓不到的部分）

raw BTCUSDT 1MIN（4.04M bar）分早/中/晚三期，srw=50：

| 期 | Close 均價 | raw_GV（裸 std） | rel_GV（相對 std） |
|---|---|---|---|
| 早 | $7,568 | 7.52 | 0.00095 |
| 中 | $31,439 | 22.42 | 0.00070 |
| 晚 | $50,456 | 21.40 | 0.00042 |

- **raw_GV 晚/早 ×2.8**：`raw_GV ≈ 價位 × 相對波動`（6.7 × 0.44 ≈ 2.8）→ 被價位污染、非穩態。
- **rel_GV ×0.44**：去掉價位耦合後，剩下的是**真實相對波動 regime 變化**（BTC 成熟後相對波動下降），這是下游 `normalize_method`（zscore / percentile_rank）該處理的經濟訊號，而非機械價位漂移。

→ 相對版**移除了 spurious 價位耦合**；留下的漂移有經濟意義。對 raw 版做全域 z-score 會把早/晚期數值不一致地壓縮（價位污染），相對版避免此問題。

## 落地

- [price_features.py:29](../../../../modules/processors/core/price_features.py#L29)：`(High-Low)` → `(High-Low)/Close`（`.replace(0,1e-9)` guard 合該檔慣例），再 `.rolling(srw).std()`。
- 欄位數不變（78），observation shape 不變 → 舊 saved_models 仍可載入（僅數值改變）。
- 共用 core，影響 V1/V2/V3（直接改、不 flag-gate，沿用本 campaign 拍板）。

## 備註

特徵仍低線性 IC；保留理由為「概念有意義的相對波動特徵 + stationary 乾淨輸入，網路可非線性利用」。若未來做 observation 寬度裁剪，可重新評估。

## 後續

剩 B4（Spectral 降級）、B5（HLC3 共線，僅 v3）、B9（資料缺口/embargo）、B10（252 窗具名 config，D3 已拍板）。對照起點 = `ic_full_b7.csv`（78 特徵）。
