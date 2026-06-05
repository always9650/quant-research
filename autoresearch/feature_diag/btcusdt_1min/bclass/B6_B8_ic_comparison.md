# B 類 IC/MI 研究 — 第一批：B6 + B8 修正後 IC baseline

> Config: `btcusdt_1min` ｜ processor_version: `v2` ｜ 2026-06-05
> Branch: `feat/bclass-ic-mi-features` ｜ 量測工具: `tools/feature_diagnostics/ic_dump.py`
> 來源任務: [research_audit_todo.md](../../../research_audit_todo.md) B 類
> PRE/POST 全表: `ic_full_pre.csv` / `ic_full_post.csv`（同目錄）

## 方法

- 單變因前後對比：PRE = 當前 code（未改），POST = 套用 B6 + B8 後。
- 同 config / 同 processor_version (v2) / 同資料窗 / `force_raw=True` live 套用 processor。
- IC = Spearman rank corr（feature × horizon × split），IR = ic_mean / rolling_ic_std。
- 特徵數 PRE = POST = **74**（observation shape 不變 → 舊 saved_models 仍可載入，僅數值改變）。
- B 類僅做到 Layer 1 IC/MI 對比（不接 Phase B 短訓，用戶 2026-06-05 拍板）。

## B6 — `Return_N` 去 `.abs()`（保留符號）

[price_features.py:15](../../../../modules/processors/core/price_features.py#L15)：`pct_change(periods=window).abs()` → 去 `.abs()`。

`.abs()` 把報酬方向（alpha 本身）洗掉，IC 近零。去 abs 後揭露穩定的**均值回歸**訊號（過去漲多 → 未來偏跌，IC 轉顯著負），Train/Valid/Test 同號 → 非 regime_flipped。

| 特徵 (h=30) | split | PRE IC | POST IC | \|IC\| 變化 |
|---|---|---:|---:|---:|
| Return_5  | Test | +0.0029 | **-0.0195** | +0.017 |
| Return_10 | Test | +0.0018 | **-0.0223** | +0.021 |
| Return_20 | Test | +0.0018 | **-0.0250** | +0.023 |
| Return_20 | Valid | +0.0013 | **-0.0521** | +0.051 |
| Return_20 | Train | -0.0001 | **-0.0399** | +0.040 |

→ Return_10/20 Test \|IC\| 由 `no_power` 跨越 `strong_test` 門檻（≥0.02）。**判定：Keep（大勝）。**

## B8 — `BB_Position_Momentum_{w}` 改用 per-window BB_Position

[technical_indicators.py:26](../../../../modules/processors/core/technical_indicators.py#L26)：硬寫 `BB_Position_100` → `BB_Position_{window}`。同時修兩件事：

1. **冗餘**：舊 code 三欄 `_20/_50/_100` 全 = `BB_Position_100 * RSI_Momentum_20` → 完全相同（PRE 三欄 Test IC 皆 -0.00474）。
2. **KeyError 隱患**：`100 ∉ window_sizes` 時原碼會 crash；改用 `{window}`（line 13 迴圈保證存在）後消除。

POST 三欄已分化（全 horizon DISTINCT）：

| Test IC | h=1 | h=5 | h=30 | h=60 | h=240 |
|---|---:|---:|---:|---:|---:|
| _20  | +0.00013 | -0.00474 | -0.00453 | -0.00252 | -0.00142 |
| _50  | +0.00130 | -0.00391 | -0.00440 | -0.00206 | -0.00096 |
| _100 | +0.00116 | -0.00404 | -0.00474 | -0.00240 | -0.00132 |

`_100` 欄 POST==PRE（合理：舊碼永遠用 BB_Position_100，故 window=100 欄不變；變的是 _20/_50）。個別 \|IC\| 量級相近，但**從 3 個複製欄 → 3 個獨立 per-window 訊號**，移除冗餘維度並消除 KeyError。**判定：Keep（bug 修復）。**

## 落地形式

直接修改 V1/V2/V3 共用 core processor（不 flag-gate，用戶 2026-06-05 拍板）。
注意：此改動同時改變凍結的 V1 baseline 數值行為（同 shape、數值不同）；B6/B8 本質為 bug 修復，可直接修正。

## 下一步

逐項處理 B1（Autocorr 改用 Returns）、B2（砍連續 Hurst_100、保 Hurst 互動）、B3（Regime_Quadrant one-hot 重測）。
此 B6+B8 後狀態即為後續各項的「修正後 IC baseline」對照起點。
