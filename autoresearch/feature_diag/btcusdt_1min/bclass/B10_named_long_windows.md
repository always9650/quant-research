# B 類 IC/MI 研究 — B10：technical_indicators 長窗具名 config（D3）

> Config: `btcusdt_1min` ｜ processor_version: `v2` ｜ 2026-06-06
> Branch: `feat/bclass-ic-mi-features`
> PRE（B7 後）: `ic_full_b7.csv` ｜ POST: `ic_full_b10.csv`

## 結論（一句話）

**B10 屬參數化 refactor（非 alpha）：252 窗（Momentum/Vol_Ratio/HLC3）早已由 magic-audit `refactor(B10)` 抽成 `long_rank_window`（default 252，D3 語意已寫入 metadata）；本次順手把唯一殘留 hardcoded 長窗 200（Momentum_Bull/Bear_Regime 趨勢 MA）抽成具名 `momentum_regime_ma_window`（default 200，市場無關）。全程 behavior-preserving，IC 與 PRE 完全相同。**

## D3 拍板（2026-06-05）

`technical_indicators` 的長窗語意 = 「長回看窗、與市場無關」（非交易年）→ 採**具名 config、預設維持現值、不綁台股252/虛幣365**。

## 編號撞號釐清

git 史的 `refactor(B10)`（commit 2c526b4）屬 **magic_number_audit**（與 research-audit B10 純巧合撞號）。它已把 `252 → DataConfig.long_rank_window`，涵蓋 research-B10 字面三目標：
- [technical_indicators.py:32](../../../../modules/processors/core/technical_indicators.py#L32) Momentum
- [technical_indicators.py:99](../../../../modules/processors/core/technical_indicators.py#L99) Volatility_Ratio
- `technical_indicators_hlc3.py:31` Momentum_HLC3

且 D3 語意已寫入 [params.py:104-107](../../../../modules/params.py#L104) `long_rank_window` metadata。故 research-B10 字面部分**無 code 可改、已 live**（本 campaign B6-B7 全程即 `long_rank_window=252`）。

## 本次新增（完成 D3 在 technical_indicators 的最後一個 magic 長窗）

唯一殘留 hardcoded 長窗 = [line 35-36](../../../../modules/processors/core/technical_indicators.py#L35) `rolling(window=200)`（Momentum_Bull/Bear_Regime 趨勢 MA，Close 相對此 MA 判多空）。

- 新 config [params.py](../../../../modules/params.py) `momentum_regime_ma_window`（DataConfig，default 200，市場無關）。
- technical_indicators.py:35-36 改用 `hp.momentum_regime_ma_window`。

## 驗證（behavior-preserving）

POST `ic_full_b10.csv` 與 PRE `ic_full_b7.csv` 對所有特徵 IC **完全相同**（default 200/252 = 原 hardcoded）→ 證明純參數化、零行為變化。同時 IC run 未 crash → `hp.momentum_regime_ma_window` 經 flat `__getattr__` 正確解析（field 已接線、非 dead）。

特徵數不變（78），observation shape 不變。

## 後續

剩 B4（Spectral 降級）、B5（HLC3 共線，僅 v3）、B9（資料缺口/embargo，與 W1 連動）。
