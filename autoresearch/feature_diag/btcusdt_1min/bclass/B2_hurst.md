# B 類 IC/MI 研究 — B2：移除連續 Hurst_100 輸出、保留 Hurst 互動

> Config: `btcusdt_1min` ｜ processor_version: `v2` ｜ 2026-06-05
> Branch: `feat/bclass-ic-mi-features`
> PRE（B1 後）: `ic_full_b1_removed.csv`(70 特徵) ｜ POST: `ic_full_b2.csv`

## 結論（一句話）

**連續 `Hurst_100` 本身 no-power（Test |IC| h=30 ≈ 0.003），自輸出移除；但它是高 IR 互動 `Momentum_x_Hurst`（Test |IC| 0.021, IR -0.24）/ `OC_Gap_x_Hurst` 的計算輸入，故 compute() 保留計算、僅從 `get_feature_definitions()` 移除 → 互動不受影響。**

## audit B2 的措辭修正

audit B2 標「移除/修 Hurst_State（死特徵 ≡+1），statistical_features.py:5-18,103」。實際：
- `_calc_hurst_state`（≡+1 那段）是**未被呼叫的 dead code**，從未進輸出。
- 真正 emit 的是連續 `Hurst_{hw}`（預設 `Hurst_100`）。
- 不能盲砍 Hurst：互動家族（讀 `Hurst_100` 欄導出 hurst_state 再相乘）含全表最強訊號之一。

## 依賴結構（為何要「保留計算、移除輸出」）

`realtime_dataprocessor*.py` 的輸出欄 = `get_feature_definitions()` ∩ 已計算欄
（[realtime_dataprocessor.py:157](../../../../modules/processors/realtime_dataprocessor.py#L157)）。
互動在 `compute()` 之後計算（line 109），讀 `Hurst_100` 欄：

```
_process_interaction_features:  hurst_state = sign(Hurst_100, ±0.1);  X_x_Hurst = X * hurst_state
（V1 realtime_dataprocessor.py:187-201；V2 realtime_dataprocessor_v2.py:228-240）
```

→ 只要 `compute()` 仍產 `Hurst_100` 欄、但 `get_feature_definitions()` 不列它：欄被 line 157 過濾出**輸出**，互動仍可讀到欄、且互動本身在 orchestrator definitions 中 → 保留。

## IC 證據（移除前 ic_full_b1_removed.csv，Test split）

| 特徵 | h=1 IC / IR | h=30 IC / IR | 判定 |
|---|---|---|---|
| Hurst_100 | +0.0003 / +0.009 | +0.0027 / +0.019 | **no-power → 移出輸出** |
| Momentum_x_Hurst | -0.0157 / **-0.495** | **-0.0210** / -0.238 | strong → **保留** |
| OC_Gap_x_Hurst | +0.0022 / +0.052 | -0.0069 / -0.205 | 中等 → 保留 |
| HL_Gap_x_Hurst | +0.0001 / +0.002 | +0.0020 / +0.028 | 弱（隨互動家族保留） |

## 落地

- [statistical_features.py](../../../../modules/processors/core/statistical_features.py) `compute()`：**保留** `df['Hurst_100']=...` + 註記「computed but not emitted」。
- 同檔 `get_feature_definitions()`：註解掉 `Hurst_{hw}` append（num_columns 70→69）。
- 互動 `Momentum_x_Hurst` / `HL_Gap_x_Hurst` / `OC_Gap_x_Hurst`：**不動**（仍計算、仍輸出）。

## 驗證

POST `ic_full_b2.csv`：Hurst_100 已不在輸出（69 特徵）；三個 x_Hurst 互動仍在且 IC 與 PRE 一致（計算未改）。

## 後續

B3（Regime_Quadrant nominal-as-float → one-hot 重測）。對照起點 = `ic_full_b2.csv`（69 特徵）。
