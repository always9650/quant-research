# kronos_002 — kline_freq 影響實驗（15min / 1hour × mini / small / base）

**Trial ID**: T002  
**Campaign**: btcusdt_1min_kronos_forecast  
**Date**: 2026-06-02  
**Decision**: 1hour-mini Keep；1hour-base Keep（margin）；15min 全 GateFail/Refine

---

## 1. 假設

加大 kline_freq（1min → 15min → 1hour）是否能提升 Kronos 的 IC/MI edge？
預期 coarser bar 降低噪音、使 Kronos 的中期趨勢預測更準確。
同時測試容量 scaling（mini→small→base）在不同頻率下是否仍然單調。

---

## 2. 方法

- **新增資料**：從 BTCUSDT_1min_OHLCV.npy 降取樣，OHLC=first/max/min/last，Volume=sum
  - `BTCUSDT_15min_OHLCV.npy`：269,660 rows；test split 116,828 rows
  - `BTCUSDT_1hour_OHLCV.npy`：67,429 rows；test split 29,208 rows
- **實驗設定**：n_anchors=1500，ctx=512，pred_len=240，batch_size=64，FP16 autocast
- **工具變更**：`kronos_forecast_ic.py` 新增 `--data-file` / `--freq` 參數
- **Horizons**：[1, 5, 30, 60, 240] 分鐘（bar 數，真實時間隨 freq 等比放大）
- **真實時間對照**：

| horizon (bars) | @1min | @15min | @1hour |
|---:|---:|---:|---:|
| h=5 | 5 min | **75 min** | **5 hr** |
| h=240 | 4 hr | **60 hr** | **10 days** |

---

## 3. 完整結果表

### 3-A：15min 全模型結果

| model | h | IC_kr | IC_mom | IC_edge | MI_kr | MI_edge | dir_hit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| mini | 1 | +0.012 | -0.034 | +0.046 | 0.038 | -0.004 | 0.483 |
| mini | 5 | -0.004 | -0.051 | +0.046 | 0.029 | -0.015 | 0.513 |
| mini | **30** | **+0.011** | -0.022 | +0.033 | 0.026 | **+0.002** | 0.502 |
| mini | 60 | -0.028 | +0.007 | -0.035 | 0.037 | +0.007 | 0.484 |
| mini | 240 | -0.022 | **+0.038** | -0.060 | 0.023 | -0.006 | 0.494 |
| small | 1 | +0.023 | -0.034 | +0.057 | 0.020 | -0.022 | 0.529 |
| small | 5 | +0.005 | -0.051 | +0.055 | 0.021 | -0.024 | 0.497 |
| small | **30** | **+0.034** | -0.022 | +0.056 | 0.019 | -0.005 | 0.527 |
| small | 60 | +0.002 | +0.007 | -0.005 | 0.034 | +0.005 | 0.523 |
| small | 240 | -0.023 | **+0.038** | -0.062 | 0.024 | -0.006 | 0.503 |
| base | 1 | +0.004 | -0.034 | +0.039 | 0.018 | -0.024 | 0.506 |
| **base** | **5** | **+0.022** | -0.051 | +0.072 | 0.016 | -0.029 | 0.521 |
| base | 30 | +0.018 | -0.022 | +0.040 | 0.031 | +0.007 | 0.514 |
| base | 60 | +0.007 | +0.007 | -0.000 | 0.032 | +0.003 | 0.520 |
| base | 240 | -0.021 | **+0.038** | -0.060 | 0.032 | +0.002 | 0.502 |

**15min 重要觀察**：h=240（=60hr）時，IC_momentum = **+0.038 正值**，全模型 ic_edge<0。
代表 60hr 的 momentum 有效，但 Kronos 無法超越，**15min × h=240 是 Kronos 的盲區**。

### 3-B：1hour 全模型結果

| model | h | IC_kr | IC_mom | IC_edge | MI_kr | MI_edge | dir_hit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **mini** | **5** | **+0.050** | -0.018 | +0.068 | 0.033 | **+0.002** | 0.519 |
| mini | 30 | +0.009 | -0.002 | +0.012 | 0.021 | -0.019 | 0.513 |
| mini | 60 | +0.017 | +0.025 | -0.008 | 0.021 | -0.010 | 0.498 |
| **mini** | **240** | **+0.059** | -0.015 | +0.074 | 0.039 | **+0.007** | 0.505 |
| small | 5 | +0.030 | -0.018 | +0.048 | 0.015 | -0.015 | 0.502 |
| small | 60 | +0.043 | +0.025 | +0.018 | 0.016 | -0.015 | 0.499 |
| small | 240 | +0.027 | -0.015 | +0.042 | 0.030 | -0.003 | 0.504 |
| base | 5 | -0.002 | -0.018 | +0.016 | 0.012 | -0.019 | 0.494 |
| base | 60 | +0.066 | +0.025 | +0.041 | 0.023 | -0.008 | 0.500 |
| **base** | **240** | **+0.033** | -0.015 | +0.048 | 0.033 | **+0.001** | 0.507 |

---

## 4. 三頻率 × 兩視野對照表

### h=5 bars（1min=5min, 15min=75min, 1hour=5hr）

| freq | model | IC_kr | IC_edge | MI_edge | **verdict** |
|------|-------|------:|--------:|--------:|-------------|
| 1min | mini | -0.011 | -0.005 | -0.009 | Fail |
| 1min | small | -0.004 | +0.002 | -0.011 | Fail |
| 1min | **base** | **+0.031** | +0.036 | **+0.010** | **Keep** |
| 15min | mini | -0.004 | +0.046 | -0.015 | Fail |
| 15min | small | +0.005 | +0.055 | -0.024 | Fail |
| 15min | **base** | **+0.022** | +0.072 | -0.029 | **GateFail** |
| 1hour | **mini** | **+0.050** | +0.068 | **+0.002** | **Keep ✓** |
| 1hour | small | +0.030 | +0.048 | -0.015 | GateFail |
| 1hour | base | -0.002 | +0.016 | -0.019 | Fail |

### h=240 bars（1min=4hr, 15min=60hr, 1hour=10days）

| freq | model | IC_kr | IC_edge | MI_edge | **verdict** |
|------|-------|------:|--------:|--------:|-------------|
| 1min | mini | +0.039 | +0.073 | -0.021 | Refine |
| 1min | small | +0.054 | +0.089 | -0.007 | GateFail |
| 1min | **base** | **+0.040** | +0.075 | **+0.004** | **Keep** |
| 15min | mini | -0.022 | -0.060 | -0.006 | Fail |
| 15min | small | -0.023 | -0.062 | -0.006 | Fail |
| 15min | base | -0.021 | -0.060 | +0.002 | Fail |
| 1hour | **mini** | **+0.059** | +0.074 | **+0.007** | **Keep ✓** |
| 1hour | small | +0.027 | +0.042 | -0.003 | GateFail |
| 1hour | **base** | **+0.033** | +0.048 | **+0.001** | **Keep (margin)** |

---

## 5. Gate 總表

| freq | mini | small | base |
|------|------|-------|------|
| **1min** | GateFail | GateFail | **Keep** (h=5, h=240) |
| **15min** | Refine | GateFail | GateFail |
| **1hour** | **Keep** (h=5, h=240) | GateFail | Keep-margin (h=240) |

---

## 6. 容量 scaling 反轉

### IC_kronos 隨容量變化（各 freq，h=5）

| freq | mini | small | base | 趨勢 |
|------|-----:|------:|-----:|------|
| 1min | -0.011 | -0.004 | **+0.031** | mini < small < base ↑ |
| 15min | -0.004 | +0.005 | **+0.022** | mini < small < base ↑ |
| 1hour | **+0.050** | +0.030 | -0.002 | **mini > small > base ↓（反轉）** |

**反轉假說**：
1. Kronos 的訓練資料可能以高頻（分鐘級）為主 → base 在 1min domain 內見過更多模式
2. 在 1hour domain，輸入分布 shift（bar 特性迥異）→ 大模型對 domain shift 更敏感，過擬合 1min 模式
3. Mini 的低容量反而是隱性正則化，對 1hour 這種 cleaner signal 泛化更好

### MI_kronos 隨容量變化（h=5）

| freq | mini | small | base | 趨勢 |
|------|-----:|------:|-----:|------|
| 1min | 0.035 | 0.034 | **0.055** | mini ≈ small < base |
| 15min | 0.029 | 0.021 | 0.016 | **mini > small > base（反轉）** |
| 1hour | **0.033** | 0.015 | 0.012 | **mini > small > base（反轉）** |

在 MI（非線性信息量）層面，容量反轉從 15min 已開始出現。

---

## 7. 15min h=240 動量陷阱

15min h=240 = 60 小時未來，此視野上 IC_momentum = **+0.038（正值）**：

| freq | h | IC_momentum | 方向 |
|------|--:|------------:|------|
| 1min | 240 | -0.035 | anti-momentum（反向） |
| **15min** | **240** | **+0.038** | **momentum（正向強）** |
| 1hour | 240 | -0.015 | anti-momentum |

15min 的 60hr horizon 正好落在「多日 momentum 有效期」：BTC 的 2-3 天趨勢有延續性。
Kronos 對此視野完全失效（所有模型 ic_edge < -0.06）。

**結論**：若未來在 15min 頻率使用 Kronos 特徵，**h=240 必須排除**，可考慮 h≤30（75min 內）。

---

## 8. P-RL-02 / P-RL-10 對齊更新

| 模型組合 | mi_edge 狀態 | P-RL-02 合規 | 建議 |
|---------|------------|------------|------|
| base@1min | h=5/240 >0 | ✓ | Phase B 原方案 |
| mini@1hour | h=5/240 >0（更強） | ✓ | **新選項：1hour 特徵 + 1min RL** |
| base@1hour | h=240 +0.001（邊緣） | ⚠ 需複驗 | 先複驗再考慮 |
| 其他 | mi_edge<0 | ✗ | NoGo |

---

## 9. 下一步選項

**Option A（原方案）**：base@1min → h=5, h=60 特徵 materialize → Phase B RL
- 優點：data 在 1min 同頻率，特徵與 env 天然對齊
- 缺點：inference 慢（2560s / 1500 anchors vs mini 206s）

**Option B（新發現）**：mini@1hour → h=5, h=240 特徵 materialize → Phase B RL
- 優點：IC/MI 更強（IC 1.6×）；inference 快 12× （同 anchor 數）；mini 模型更輕
- 挑戰：1hour 特徵在 1min RL 環境需要「上採樣」（每 60 bars 刷新一次），需確認環境對齊
- 建議：先設計好 1hour→1min 特徵映射再投 RL

**建議**：先做 Option B 的 n=5000 複驗（確認 mi_edge=+0.002/+0.007 非 noise），再決定 Phase B 路線。
