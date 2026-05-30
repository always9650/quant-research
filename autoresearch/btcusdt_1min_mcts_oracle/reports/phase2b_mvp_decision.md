# Phase 2'(b) MVP Decision Report — Conditional Go

> 兩項輕量驗證（單特徵 MI + joint classifier）取代原 2–3 天的 processor 整合，
> 用於判斷是否值得進入 worktree 做完整 Phase 2'(b) integration。
> 產出時間: 2026-05-30。

## TL;DR

**VERDICT: Conditional Go**——進入 worktree 做完整 processor 整合。

| 驗證 | 結果 | 判讀 |
|---|---|---|
| **單特徵 MI**（best broadcast） | Hurst_100_6h MI = 0.0378（2.80× lift vs 1MIN 0.0135）| 邊界 |
| **Joint classifier accuracy lift** | V2+broadcast = +1.18 pp vs majority baseline 51.25% | 可量化 |
| **broadcast-only vs V2-only** | broadcast 8 feats > V2 4 feats（0.78 vs 0.58 pp lift）| broadcast 補強 |
| **互補性** | broadcast 個別 MI 都高於 V2 個別 MI（Hurst_6h 0.034 > RSI_100 0.008）| 互補非冗餘 |

**理由**：單特徵未達嚴格 0.05 Go 門檻，但 (a) 多特徵 ensemble 有可量化加總、(b) broadcast 在訊號上**超越** V2 baseline、(c) 1MIN 訓練資料 1.6M bar 足以利用 marginal 訊號。

## §1 兩項驗證設計

### 1.1 單特徵 MI 測試（`multi_tf_broadcast_mi.py`）

- 對 11 個候選 broadcast feature × 來源 TF（1D / 12H / 6H）：
  - 在來源 TF 跑 V3 processor → 取目標特徵
  - `.shift(1)` 避免 lookahead leakage
  - `reindex(method='ffill')` 廣播回 1MIN bar
- 對齊 Phase 1 D60 valid oracle parquet 的 687,639 個有效 bar
- 算 single feature MI vs best_target_flat

### 1.2 Joint classifier 測試（`multi_tf_broadcast_joint.py`）

- 三組 feature 集合：
  - **V2 baseline**: RSI_100, Regime_Quadrant_100, Regime_Trend_100, BB_Position_100（4 features，在 1MIN 計算）
  - **broadcast-only**: 8 個有效 broadcast features（剔除 BB_Position_HLC3_20_1D, Autocorr_HLC3_State_50_1D 這 2 個 MI ≤ 0.002 的）
  - **V2 + broadcast**: 12 features
- GBM (n_estimators=50, max_depth=4)；3-fold cross-validation accuracy
- 子取樣 100k bars，固定 seed=0

## §2 單特徵 MI 結果

| Broadcast feature × source TF | n | MI | vs 1MIN baseline 0.0135 |
|---|---:|---:|:---:|
| **Hurst_100_6h** | 687,639 | **0.0378** | **2.80×** |
| Open_Position_vH100_1D | 687,639 | 0.0366 | 2.71× |
| BB_Width_HLC3_20_1D | 687,639 | 0.0316 | 2.34× |
| BB_Width_50_12h | 687,639 | 0.0311 | 2.30× |
| MS_Range_240_12h | 687,639 | 0.0299 | 2.21× |
| Skew_State_20_1D | 687,639 | 0.0270 | 2.00× |
| MS_Range_1440_1D | 687,639 | 0.0209 | 1.55× |
| Skew_HLC3_State_100_6h | 687,639 | 0.0191 | 1.41× |
| Regime_VolHigh_20_1D | 687,639 | 0.0100 | 0.74× |
| BB_Position_HLC3_20_1D | 687,639 | 0.0016 | 0.12× |
| Autocorr_HLC3_State_50_1D | 687,639 | 0.0005 | 0.04× |

詳見 [broadcast_mi_D60_valid.tsv](./broadcast_mi_D60_valid.tsv)。

**觀察**：
- 8 個 features MI ≥ 0.019（集群）；最高 0.038
- 2 個 features 失效（Autocorr / BB_Position 1D broadcast）—— 可能是 broadcasting + shift 丟太多訊號
- 沒有任何單特徵過 0.05 嚴格 Go 門檻
- 但 broadcast 整體與 1MIN baseline 形成清晰的 ~2× lift

## §3 Joint classifier 結果

### 3.1 Accuracy

| 方法 | n_features | 3-fold CV accuracy | lift vs majority baseline |
|---|---:|---:|---:|
| Majority class baseline | – | 0.5125 | – |
| V2 baseline only | 4 | 0.5183 ± 0.0007 | +0.58 pp |
| **broadcast only** | 8 | **0.5203 ± 0.0003** | **+0.78 pp** |
| V2 + broadcast | 12 | **0.5243 ± 0.0015** | **+1.18 pp** |

詳見 [broadcast_joint_classifier.tsv](./broadcast_joint_classifier.tsv)。

### 3.2 個別 MI（在 joint feature pool 中）

| feature | MI |
|---|---:|
| **Hurst_100_6h** | **0.0336** |
| BB_Width_50_12h | 0.0312 |
| Open_Position_vH100_1D | 0.0292 |
| MS_Range_240_12h | 0.0277 |
| BB_Width_HLC3_20_1D | 0.0251 |
| Skew_State_20_1D | 0.0244 |
| MS_Range_1440_1D | 0.0158 |
| Skew_HLC3_State_100_6h | 0.0119 |
| BB_Position_100 (V2) | 0.0092 |
| RSI_100 (V2) | 0.0084 |
| Regime_Quadrant_100 (V2) | 0.0076 |
| Regime_Trend_100 (V2) | 0.0000 |

SUM = 0.2241（如果各 features 完全獨立，joint MI 上限）。

### 3.3 三個關鍵發現

1. **broadcast-only > V2-only**: 0.78 pp > 0.58 pp。broadcast 在訊號量上**超越** 1MIN 原生 V2 baseline。
2. **V2 + broadcast 大致加成**: 1.18 pp ≈ 0.58 + 0.78 = 1.36 pp 的 87%。表示**broadcast 與 V2 在訊號維度上互補**（不是冗餘）。
3. **個別 MI 倒掛**: 所有 broadcast features 個別 MI 都高於 V2 features。其中 Hurst_100_6h (0.034) ≈ 4× RSI_100 (0.008)。Phase 1 結論「RSI_100 是 V2 中最強」在 1MIN 內成立，但 broadcast 引入了**全新的更強訊號維度**。

## §4 為何 Conditional Go 而非嚴格 Go

| 利好 | 隱憂 |
|---|---|
| 8 個 features MI ≥ 0.019，集群在 0.02–0.04 | 無單一 feature 過 0.05 |
| broadcast-only 已比 V2-only 強 | 1.18 pp accuracy lift 在 RL 訓練中可能被 noise 淹沒 |
| broadcast 與 V2 互補（非冗餘）| Phase 2 aux head 設計門檻原本是 single MI ≥ 0.3，現在距離仍遠 |
| 1MIN 訓練資料 1.6M bar 量大 | regime instability（L-MO05-rev 提到的 train/test sign flip）在 1D 來源 features 上仍存在 |

**綜合判斷**：訊號量級從 0.013 推到 0.04（單特徵）/ 1.18 pp（multi-feature），這在 1MIN 上是顯著進步，但離「足以讓 RL agent 達 CAGR > 0」仍有距離。

→ **Phase 2'(b) 整合值得做**（理由：可量化 lift + 1.6M data + 互補訊號維度）；但**不應當作 silver bullet**——同時準備 (2c) 外部資料作 fallback。

## §5 Phase 2'(b) 整合計畫（已修訂）

### 5.1 範圍縮減

從原計畫 11 個 broadcast features 縮減至 **9 個有效 features**（剔除 Autocorr_HLC3_State_50_1D 與 BB_Position_HLC3_20_1D，個別 MI < 0.02）：

| Source TF | Feature | 個別 MI |
|---|---|---:|
| 6H | Hurst_100 | 0.034 |
| 12H | BB_Width_50 | 0.031 |
| 1D | Open_Position_vH100 | 0.029 |
| 12H | MS_Range_240 | 0.028 |
| 1D | BB_Width_HLC3_20 | 0.025 |
| 1D | Skew_State_20 | 0.024 |
| 1D | MS_Range_1440 | 0.016 |
| 6H | Skew_HLC3_State_100 | 0.012 |
| 1D | Regime_VolHigh_20 | 0.010 |

### 5.2 程式碼變更（worktree）

| 檔案 | 變更 | 估時 |
|---|---|---|
| `modules/processors/core/multi_tf_broadcast.py`（新）| `MultiTFBroadcastFeatures(BaseFeatureGroup)`：給定 source_TFs + feature_names，內部 resample → shift(1) → ffill broadcast | 1 天 |
| `modules/params.py` `DataConfig` 加 `enable_mtf_broadcast`, `mtf_broadcast_specs: list[tuple[str,str]]` | 0.5 天 |
| `modules/processors/realtime_dataprocessor_v3_mtf.py`（新）| V3 + MultiTFBroadcastFeatures，suffix `_v3_mtf` | 0.5 天 |
| `tools/process2npy.py` | 加 `v3_mtf` 分派 | 0.5 天 |
| `modules/load_data.py` `_resolve_npy_suffix` | 加 mtf case | 0.5 天 |
| `tools/mcts_oracle/oracle_analyzer_v3_mtf.py`（新）| 驗證 v3_mtf cache 的 oracle MI（鏡像 oracle_analyzer_v3） | 0.5 天 |
| 跑 process2npy + analyzer | 1 小時 | – |
| 寫 phase2b 完整報告 | 0.5 天 |
| **總計** | | **3 天** |

### 5.3 Leakage 紅線（再次強調）

- **每個 broadcast feature 必須 `.shift(1)` after resample**
- 否則 1MIN bar t 看到自己所在 1D 視窗的後續資訊
- 須有單元測試：對隨機 timestamp 驗證 `bar_t` 的 broadcast value == `last_completed_higher_TF_bar` 的 feature value

### 5.4 RL 整合 gate

完成 Phase 2'(b) 後：
1. 用 oracle MI 確認 v3_mtf cache 上的 MI ≥ 0.05（單特徵或 joint 都行）
2. 若達 → 啟用 Phase 2 aux value head（`enable_aux_value_head=True`，cdec978 已備好骨架），跑短訓比較 vs V3 baseline
3. 若仍 < 0.05 → 跳 Phase 2'(c) 外部資料源

## §6 對 baseline.md 補充

新增 L-MO08：

> **L-MO08**: Phase 2'(b) MVP broadcast 測試（不動 modules/processors/）顯示：1D/12H/6H top features broadcast 進 1MIN 後，best single MI = 0.0378（Hurst_100_6h，2.80× vs 1MIN baseline 0.0135），joint classifier V2+broadcast 12 features accuracy lift +1.18 pp vs majority。**broadcast-only > V2-only**（0.78 pp > 0.58 pp），證實 broadcast 不是 V2 訊號的重編碼，是新訊號維度。**Conditional Go** Phase 2'(b) 完整 processor 整合（worktree）。

## §7 結語

兩項驗證都未達原設計 `MI ≥ 0.05` 嚴格 Go 門檻，但量化證據（lift 倍率 + classifier accuracy + 互補性）足以支持下一步投資。Phase 2'(b) 整合進入 worktree。
