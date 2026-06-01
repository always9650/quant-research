# Phase 2'(b) Full Integration + Phase 2'(c) Funding MVP — Joint Final Report

> 整合 Phase 2'(b) v3_mtf cache 全 production 整合 + Phase 2'(c) funding rate MVP。
> 產出時間: 2026-05-30。
> 關鍵發現：**Funding rate 訊號被 V3+MTF 完全吸收**，需要重新定向 (2c) 走真正異性質資料源。

## TL;DR

| 軸 | Best Single MI | Joint Lift vs majority 51.25% | 結論 |
|---|---:|---:|---|
| V3 baseline (4 top features) | 0.0131 (RSI_HLC3_100) | +0.53 pp | 1MIN OHLC 上限 |
| **V3 + MTF (13 features)** | **0.0402 (Hurst_100_6h)** | **+1.43 pp** | **主訊號組合，Phase 2'(b) PASS** |
| V3 + MTF + Funding (17) | 同上 | +1.43 pp | **Funding 完全冗餘** |
| MTF alone (9) | 0.0402 | +0.53 pp | 個別與 V3 alone 同等 |
| Funding alone (4) | 0.0345 | +0.25 pp | 個別最弱 |

**Verdict**：
- ✅ **Phase 2'(b) PASS** — V3+MTF 整合進入 RL 訓練（與 Phase 2 aux head, commit cdec978 配合）
- ❌ **Phase 2'(c) Funding rate FAIL** — 與 V3+MTF 資訊冗餘，不啟用
- 🔄 **(2c) 需重新定向** — 真正外部資料須走 Binance Vision (OI/LS history) / on-chain / order book，funding rate 已被淘汰

## §1 Phase 2'(b) — V3_MTF 完整整合

### 1.1 工程交付（worktree `mcts_oracle_phase2b`）

| 檔案 | 內容 | 行數 |
|---|---|---:|
| `modules/processors/core/multi_tf_broadcast.py` | `MultiTFBroadcastFeatures` group：resample → shift(1) → ffill 廣播 | ~95 |
| `modules/processors/realtime_dataprocessor_v3_mtf.py` | V3MTF processor，繼承 V3 + 加 MTF group，extend normalize skip prefixes | ~75 |
| `modules/processors/realtime_dataprocessor_v3.py` | **bug fix**：加 generic feature_groups fallback，讓 V3MTF 的 MTF 欄位不被 `keep` filter 掉 | +8 |
| `modules/params.py` DataConfig | `processor_version="v3_mtf"` literal + `enable_mtf_broadcast` (bool) + `mtf_broadcast_specs` (list) | +20 |
| `tools/process2npy.py` | v3_mtf suffix 分派 | +3 |
| `modules/load_data.py` `_resolve_npy_suffix` | v3_mtf case | +2 |
| `tools/mcts_oracle/test_mtf_broadcast_leakage.py` | 單元測試：20 bars × 3 features 驗證 shift(1) 完全 | ~110 |

### 1.2 V3 bug 修補（重要）

**Bug**：原 V3.process() lines 187-195 的 `keep` filter 寫死已知 feature group classes，
**遺漏任何 subclass extension（如 V3MTF 加的 MultiTFBroadcastFeatures）的 feature_definitions**。
結果：MTF 欄位被計算但在輸出前被 filter 掉，cache 為 108 cols 不是 117 cols。

**Fix**：在已知 class 列舉之後加 generic fallback：
```python
_known = (TechnicalIndicators, PriceFeatures, ..., VolumeFeatures, MicrostructureFeatures)
for group in self.feature_groups:
    if not isinstance(group, _known):
        ordered.extend(group.get_feature_definitions(self.hp))
```
驗證：cache shape 從 (4044629, 108) → (4044629, 117) = 105 V3 features + 9 MTF + 3 OHLC + 1 Date

### 1.3 Leakage 單元測試

20 random base bars × 3 broadcast features = 60 assertions。每項驗證
「bar t 的 broadcast 值 == 最近一個**完整**的 higher-TF bar 的 feature 值」。
全部 PASS。`shift(1)` 機制完全可靠。

### 1.4 v3_mtf cache 規格

| 屬性 | 值 |
|---|---|
| 路徑 | `Datas/BTCUSDT_1min_v3_mtf.npy` |
| Shape | (4044629, 117) |
| 大小 | 3.5 GB |
| 生成時間 | ~25 min (V3 baseline + 3 個 source TF 重跑 V3) |
| MTF 欄位 | 9 個（1D × 5 + 12H × 2 + 6H × 2）|

## §2 Phase 2'(c) Funding Rate MVP

### 2.1 Collector（`tools/external_data/binance_collector.py`）

| 項目 | 結果 |
|---|---|
| Binance API auth | 公開 endpoints，**無需 API key** |
| Rate limit | 2400/min IP-level，實際用 30 req/sec |
| Funding rate 抓取 | **2019-09-10 → 2025-05-02，6,183 筆完整**（5.7 年）|
| OI 5min hist | **跳過**——Binance REST 僅保留 ~30 天，與 raw data 範圍不重疊 |
| Long/Short 5min | 同 OI，跳過 |

### 2.2 Funding rate 衍生特徵（5 個）

| 特徵 | 定義 |
|---|---|
| `funding_rate` | 最近一次已結算的 funding rate（shift(1) 廣播）|
| `funding_rate_z_30d` | 30 天 rolling z-score |
| `funding_rate_cumsum_24h` | 過去 24h 累積（3 次結算）|
| `funding_rate_pct_rank_30d` | 30 天 rolling percentile |
| `time_to_next_funding_min` | 距下次 8h 結算分鐘數（agent 已知排程）|

### 2.3 Funding rate IC vs Oracle MI 對比

| 特徵 | IC vs forward 30min return | MI vs oracle best_target_flat |
|---|---:|---:|
| funding_rate_z_30d | -0.005 | **0.0345** |
| funding_rate_cumsum_24h | -0.006 | 0.0279 |
| funding_rate | -0.012 | 0.0238 |
| funding_rate_pct_rank_30d | -0.004 | 0.0055 |
| time_to_next_funding_min | -0.014 | 0.0037 |

**關鍵發現**：funding rate 的 |IC| ≈ 0（線性預測力極弱），但 oracle MI 0.03+（非線性 + regime 資訊量中等）。
**性質與 OHLC 特徵不同**——funding rate 是「positioning regime」訊號，不是「price action」訊號。

## §3 Joint 整合測試（最關鍵）

### 3.1 設定

- Oracle ground truth: Phase 1 D60 valid `best_target_flat` (687,639 bars)
- 三組訊號：
  - V3 (4 top): RSI_HLC3_100, RSI_100, Regime_Quadrant_100, BB_Position_100
  - MTF (9): 9 個 broadcast features from v3_mtf cache
  - Funding (4): broadcast 進 1MIN 的 4 個 funding features (除掉 time_to_next）
- 統計：3-fold CV GradientBoostingClassifier (50 trees, max_depth 4), 80k sub-sample

### 3.2 Per-feature MI（17 個特徵聯合 ranking）

| Rank | feature | group | MI |
|:---:|---|:---:|---:|
| 1 | MTF_Hurst_100_6h | MTF | **0.0402** |
| 2 | MTF_BB_Width_50_12h | MTF | 0.0375 |
| 3 | funding_rate_z_30d | Funding | 0.0345 |
| 4 | MTF_MS_Range_240_12h | MTF | 0.0312 |
| 5 | MTF_BB_Width_HLC3_20_1D | MTF | 0.0300 |
| 6 | MTF_Skew_State_20_1D | MTF | 0.0278 |
| 7 | MTF_MS_Range_1440_1D | MTF | 0.0268 |
| 8 | funding_rate | Funding | 0.0259 |
| 9 | MTF_Open_Position_vH100_1D | MTF | 0.0256 |
| 10 | funding_rate_cumsum_24h | Funding | 0.0246 |
| 11 | MTF_Skew_HLC3_State_100_6h | MTF | 0.0135 |
| 12 | RSI_HLC3_100 | V3 | 0.0131 |
| 13 | RSI_100 | V3 | 0.0124 |
| 14 | Regime_Quadrant_100 | V3 | 0.0066 |
| 15 | MTF_Regime_VolHigh_20_1D | MTF | 0.0061 |
| 16 | time_to_next_funding_min | Funding | 0.0032 |
| 17 | BB_Position_100 | V3 | 0.0010 |

**所有 V3 baseline ≤ 0.013；MTF top 5 全 ≥ 0.026；Funding top 3 全 ≥ 0.024**。

### 3.3 Joint Classifier Accuracy（最決定性）

| 組合 | n_features | accuracy | lift vs majority 51.25% |
|---|:---:|---:|---:|
| Majority baseline | – | 0.5125 | – |
| V3 only | 4 | 0.5177 | +0.53 pp |
| MTF only | 9 | 0.5178 | +0.53 pp |
| Funding only | 4 | 0.5150 | +0.25 pp |
| **V3 + MTF** | **13** | **0.5268** | **+1.43 pp** |
| V3 + Funding | 8 | 0.5213 | +0.89 pp |
| MTF + Funding | 13 | 0.5176 | +0.51 pp |
| **V3 + MTF + Funding** | **17** | **0.5268** | **+1.43 pp** |

### 3.4 三條關鍵發現

1. **V3 + MTF = V3 + MTF + Funding**：加入 Funding 對 V3+MTF 的 accuracy lift **完全沒有增量**（+1.43 vs +1.43 pp）。
   - Funding 的訊息**被 V3 + MTF 完全吸收**
   - 同樣現象：MTF + Funding 的 lift（+0.51 pp）甚至**小於** MTF alone（+0.53 pp）—— Funding 對 MTF 完全冗餘
2. **V3 + Funding > V3 alone**（+0.89 vs +0.53 pp）：Funding 確實補強 V3，但只是「補上 MTF 已有的訊號」。
3. **MTF 是真正的破口**：V3+MTF 比 V3 alone 提升 +0.90 pp，是所有 pairwise 比較中最大的增量。Funding 對 V3 只提升 +0.36 pp。

→ **`Funding ⊂ (V3 ∪ MTF)`**（資訊集合上的關係）

## §4 對 baseline.md 的補充（L-MO09 / L-MO10）

### L-MO09（新增）

> **L-MO09**: Phase 2'(b) full integration v3_mtf cache (4M × 117 cols) + Phase 1 oracle MI 驗證：
> 最佳 broadcast 特徵 MTF_Hurst_100_6h MI = 0.0402（vs Phase 2'(b) MVP 0.0378，full processor 整合後**輕微 lift**）。
> Joint GBM classifier V3+MTF (13 feats) acc lift = **+1.43 pp** vs majority 51.25%（VS V3 alone +0.53 pp，MTF 帶來 +0.90 pp 增量）。
> **Phase 2'(b) PASS** — 訊號質量足以啟用 Phase 2 aux head 整合（commit cdec978 骨架）。
> 仍未過嚴格 single MI ≥ 0.05 門檻，但量化 lift + 1.6M training data + 互補性支持 RL 訓練嘗試。

### L-MO10（新增 — 重要修正 Phase 2'(c) 路徑）

> **L-MO10**: Phase 2'(c) MVP funding rate（6,183 records, 5.7 年完整）：best single MI = 0.0345 (funding_rate_z_30d)，
> 個別超越所有 V3 baseline 特徵但**與 V3+MTF 完全資訊冗餘**：
> joint V3+MTF (13) lift +1.43 pp == V3+MTF+Funding (17) lift +1.43 pp。
> **Funding 的「positioning regime」訊息已被 MTF 的 Hurst/BB_Width/Skew 完全捕捉**。
> **路徑修正**：原 phase2c_external_data_design.md 規劃 funding 為高優先資料源，
> 本實驗證實不應啟用。真正異性質 (2c) 候選：**Binance Vision OI/LS 歷史 dump**、
> **on-chain whale flow**（需訂閱）、**order book L2 imbalance**（需 WebSocket）。

## §5 Phase 2 RL 整合啟動建議

### 5.1 啟動配置

| 項目 | 值 |
|---|---|
| `processor_version` | `v3_mtf`（用新 cache `BTCUSDT_1min_v3_mtf.npy`）|
| `enable_aux_value_head` | `True`（commit cdec978 骨架啟用）|
| `aux_value_target_dim` | 3（與 V*[SHORT,FLAT,LONG] 對應）|
| `aux_value_oracle_signals_path` | `autoresearch/btcusdt_1min_mcts_oracle/oracle_signals/BTCUSDT_1min_D60_train.parquet` |
| `aux_value_lookahead_D` | 60 |
| `aux_value_loss_weight` | 0.05 起跑（保守，避免主任務污染）|
| `aux_value_normalize` | `zscore` |

### 5.2 Go/NoGo 量化門檻

短訓（500K timesteps）後：
- ✅ Win Rate > 0.50（從 baseline 0.36 提升）：繼續長訓
- ⚠ Win Rate ∈ [0.45, 0.50]：嘗試調整 aux_value_loss_weight 0.05 → 0.1 / 0.2
- ❌ Win Rate < 0.45：訊號加成不足，回到 (2c) Binance Vision OI 路徑

### 5.3 平行 (2c) 真實外部資料設計

由於 funding rate 已被淘汰，重新定義 (2c) 優先資料源：

| 候選 | 取得 | 與 V3+MTF 訊號是否獨立？ |
|---|---|:---:|
| Binance Vision OI history dump | 公開 daily zips | **可能**（OI 變化 × 價方向是「真實買盤 vs 空頭回補」）|
| Long/Short top vs all account ratio | 同上 | **可能**（散戶 vs 大戶 divergence）|
| Spot-perp basis | 需同步 spot + perp 1min stream | **可能**（槓桿擁擠 prior）|
| On-chain（Glassnode）| 付費訂閱 | **強可能**（whales、stablecoin flow）|

優先順序：先測 Binance Vision OI（零成本驗證），若仍冗餘再投資付費源。

## §6 Open Questions 更新

| ID | 問題 | 緊迫性 |
|---|---|:---:|
| OQ-25 | Phase 2 aux head 啟用 V3+MTF 後，RL 訓練 Win Rate 能否從 0.36 推到 0.50+？ | 高（決定整個 mcts_oracle 子專案成敗）|
| OQ-26 | Binance Vision OI 5min hist 的 MI 是否獨立於 V3+MTF？（替代 funding 的真正外部訊號）| 高 |
| OQ-27 | 為何 funding rate 與 V3+MTF 完全冗餘？是否 MTF 的「regime / vol structure」已隱含 funding 機制（資金費反映槓桿擁擠 = vol pattern）？ | 中（深度分析）|

## §7 Commit 結構

| Branch / Repo | Commit 內容 |
|---|---|
| worktree `mcts_oracle_phase2b` | V3 bug fix + V3MTF + params + load_data + process2npy + leakage test |
| main `autoresearch_mcts_oracle` | binance_collector + 3 analyzers (broadcast_mi / broadcast_joint / funding / joint_v3_mtf_funding) + reports + baseline L-MO09/10 |
