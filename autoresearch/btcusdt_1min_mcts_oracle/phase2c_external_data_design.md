# Phase 2'(c) Design Document — External Data Sources

> 平行於 Phase 2'(b) processor 整合準備。若 (b) 整合後 RL 訓練未達 CAGR > 0，
> 立即啟動本文件描述的 pipeline，引入「**第二、第三類訊息流**」並做完整 IC 分析。
> 產出時間: 2026-05-30。

## §0.1 資料來源約束（必讀）

> **2026-05-30 用戶確認**：當前 `Datas/BTCUSDT_1min_raw.npy` 與所有歷史 cache **只有 `Date + OHLCV` 欄位**。
> 所有外部資料（funding rate / OI / Long-Short / basis / order book / on-chain）**完全不在現有資料庫中**，
> 必須透過獨立的 collector pipeline 從外部 API 抓取後另存。

### 直接影響

| 階段 | 是否受影響 |
|---|:---:|
| Phase 1 oracle DP | ✗ 純 OHLC 即可 |
| Phase 2'(a) cross-TF + V3 | ✗ V3 features 純 OHLC 衍生 |
| Phase 2'(b) multi-TF broadcast | ✗ 仍是 OHLC 衍生（高 TF features 從 1MIN OHLC resample 計算） |
| **Phase 2'(c) external data**（本文件） | ✓ **必須先建立 collector pipeline** |

### Pipeline 啟動順序

```
1. tools/external_data/binance_collector.py（新模組）
   ↓ fetch from Binance Perp REST API
2. Datas/external/BTCUSDT_funding_rate.parquet
   Datas/external/BTCUSDT_oi_5m.parquet
   Datas/external/BTCUSDT_long_short_5m.parquet
   ↓
3. modules/processors/core/external_features.py（新 feature group）
   ↓ time-align + broadcast to base TF
4. modules/processors/realtime_dataprocessor_v3_mtf_ext.py（V3 + MTF + External）
   ↓ generate via process2npy
5. Datas/BTCUSDT_1min_v3_mtf_ext.npy（最終 cache）
```

→ **collector 與 V3_MTF_EXT processor 是兩個獨立模組**；外部 parquet 一次抓完可重複使用。

---

## §0.2 動機與假設

Phase 1 與 Phase 2'(a/b) 確認：
- 1MIN OHLC features ceiling 在 MI ~0.04（Phase 2'(b) broadcast 後）
- 1MIN OHLC + 多 TF broadcast 仍是 information 同一族群——**全部來自價格序列本身**
- 若 RL 在 Phase 2'(b) 後仍未達標，必須引入**根本不同性質的訊息流**

「**訊息流分類**」（per autoresearch 討論脈絡）：

| 類別 | 來源 | 涵蓋 |
|---|---|---|
| **第一類** | BTC OHLC（含 Volume）| Phase 1 至 Phase 2'(b) 全部處理過 |
| **第二類** | BTC 衍生品/微結構 | Funding rate, OI, basis, order book, CVD |
| **第三類** | 跨資產/總經 | BTC dominance, DXY, SPX, on-chain, sentiment |

本文件聚焦**第二類**，必要時延伸第三類。

## §1 候選資料源（按 alpha 確定性 × pipeline 成本排序）

| # | 來源 | granularity | API 取得難度 | 已知 alpha | 預期 oracle MI lift |
|---|---|---|:---:|---|:---:|
| **1** | **Binance Perp Funding Rate** | 8h | ★ 公開 REST，免費 | 多方擁擠 → 短期反轉 | 高 |
| **2** | **Open Interest** (Binance Perp) | 5min ~ 1H | ★ 公開 REST | OI 變化 × 價格方向 → 部位變動 | 中高 |
| **3** | **Spot-Perp Basis** | 1min | ★★ 同步抓 spot + perp 兩條 stream | 高 basis = 槓桿擁擠，反轉 prior | 高 |
| **4** | **Long/Short Account Ratio** (Binance, 大戶 vs 散戶) | 5min | ★ 公開 REST | 大戶 vs 散戶 divergence | 中 |
| **5** | **Liquidation Heatmap** (Binance forced liquidations) | tick → 1min | ★★ 需 WebSocket | 大型清算前 cascading 反轉 | 高短期 |
| 6 | CVD (cumulative volume delta, aggressor side) | tick → 1min | ★★★ tick 資料量大 | 真實買賣壓力流向 | 高 |
| 7 | Order Book L2 Imbalance | tick | ★★★★ WebSocket + 儲存挑戰 | 微結構，極短期 | 中短期 |

**Phase 2'(c) 優先順序**（按 ROI）：先做 #1, #2, #4（公開 REST，整合最容易），再評估 #3 / #5。

### 1.1 #1 Funding Rate（最高優先）

- **API**: `https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&startTime=...&endTime=...&limit=1000`
- **回傳**: `{symbol, fundingRate, fundingTime}` per 8h
- **歷史涵蓋**: 2019-09 起；2017-08 ~ 2019-09 無資料（會影響 train 段早期）
- **alpha 機制**:
  - `fundingRate > 0` = 多方付資金費 = 多方擁擠 → 短期反轉勝率 ↑
  - `|fundingRate|` percentile rank 在 historical 視窗 → 擁擠程度
- **broadcast 進 1MIN**: `.shift(1)` 後 ffill；每 1min bar 帶上「最近一次已結算的 funding rate」
- **新增 features 候選**:
  - `funding_rate_curr`: 當前 8h funding rate
  - `funding_rate_pct_rank_30d`: 過去 30 天 funding rate 百分位
  - `funding_rate_z_30d`: z-score
  - `time_to_next_funding_min`: 距離下次結算分鐘數（agent 已知排程）
  - `funding_rate_cumsum_24h`: 過去 24h 累積（3 次結算）

### 1.2 #2 Open Interest 變化

- **API**: `https://fapi.binance.com/futures/data/openInterestHist?symbol=BTCUSDT&period=5m`
- **回傳**: per 5min OI 與 sumOpenInterestValue（USD-denominated）
- **歷史涵蓋**: 2020-08 起；早期空白
- **alpha 機制**:
  - OI ↑ + 價 ↑ = 真實買盤（新部位）
  - OI ↓ + 價 ↑ = 空頭回補（非新需求）
  - **方向 × OI 變化 = 部位本質**
- **新增 features 候選**:
  - `oi_value`: 當前美元計價 OI
  - `oi_pct_change_1h`, `oi_pct_change_24h`
  - `oi_x_return_1h`: OI 變化 × return 同向 = 真實買賣壓
  - `oi_pct_rank_30d`

### 1.3 #4 Long/Short Account Ratio

- **API**: `https://fapi.binance.com/futures/data/topLongShortAccountRatio?symbol=BTCUSDT&period=5m`
- **回傳**: 大戶 long/short account ratio per 5min
- **歷史涵蓋**: 2020-08 起
- **alpha 機制**: 大戶與散戶 positioning divergence = 反向 signal
- **features**: `long_short_ratio`, `long_short_z_30d`, `long_short_minus_retail_ratio`

## §2 Pipeline 設計

### 2.1 資料抓取

```python
# tools/external_data/binance_collector.py（新）
class BinanceFundingCollector:
    """抓 Binance Perp funding rate，逐 batch 1000 個 records。"""
    def fetch_range(start: datetime, end: datetime) -> pd.DataFrame:
        # 分批 REST 抓取（rate limit 2400/min），落地為 parquet
        ...

class BinanceOICollector: ...
class BinanceLongShortCollector: ...
```

**儲存路徑**: `Datas/external/BTCUSDT_funding_rate.parquet`、`..._oi_5m.parquet` 等。

### 2.2 時間軸對齊（關鍵）

所有 1MIN cache 必須對齊到統一的 timestamp index。外部資料有不同 granularity：

| 來源 | 原 granularity | 對齊到 1MIN 方式 |
|---|---|---|
| Funding rate | 8h | `.shift(1).reindex(1MIN_index, method='ffill')` — 同 Phase 2'(b) |
| OI 5min | 5min | 同上，每 5min bar 廣播到後續 5 個 1MIN |
| Long/Short 5min | 5min | 同上 |

**Leakage 紅線**（同 Phase 2'(b)）：
- funding rate 在 `funding_time` 才知道結果；`bar_t` 只能看 `funding_time < bar_t` 的值
- OI 在 5min bar 結束時 reported；`bar_t` 只能看 `oi_time < bar_t` 的值
- 一律 `.shift(1)` after resample，避免「自己這一根 5min 還沒結束就看到 OI」

### 2.3 缺失值處理

| 來源 | 涵蓋起始 | 之前缺失策略 |
|---|---|---|
| Funding | 2019-09 | 2017-08 → 2019-09 段缺失：填 0（中性 funding） + flag column `funding_available=0` |
| OI | 2020-08 | 同上 |
| Long/Short | 2020-08 | 同上 |

**Train 段（2017-08-17 → 2020-09-09）大部分外部資料缺失**——這影響訓練可用樣本。
**Valid 段（2020-09-09 → 2022-01-01）幾乎全有**。
**Test 段（2022-01-01 →）全有**。

→ 評估 Phase 2'(c) 的策略：**主要驗證在 valid + test 段，train 段 fallback 為現有 1MIN-only**？或 train 段也用部分資料？

### 2.4 整合進 dataprocessor

新 processor: `realtime_dataprocessor_v3_ext.py`（V3 + MTF + External）
- 沿用 V3 + MTF broadcast 結構
- 新增 `ExternalFeatures(BaseFeatureGroup)` 子模組讀外部 parquet 並做 broadcast
- DataConfig 加 `enable_external_features: bool` flag

## §3 IC + MI 分析設計（與 Phase 2'(a/b) 同框架）

### 3.1 跨 TF IC 分析

對外部資料源同樣做 cross-TF IC 分析（鏡像 [phase2a_multi_tf_full_features_ic.md](./reports/phase2a_multi_tf_full_features_ic.md)）：

- 對每個外部 feature × 多個 forward horizon × train/valid/test split
- 取 max |IC_test|
- 對比 1MIN OHLC features 的 |IC|

```python
# tools/mcts_oracle/external_features_ic_analyzer.py（新，鏡像 multi_tf_full_features_ic.py）
# Per TF: load OHLC + load external features → align timestamps → compute IC × horizons
```

### 3.2 oracle MI 分析

- 用 Phase 1 D60 valid oracle parquet（已有，1MIN best_target_flat 為 ground truth）
- 加 external features 廣播 → MI per feature × best_target
- 鏡像 [phase2b_mvp_decision.md](./reports/phase2b_mvp_decision.md) 的單特徵 + joint classifier 兩階段

### 3.3 Go/NoGo 門檻

| 階段 | 標準 |
|---|---|
| 單一 external feature MI | ≥ 0.05（嚴格 Go） |
| 邊界 | 0.025–0.05 → 進 joint test |
| Joint V2 + broadcast + external 12+ features | accuracy lift ≥ +2.0 pp vs majority（vs 現在 1.18 pp）|
| 若都過 | 整合進 Phase 2 aux head 跑 RL |

## §4 時程估計

| 階段 | 工作項 | 估時 |
|---|---|---|
| Phase 2'(c)-1 | Binance collector for funding/OI/LS ratio | 2 天 |
| Phase 2'(c)-2 | 時間軸對齊 + 缺失值處理 + 落地 parquet | 1 天 |
| Phase 2'(c)-3 | 外部 features IC + MI 分析 + 報告 | 1 天 |
| Phase 2'(c)-4 | dataprocessor 整合（如分析通過）| 2 天 |
| **總計** | | **6 天** |

→ **平行於 Phase 2'(b) 進行**：本文件先寫 design，待 Phase 2'(b) 完成後若 RL 沒過再啟動實作。

## §5 Open Questions

| ID | 問題 |
|---|---|
| OQ-21 | Funding rate 在 train 段缺失 60%（2017-08 ~ 2019-09），是否限制研究範圍到 valid+test？或用 `funding_available` flag 讓 RL 自己學「無 funding 時行為」？ |
| OQ-22 | Binance Perp 與 spot 的 basis 對 1MIN 的 IC？需 1min spot price feed（另一條 stream） |
| OQ-23 | 若外部資料 MI 仍 < 0.05，是否進第三類（跨資產 / 總經）？BTC dominance 與 DXY 是否可行？ |
| OQ-24 | 加入 funding rate 的 RL agent 必須學「funding 結算前後行為差異」——目前 env 是否能正確模擬 funding 結算（每 8h 部位扣費）？ |

## §6 與 Phase 1 系列的關係

| 階段 | 角色 | 狀態 |
|---|---|---|
| Phase 1 | oracle DP 上限驗證 | NoGo（features 不足） |
| Phase 2'(a) v3 / cross-TF / 1D oracle | 1MIN ceiling 是取樣率問題，不是變換能力問題 | 結案 |
| **Phase 2'(b)** | 多 TF broadcast 進 1MIN | **進行中**（worktree mcts_oracle_phase2b） |
| **Phase 2'(c)（本文件）** | 外部資料補強 | **待 (b) 結果觸發** |

## §7 變更日誌

| 日期 | 變更 | 觸發 |
|---|---|---|
| 2026-05-30 | 初版建立 | Phase 2'(b) MVP Conditional Go；用戶要求平行準備 fallback |
