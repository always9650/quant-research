# Tier 1 外部資料模態 — 取得能力 + oracle-MI Gate（L-MO16 roadmap）

_Generated: 2026-06-03_

L-MO16 結案 roadmap Tier 1 = 引進「OHLCV 推導不出」的新資料模態，**先離線過 oracle-MI gate（~0.05–0.1）才進 RL**。本報告執行該 gate。

## §1 Binance 資料模態取得能力（實證）

工具 `tools/external_data/binance_capability_probe.py`（key 經 python-dotenv 載入、僅用於簽章、值不外洩）。

| 模態 | 端點 | 起始 | 覆蓋研究期? | 結論 |
|------|------|------|:---:|------|
| basis / 溢價指數 | `premiumIndexKlines` | 2019-12 | valid+test ✅ | **可得**（已抓 2.82M rows） |
| mark / index price | `mark/indexPriceKlines` | 2019-12 | ✅ | 可得（basis 組成） |
| **taker 買賣失衡** | `klines` 第9欄 (taker buy vol) | spot **2017** / perp 2019-09 | 全期 ✅ | **可得**（order-flow，已抓 4.04M rows） |
| funding rate | `fundingRate` | 2019-09 | ✅ | 已有；冗餘（L-MO10） |
| aggTrades | `aggTrades` | startTime 可回填 | ✅ | 可得但 tick 級巨量 |
| **Open Interest 歷史** | `futures/data/openInterestHist` | — | ❌ | **不可得**：startTime=2020 回 HTTP 400（僅 ~30 天） |
| Long/Short ratios（全部） | `futures/data/*LongShort*` | — | ❌ | 同上 400 |
| **真 L2 depth** | `depth` | — | ❌ | 只有即時 snapshot，無 startTime |

> **API key 不解鎖歷史**：簽章測試 futures/spot 皆 HTTP 200（key 有效、具權限），但 OI/LS/L2 的歷史限制是**端點 retention 層級**，認證無法繞過。`data.binance.vision` bulk dump 在本環境**沙箱封鎖**（HTTP 000）。

## §2 oracle-MI Gate 結果

gate = MI(feature, oracle 最優方向 argmax(V_short,V_flat,V_long))，用快取 DP 解 `oracle_signals/BTCUSDT_1min_D120_{split}.parquet`。
參考線：OHLCV features-MI baseline **0.0135**；嚴格 gate **0.05**；forward-IC ceiling **0.0577**。

### 2.1 Basis（`basis_oracle_gate.py` → [tsv](../../feature_diag/btcusdt_1min/basis_oracle_gate.tsv)）

| | max oracle-MI | max \|fwd IC\| | 判定 |
|---|---:|---:|---|
| valid+test | **0.0004** (basis_chg) | 0.0400 (basis_z, < ceiling) | **NoGo** |

basis 對 oracle 方向幾乎零 MI；fwd-IC 跨 split 衰減（train −0.046 → test −0.010，不穩健）。**與 funding 冗餘 L-MO10 一致**（premium 與 funding 同源耦合）。

### 2.2 Taker order-flow（`taker_flow_oracle_gate.py` → [tsv](../../feature_diag/btcusdt_1min/taker_flow_oracle_gate.tsv)）

| | max oracle-MI | max \|fwd IC\| | 判定 |
|---|---:|---:|---|
| valid+test | **0.0020** (ti_240/test) | 0.0414 (netflow_240/test, < ceiling) | **NoGo** |

`netflow` 三 split 呈**穩定負 IC**（淨主動買 → 略低 forward return，流動性取用逆向效應，方向穩定）——但量級 0.04 < 0.0577 且 oracle-MI≈0，**不足過 gate**。

## §3 結論（Tier 1 免費路徑窮盡）

- **此環境唯二可免費全歷史取得的新模態（basis、taker order-flow）皆未過 oracle-MI gate**（≈0，遠低於 0.05；fwd-IC 皆 < OHLCV ceiling 0.0577）。
- 能帶更多方向訊號的模態（**真 L2 depth、OI**）**免費不可得**（端點 retention + 沙箱封鎖；API key 無法解鎖歷史）。
- **未啟動任何 RL 訓練**（gate 未過，遵守 L-MO16 紀律）。

### 突破點 = 需使用者決策（採購）
唯一未排除的路徑是**付費歷史檔**：
- **L2 / order-book**：Tardis.dev、Kaiko、CoinAPI（historical L2/trades）
- **OI / 衍生品定位**：Glassnode、CryptoQuant、Coinglass（historical OI / 多空 / 清算）

取得後重跑本 gate（threshold ≥ ~0.1）才值得投 RL。否則 BTC perp 維持 L-MO16 結構性 NoGo。

可重用資產：`binance_capability_probe.py`（模態盤點）、`fetch_premium_index` / `fetch_spot_klines_taker`（collector）、`basis_oracle_gate.py` / `taker_flow_oracle_gate.py`（oracle-MI gate 範本，換 parquet 即可測新模態）。
