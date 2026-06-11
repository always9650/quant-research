# uni_003 — 資料增量（私有雲 SQL → 2026-06-11）+ G1 延長段重驗

> 日期：2026-06-11　|　decision：**Keep（G1 維持 PASS；快速家族衰減被識別）**
> 工具：`tools/process2npy.py`（SQL 路徑）+ `resample_ohlcv.py`（已改全 `_OHLCV`）+ `tsmom_scan.py`
> 完整延長 grid：[uni_003_g1ext_grid.tsv](uni_003_g1ext_grid.tsv)（原 5 月版 grid 保留於 uni_002_g1_grid.tsv）

## 1. 結果一句話

universe9 由私有雲更新至 **2026-06-11**（+13.4 個月，含 alts4 全歷史 Volume）；G1 在延長資料上維持 PASS（55/66 過 gate），且新段裁決了 momentum 衰減疑慮的範圍：**衰減只發生在快速 lookback（L=72h），L≥168h 的中慢速家族 2026 H1 強勢恢復**。

## 2. 資料更新與 QA（全綠）

- 9 標的 `{S}_1min_OHLCV.npy` 全部重建（`process2npy --data.enable_data_process false --data.enable_data_volume true`，走 `load_data.get_crypto_n_kline`）：迄 2026-06-11 00:00、**alts4 首次有 Volume**、Volume 無 NaN。
- Overlap 一致性：新舊重疊段抽 2000 點 OHLC 比對（BTC/XRP/TRX/SOL），**max_rel_diff = 0**（同源無 revision）。
- 接縫（2025-05-02 00:00 前後）價格連續；新段（2025-05 之後）1min 網格**零缺口**。
- 27 個 resample cache 重建：1D bars BTC 3221 / 9 標的 pooled ≈ **25.2k symbol-days**。
- 舊檔封存 `Datas_archive_pre2026/`（**必須在 Datas/ 之外**，見 §5 陷阱）。

## 3. G1 延長段重驗（資料多 13.4 個月後 gate 是否還在）

| freq | breakeven 中位（5月版→延長版） | net@maker>0 | gate 過 |
|---|---|---|---|
| 1H | 63.9 → **57.0 bps** | 22/24 | 20（was 22） |
| 4H | 59.7 → **54.3 bps** | 22/24 | 21（was 21） |
| 1D | 90.5 → **79.4 bps** | 17/18 | 14（was 17） |

**G1 維持 PASS**；幅度小幅下修（新段稀釋）但量級不變，仍是 1min 成本牆（~2.5bps）的 20–160×。

### 衰減疑慮的裁決（uni_002 caveat ③）

uni_002 只看到 2025 年 1–4 月全面為負。補上 2025-05→2026-06 後，衰減**有結構、非全面**：

| combo（4H 主力 freq） | 2024 | 2025 全年 | 2026 H1 | fold4（最近 ~2.2y） | 判定 |
|---|---|---|---|---|---|
| L=168h H=4h | +40.7% | −6.9% | **+31.4%** | +7.9 bps | 健在 |
| L=336h H=24h | +93.1% | −11.1% | **+22.2%** | +38.1 bps | 健在 |
| 1D L=720h H=168h | +66.2% | −1.9% | +0.9% | +76.2 bps | 健在 |
| L=72h H=24h | +62.7% | −28.0% | **−15.6%** | +2.3 bps | 衰減 |
| L=72h H=4h | +71.0% | −35.7% | **−36.0%** | +0.1 bps | 衰減 |

結論：**快速 momentum（L=72h）在 2025–2026 結構性失效；L≥168h 家族健在**（2025 淺虧 → 2026 H1 反彈，%pos_years 90、%pos_sym 100 不變）。G2 的 TSMOM 特徵族應以 **L≥168h 為核心、L=72h 降權或當對照**。

## 4. 確認的協定（用戶 2026-06-11 裁示）

- Q1 主力 freq = **4H**（1D robustness / 1H sensitivity）✓
- Q2 split = rolling WF 鋪滿 dev；**最終 OOS = 2024-12-11 → 2026-06-11（最後 18 個月）一次性**。注意：G1/本報告為純規則統計（無擬合）曾掃過全歷史；G2 起所有模型擬合嚴格只在 dev。
- Q3 資料增量 = **已完成**（本報告）。
- Q4 G2 特徵 = 多尺度 TSMOM 訊號族 + vol-scaled returns（純 OHLC），multi-offset null + posCtrl harness。

## 5. 流程陷阱記錄（lesson 候選）

`load_data._search_roots()` 會掃 `Datas/` 的一層子目錄 → npy-first 連**封存子目錄**也會命中。本次把舊 `_OHLCV` 移到 `Datas/archive_pre2026/` 後跑 process2npy，core5 靜默讀回舊檔（shape 與舊檔完全一致才被抓到）。**封存/備份 npy 一律放 `Datas/` 之外**（已用 `Datas_archive_pre2026/`）。資料重建後必驗 shape/末日 against 來源 DB。
