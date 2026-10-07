# 資料 Cache Pipeline 與 Layer 1 特徵診斷

> 文中以反引號標示的路徑一律以 repo 根為基準。總覽見 [`../README.md`](../README.md)。

## Layer 1 特徵診斷工具（`tools/feature_diagnostics/`）

`data_program.md` 訓練前的硬性 gate；亦可獨立執行做離線特徵分析。

| 工具 | 輸出 |
|------|------|
| `ic_analyzer.py` | Spearman IC + IR per (feature × horizon × split)，標記 `no_power` / `regime_flipped` / `strong_test` |
| `regime_split.py` | IC stratified by per-window MA × ATR 4 象限（重用 `core/regime_features.py`） |
| `info_loss.py` | clip_ratio + raw vs normalized 互資訊損失 |
| `run_all.py` | 一次跑完上面三個，產出 `autoresearch/feature_diag/{config}/feature_diag_report.md` |

> 內部一律以 `force_raw=True` 載入 `Datas/{SYMBOL}_{FREQ}_raw.npy`，避免讀到已處理 cache 後重複處理。

執行範例：
```bash
uv run python tools/feature_diagnostics/run_all.py \
  --config configs/btcusdt_1min.yaml --data.processor_version v2
```

## 資料 Cache Pipeline（版本研究子專案）

`tools/process2npy.py` 依 `(enable_data_process, processor_version, enable_data_volume)` 分派輸出：

| `enable_data_process` | `processor_version` | `enable_data_volume` | 輸出檔名 | 用途 |
|---|---|---|---|---|
| false | — | false | `{SYMBOL}_{FREQ}_raw.npy` | raw OHLC（process2npy 自身與 Layer 1 診斷讀入） |
| false | — | true | `{SYMBOL}_{FREQ}_OHLCV.npy` | raw + Volume 欄（Layer 1 診斷 Volume 相關特徵） |
| true | v1 | — | `{SYMBOL}_{FREQ}.npy` | V1 processed cache（既有檔名相容） |
| true | v2 | — | `{SYMBOL}_{FREQ}_v2.npy` | V2 processed cache（每 trial 覆蓋；Phase B 訓練讀此檔） |
| true | v3 | — | `{SYMBOL}_{FREQ}_v3.npy` | V3 processed cache（每 trial 覆蓋；Phase B 訓練讀此檔） |
| true | v3_mtf | — | `{SYMBOL}_{FREQ}_v3_mtf.npy` | V3 + MTF broadcast processed cache |
| true | v4 | — | `{SYMBOL}_{FREQ}_v4.npy` | V4 processed cache（Layer-1 IC/MI 研究用） |
| true | v5 | — | `{SYMBOL}_{FREQ}_v5.npy` | V5 全聯集 processed cache（訓練就緒母體） |

對應 `modules/load_data.py` 的 `_resolve_npy_suffix()`：依 hp 自動選 suffix；可用 `load_stocks(force_raw=True)` 強制讀 `_raw`（`enable_data_volume=true` 時為 `_OHLCV`；`process2npy.py` 與 Layer 1 工具用此）。每個 npy 配對 per-file `{stem}.txt` 欄位清單，fallback 到 `processed_columns.txt`。

## Autoresearch `data_program.md` 的 Phase A/B 解耦

> `data_program.md` 的 Phase A/B 解耦：`{PV}`（v2/v3）探索參數只在 Step 3.5（`process2npy.py`）materialize 為 `Datas/{SYMBOL}_{FREQ}_{PV}.npy`；Phase B 訓練命令僅透過 `--data.processor_version {PV}` 引用 cache，不帶 data 探索參數。Phase B 的 PPO/Network/Feedback 參數從 `autoresearch/baseline.md`「§A 冠軍參數」整合（各 config 冠軍參數、飽和軸、Lesson 索引的唯一彙整來源）。`{PV}` 在 campaign 啟動時固定。
