# B 類 — B9：資料缺口 + train-test embargo（資料衛生，與 W1 連動）

> Config: `btcusdt_1min` ｜ 2026-06-06 ｜ Branch: `feat/bclass-ic-mi-features`
> gap 證據: `gap_fill_report.tsv` ｜ 工具: `tools/fill_data_gaps.py`

## 三子項結論

| 子項 | 結論 | 動作 |
|---|---|---|
| ① fixed-split train/valid purge | W1 已為 walk-forward 加 purge，fixed（預設路徑）無 → 補上 | ✅ code（預設 0 behavior-preserving）|
| ② 資料缺口 reindex/下載 | **35 缺口全為真實交易所停機，0% 可下載** | ✅ 實證後無動作（市場關閉、無資料）|
| ③ dev/test embargo | 純 config（`test_start_date > train_end_date`），W1 已決定不做 | 文件化、不預設啟用 |

## Split 結構（釐清 train_end==test_start）

[split_train_valid_test_data](../../../../modules/load_data.py#L465) / `_split_npy_by_date`：
```
train_full = Date < train_end_date(2022-01-01)   ← 開發集
test       = Date >= test_start_date(2022-01-01)
train = train_full[:70%]   valid = train_full[70%:]   ← valid = 開發集尾端 30%
```
train 用 `<`、test 用 `>=`，兩日期相等 = 相鄰無 gap、無重疊（不矛盾）。

## ① fixed-split purge（code）

- 新 config `fixed_purge_bars`（[params.py](../../../../modules/params.py)）：0=behavior-preserving / -1=auto max(window_sizes) / >0=指定。
- [load_data.py](../../../../modules/load_data.py) `_split_npy_by_date`（npy 主路徑）+ `split_train_valid_test_data`（DataFrame/SQL）：train 尾端砍 purge 列，留 train-end↔valid-start gap（mirror W1 `wf_purge_bars`）。
- smoke 驗證：purge=0 → train/valid 相鄰（行為不變）；purge=5 → train −5、gap 變大。預設 0 → 現行所有結果不變。

## ② 資料缺口 — 實證全為真停機（你的「下載補洞」點子）

`fill_data_gaps.py` 用 Binance **公開** klines（免 .env key，未讀取 .env）逐一查 35 缺口：

- 時區偵測：npy Date = **UTC**（offset 0，價格比對確認；先前手動探測誤用本地時間才誤判 UTC+8）。
- **35 缺口 Binance 全回 0 根 → 100% genuine_downtime，0% 可補**。總缺失 8632 分鐘（0.21%）。
- 邊界決定性驗證（2023-03-24 缺口）：缺口前 12:38 有資料、**缺口內 13:00 Binance 空**、缺口後 14:00 有資料 → 確為真停機（對應已知 Binance 2023-03-24 現貨停機事件）。
- 多數缺口集中 2017-2021 早期 Binance 維護窗。

→ **結論：缺口是合法市場關閉、無資料可下載或 reindex**。0.21% 影響極小；長窗特徵跨 35 個停機邊界視為連續屬可接受殘差。不做 gap-aware rolling 改造（成本 >> 0.21% 收益，且 RL per-bar step 不容插 NaN）。`gap_fill_report.tsv` 永久存證。

## ③ dev/test embargo（純 config）

現有 code 已支援：設 `test_start_date > train_end_date`，中間 bar 因 `<train_end` 與 `>=test_start` 皆不滿足而自動排除 = embargo。W1 OPEN-2 已決定 dev/test 不 embargo（test 最純、一次性 OOS），故**不預設啟用**，需要時純 config 即可。

## 影響

- 預設行為**完全不變**（fixed_purge_bars=0、embargo 不啟用）。提供 opt-in 能力與一致性。
- 屬資料切分/衛生，不改 reward 公式、不改特徵計算（B 類但非 IC 對比型）。

## B 類完結

B9 為 audit B 類最後一項。B1–B10 + 版本專屬（B1-HLC3、B4、B5）全數完成。
