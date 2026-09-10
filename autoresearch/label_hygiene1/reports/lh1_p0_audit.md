# lh1 P0 — 對帳 gate（分析前的硬性前置）

> `he` d1W60 × n ∈ {2,3,5,8} × κ ∈ {30,40,50} × 4 進場源 × F1–F4 × {train,valid}，由 S5/6b 原語**獨立重算**（不讀 cache 當輸入），再與三處凍結資產逐 bit 對帳。

## Gate 判定

| item | value |
|---|---|
| s5_base_bitwise | True |
| s5_base_cols | 56 |
| label_bitwise | True |
| label_cols | 672 |
| stats_rows_matched | 672 |
| stats_mismatched | 0 |
| construct_violations | 0 |
| good_segments | 580085 |
| PASS | True |

**判定：PASS**

## (i) S5 base 逐 bit（`Datas/s5_labels[_ext]_*` 欄 `he_W60_n*`）

| cache | n | cols | equal |
|---|---|---|---|
| ext | 2 | 8 | 8 |
| ext | 3 | 8 | 8 |
| ext | 5 | 8 | 8 |
| ext | 8 | 8 | 8 |
| frozen | 2 | 8 | 8 |
| frozen | 3 | 8 | 8 |
| frozen | 5 | 8 | 8 |

## (ii) 6b 教材路徑逐 bit（`Datas/s6b_labels[_ext]_*`）

| cache | cols | equal | max_bar_diff |
|---|---|---|---|
| ext | 384 | 384 | 0 |
| frozen | 288 | 288 | 0 |

## (iii) 凍結計數 TSV（`stage6b_label_stats[_ext].tsv`）

對上 **672** 列（依 fold×split×delta×arm），五個計數欄不符 **0** 列。

## 構造 assert（每個 good 段全量重驗）

| check | total |
|---|---|
| v_cost | 0 |
| v_mae | 0 |
| v_short | 0 |
| n_good | 580085 |

## 逐段時戳可得性與 1-min 對齊協定

- `Datas/s6b_trigs[_ext]_*` 欄位 = `(col, s, e, v, good, vio)`——**只有決策格索引，沒有 wall-clock，也沒有 R / MAE**。故本輪自行重算幾何並附時戳。
- 對齊協定：d1 決策格 ⇔ 1-min bar 一對一（`block_reduce(delta=1)` 恆等），格索引 `s` 的 wall-clock = `load_universe_ts` 的 `ts[s]`（tz-naive UTC，宇宙已 gap-zeroed，**索引連續但 wall-clock 可有缺口**）。段結束時戳取 `ts[min(e, n-1)]`。
- 雙時鐘：UTC 直接取 hour；NY 為 `tz_localize('UTC').tz_convert('America/New_York')`。
- 產物 `Datas/lh1_geo_all.parquet` = 逐觸發 (s, e, v, R, mae, vio, ts_start, ts_end) × (fold, split, src, n, κ)，P1–P3 全部消費此表。

## 資料窗（frozen 紅線檢查）

| fold | split | n_grid | ts_min | ts_max |
|---|---|---|---|---|
| F1 | train | 1241955 | 2017-08-17 04:00:00 | 2019-12-31 23:59:00 |
| F1 | valid | 261178 | 2020-01-01 00:00:00 | 2020-06-30 23:59:00 |
| F2 | train | 1503133 | 2017-08-17 04:00:00 | 2020-06-30 23:59:00 |
| F2 | valid | 264528 | 2020-07-01 00:00:00 | 2020-12-31 23:59:00 |
| F3 | train | 1767661 | 2017-08-17 04:00:00 | 2020-12-31 23:59:00 |
| F3 | valid | 260037 | 2021-01-01 00:00:00 | 2021-06-30 23:59:00 |
| F4 | train | 2027698 | 2017-08-17 04:00:00 | 2021-06-30 23:59:00 |
| F4 | valid | 264510 | 2021-07-01 00:00:00 | 2021-12-31 22:59:00 |

