# 監督 probe 工作流標的泛化 — Design 草稿 v0（待用戶確認，未動工）

> 目的：新標的 / 換標的可套用 gbdt 監督 probe 鏈（3class → battery → 三面協定）。
> 硬性約束：**BTC 預設行為 bit-identical**（原 literal 路徑不動）、flag-gated 最小侵入、
> 不改任何已凍結數值。狀態：**草稿**——經確認後才進 /worktree 實作。

---

## 1. Hard-code 盤點（B1，已完整確認）

工具鏈 import 結構（常數以模組屬性跨檔繼承，改一處=下游自動生效）：

```
gbdt_3class_probe(g3) ← gbdt_hgbparam_probe(h7) ← gbdt_hgbparam_v5_probe(h8)
                      ← gbdt_topq_probe(t9) ← gbdt_execdom_probe(x10) ← gbdt_tauheldout_probe(t11)
```

### Layer 0 — 資料路徑（BTC 專屬字串）

| 位置 | literal |
|---|---|
| `g3.NPY/TXT`（[gbdt_3class_probe.py:108](tools/feature_diagnostics/gbdt_3class_probe.py#L108)） | `Datas/BTCUSDT_1min_v3.npy/.txt` |
| `g3.PV_CFG`（L128） | `Datas/BTCUSDT_1min_v5.npy/.txt`＋per-PV head_drop（v3 warmup 100 / v5 1440 → row offset 1340，load 時 calendar assert） |
| `x10.RAW_NPY`（[gbdt_execdom_probe.py:93](tools/feature_diagnostics/gbdt_execdom_probe.py#L93)） | `Datas/BTCUSDT_1min_raw.npy`（OHLC 直讀欄 1–4，raw↔v3 Δ=100） |

### Layer 1 — fold 幾何（g3 定義，全鏈繼承；BTC 資料量專屬）

| 常數 | 值 | 語意 |
|---|---|---|
| `HEAD_DROP` | 5000 | 頭段丟棄 |
| `DEV_END` | 2292228 | **calendar 錨**：首列 Date ≥ 2022-01-01 UTC；frozen test（≥DEV_END）永不讀 |
| `TRAIN_LEN / PURGE / TEST_LEN` | 460000 / 1440 / 115000 | per-fold 切割；PURGE=max warmup |
| `STRIDE / FOLDS` | 570262 / 4 | fold 平移與數量 |
| `h7.INNER_TRAIN / INNER_VAL` | 343560 / 115000 | inner-val 切割（=TRAIN_LEN−PURGE−INNER_VAL） |
| `t9.TAIL_LEN` | 115000 | 部署誠實門檻段（train-tail） |

### Layer 2 — 標籤 / 判準 / 模型（跨標的大多可沿用，仍應入 config）

`g3`: `HORIZONS=[1,5,30,60,240]`、`THRESHOLDS_BPS=[5,7,10]`、`EXEC_COST_BPS=10`、`MIN_TRADES=50`、
`HGB_KW / FAST_KW`（凍結超參，L-HP01 容量免疫背書）、`SEED=42`、`NULL_OFFSETS=20`、`NULL_CAP=120000`；
`h8.SUPP_SEED=43`；`t9`: `Q_GRID=(1%,5%,20%)`、`MAKER/TAKER/ALT=2/10/4 bps`；
`x10`: `P_GRID/S_GRID`、`TAU_NET_MIN=10bps`、`TAU_N_MIN=500`；`t11`: `TAU_GRID`（12 點）、`SEL_N_MIN=200`。

### Layer 3 — 凍結錨 literal（**per-symbol 資產**，BTC 專屬、不可搬動）

| 檔 | literal |
|---|---|
| h7 | `FROZEN_C00_TEST`（round-3 test 面 8 cell）、`FROZEN_C00_QDIAG` |
| h8 | `FROZEN_V5_C00_TEST`、`FROZEN_JUNK_C00_TEST`、`FROZEN_V3_H22_TEST`、`V3_QDIAG_RATIO_ANCHOR` |
| t9 | `FROZEN_V5_S36_TEST`、`ANCHOR_CELLS`、preds npz（`topq/preds/{pv}_{cid}_h{h}_f{k}.npz`） |
| t11 | `FROZEN_C00_INNER_H60`（round-7 inner literal） |

跨輪 TSV 引用鏈：`PRIOR_TSV`（gbdt_wf）→ `PRIOR_3C_TSV` → `PRIOR_R7_TEST` → `PRIOR_R8_TEST` → `R10_FRONTIER`。

### Layer 4 — 輸出目錄慣例

`OUT_DIR = autoresearch/btcusdt_1min_gbdt_{round}/`——config 名前綴寫死在每檔。

### 相關但不在 probe 鏈內

`modules/Fit_Model.yaml` drop_column（RL 側 per-asset，本就 per-symbol key）；
`tools/process2npy.py` cache 命名 `{SYMBOL}_{FREQ}_{PV}.npy`（**已泛化**，無需改）。

---

## 2. 提案設計

### 裁決點 B3（泛化對象）— 建議：最小集

**最小集 = 3class probe/gate → 深尾 battery（t9 的 `--topq-metrics` 會計）→ 三面協定（t11）。**
理由：hgbparam（第七/八輪）與 execdom OHLC bracket（第十輪）是**方法學定案輪**——結論
（凍結超參容量免疫、in-sample 選點偏置雙向）跨標的沿用即可，新標的不必重跑；列 checklist 選配。
RL 側 configs/*.yaml 本就 per-symbol，不在範圍。

### 裁決點 B2（改造深度）— 建議：兩者，分兩期

- **期 1（零代碼）**：onboarding checklist 文件（§3 骨架），先行可用。
- **期 2（/worktree + BTC 回歸 smoke）**：config 化最小重構——
  1. 新增 `tools/feature_diagnostics/probe_symbols/{symbol}.yaml`（SymbolSpec：Layer 0+1 全欄位
     ＋Layer 2 可覆寫欄位＋out_root）。
  2. **只動 g3 一處**：模組頂部常數改為 `SPEC = load_spec(os.environ.get(...) or --symbol flag)`；
     **預設（無 flag / `btcusdt_1min`）不讀 yaml、直接沿用現有 module-level literal**——BTC 值的
     唯一事實來源留在原檔原位，bit-identical 由構造保證。下游 h7…t11 經 import 自動繼承。
  3. **凍結錨 literal 不搬**：定位為 per-symbol 資產。新標的首輪跑「**建錨輪**」（§3 step 5）
     產生自己的 `probe_symbols/{symbol}_anchors.py`（自動生成、literal 凍結慣例保留）；
     BTC 錨永遠留在 h7/h8/t9/t11 原位。
  4. 回歸 smoke（必過項）：`t11 --stage inner` 對 `FROZEN_C00_INNER_H60` 逐位 assert＋
     h7 `FROZEN_C00_TEST` 8/8 逐位＝現有 assert 機制原樣觸發，另加一條「default spec ≡
     module literals」的 unit assert。

### 裁決點（次要）：錨載體

建議 **py literal 檔自動生成**（非 yaml）——保留 saga「printed-string literal 凍結＋逐位 assert」
慣例（bit-identical 第八度零事故的來源），yaml 浮點序列化風險不值得。

---

## 3. 新標的 onboarding checklist（骨架；期 1 交付會展開成獨立文件）

1. **raw cache**：`process2npy.py`（`enable_data_process=false`）→ `{SYM}_{FREQ}_raw.npy`（+OHLCV 版若有 Volume）。
2. **v3 cache**（+選配 v5）：確認 warmup offset（v3=100 / v5=1440）與欄位清單 txt。
3. **fold 幾何選定**：(a) 定 frozen-test calendar 錨（如 2022-01-01）→ 換算 `DEV_END` row；
   (b) `TRAIN/TEST_LEN` 依資料量縮放、`PURGE ≥ max warmup`；(c) fold 數預設 4，資料短則降並記錄；
   (d) 寫 `probe_symbols/{symbol}.yaml`。
4. **Layer 1 診斷**：`run_all.py`（IC/regime/info_loss）。
5. **建錨輪**：3class probe（W0 / v3 / 全 h×c cell）→ null/posctrl 重校準 → 凍結該標的
   anchors literal＋preds npz（≒BTC round-3 的角色）。
6. **battery / 三面協定**：`--topq-metrics` 深尾會計、junk 對稱臂（per-symbol seed）、
   inner-val 選點 GT-F′——協定照 BTC 模板逐字沿用。

---

## 4. 待用戶裁決摘要

| # | 裁決點 | 建議 |
|---|---|---|
| 1 | 改造深度（B2） | checklist＋config 化重構**兩者、分兩期**；期 2 走 /worktree＋BTC 回歸 smoke |
| 2 | 泛化對象（B3） | 最小集（3class→battery→三面協定）；hgbparam/execdom 列選配 |
| 3 | 錨載體 | 自動生成 py literal 檔（保留逐位 assert 慣例），不用 yaml |
| 4 | spec 注入方式 | `--symbol` flag（預設 btcusdt_1min 走原 literal）；環境變數僅作 fallback |
