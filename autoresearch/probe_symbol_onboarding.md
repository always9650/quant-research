# 新標的監督 probe onboarding checklist

> 設計來源：[probe_generalization_design.md](./probe_generalization_design.md)（2026-07-21 核准）。
> 適用範圍：**最小集** = 3class probe/gate → 深尾 battery（topq 會計）→ 三面協定（tau_heldout）。
> hgbparam / execdom 為方法學定案輪（L-HP01 容量免疫、L-XD01 選點偏置雙向），新標的**不重跑**、結論直接沿用；選配重跑僅在懷疑載體特性根本不同時。
> BTC 不走此流程——預設 `--symbol btcusdt_1min`（或不帶 flag）永遠走原 frozen literal，bit-identical。

## 機制摘要

- 工具鏈 import 結構：`g3(3class) ← h7 ← h8 ← t9(topq) ← x10(execdom) ← t11(tau_heldout)`；
  幾何/路徑常數集中在 g3，各檔的 `symbol-generalization override` 區塊在非預設 `--symbol` 時
  由 `tools/feature_diagnostics/probe_symbols/{symbol}.yaml` 重建。
- symbol 解析順序：argv `--symbol` > 環境變數 `PROBE_SYMBOL` > 預設 `btcusdt_1min`（import 時解析）。
- 凍結錨 = per-symbol python literal 檔 `probe_symbols/{symbol}_anchors.py`（`gen_anchors.py` 自動生成，
  printed-string 逐位 assert 慣例與 BTC 相同）；BTC 錨永遠留在 h7/h8/t9/t11 原位。
- 任何動到 probe_symbols/ 或 override 區塊的變更，合併前必過
  `uv run python tools/feature_diagnostics/probe_symbols/btc_regression_smoke.py`
  ＋ `gbdt_tauheldout_probe.py --stage smoke`（實資料零 fit string-identical）。

## Checklist（依序執行）

### 1. raw cache
```bash
uv run python tools/process2npy.py --config configs/{symbol}.yaml \
  --data.enable_data_process false          # → Datas/{SYM}_{FREQ}_raw.npy
# 有 Volume 欄再跑一次 --data.enable_data_volume true → _OHLCV.npy
```
驗：shape、首末列 calendar 對 DB/來源一致（L-UNI-05）。

### 2. v3 cache（+選配 v5）
```bash
uv run python tools/process2npy.py --config configs/{symbol}.yaml \
  --data.processor_version v3               # → Datas/{SYM}_{FREQ}_v3.npy + .txt
```
驗：feature 數（v3 OHLC-only 預設 94；有 Volume 會多）、warmup offset（v3 掉 100 列、v5 掉 1440 列
→ row offset 1340）。**若 feature 數 ≠ 94，yaml 的 `n_feat` 據實填寫**。

### 3. fold 幾何選定 → 寫 spec yaml
複製 `tools/feature_diagnostics/probe_symbols/btcusdt_1min.yaml` 為 `{symbol}.yaml`，逐欄改：
1. **frozen-test calendar 錨**：選一個 regime 邊界日（BTC 用 2022-01-01 UTC）→ `dev_end_utc`；
   換算 `dev_end` row（v3 面）：首列 `Date >= dev_end_utc` 的 index；v5 面 = v3 − warmup offset。
2. **fold 尺寸**：`train_len`/`test_len` 依資料量縮放（BTC 比例 4:1；`purge ≥` 最重 pv 的 max warmup=1440）；
   `stride` 使末 fold 的 test 段貼齊 `dev_end`；`n_folds` 預設 4，資料短則降並記錄於 design。
3. `inner_val` 預設 = `test_len`（三面協定幾何紅利：inner-val ≡ train-tail 同段）；`tail_len` 同。
4. 驗收：`--symbol {symbol}` import 任一 probe 應印 `[probe_symbols] non-default symbol ...`；
   跑 `gbdt_tauheldout_probe.py --symbol {symbol} --stage smoke` 的 smoke 1（幾何 tiling assert）。

### 4. Layer 1 診斷
```bash
uv run python tools/feature_diagnostics/run_all.py --config configs/{symbol}.yaml \
  --data.processor_version v3
```

### 5. 建錨輪（= BTC round-3 的角色）
```bash
uv run python tools/feature_diagnostics/gbdt_3class_probe.py --symbol {symbol} \
  --arms W0 --pv v3                          # null/posctrl 於 fold 0 自動重校準
uv run python tools/feature_diagnostics/probe_symbols/gen_anchors.py \
  --symbol {symbol} \
  --results autoresearch/{symbol}_gbdt_3class/results.tsv
```
- 首輪無 prior TSV → `prior_rank_ic` 欄 NaN 屬預期（`[anchor-round]` 警示）。
- anchors 生成後，h7/t9/t11 的 C00 assert 自動導向該標的錨。
- 判讀依 3class gate 協定（G1/G2 統計、G3 經濟、null/posctrl）;lesson 對照 [baseline.md](./baseline.md) §C。

### 6. battery / 三面協定（協定逐字沿用 BTC 模板）
- 深尾 battery：`gbdt_topq_probe.py --symbol {symbol} --pv v3`（q{1,5,20}% 預登記、maker2/4+taker10
  三會計、叢集去重；junk 對稱臂 per-symbol seed 沿用 SEED=42/SUPP_SEED=43）。
- 三面協定：先跑 execdom 的 frontier（產 p 流 npz）→ `gbdt_tauheldout_probe.py --symbol {symbol}`
  （inner-val 選點 GT-F′ + 鄰點同號）。**選 τ 宣稱一律用三面同框模板（R-TH01）**；
  in-sample 面只當偏置對照臂（L-XD01）。

## 紅線（跨標的不變）

- 部署誠實選點段必與 fit 樣本不重疊（L-XD01）；tail probe 一律 train/test 分位雙報（L-TQ01）。
- 加特徵/調參宣稱必配 junk 對稱選擇協定（L-HP02/L-TQ01 curse 帶為預設門檻）。
- MI 類 gate 凍結前必查 null 帶符號（L-AL02）；HGB 超參數用凍結點不重搜（L-HP01）。
