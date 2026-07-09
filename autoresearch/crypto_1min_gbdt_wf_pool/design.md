# Crypto 1MIN 池化 × HGB Walk-Forward 監督式 probe — 預登記設計（開跑前凍結）

> 日期：2026-07-09（Phase B 開跑前寫入並凍結；此後不得修改判準）
> 性質：Layer 1 離線 probe，不涉及 RL 訓練
> 上游（規格基底）：`autoresearch/btcusdt_1min_gbdt_wf/design.md`（前輪凍結設計，本輪唯一新變數 = 觀測宇宙）
> 對照組：`autoresearch/btcusdt_1min_gbdt_wf/gbdt_wf_results.tsv`（BTC-only 180 列）
> 先例：`btcusdt_1min_mcts_v5_bigwindow/reports/gate_006a_pooled_multisymbol.md`（池化=正則化非 edge）、
> `gate_006b_cross_sectional.md`（橫斷面才是新訊號）；L-GW01（年代衰減）

## 0. 研究問題

把觀測宇宙從 BTCUSDT 單標的擴到 `Datas/` 全部可用 crypto 1MIN 標的（9 個），其餘設計
全部沿用前輪凍結規格，回答：**pooled 多標的訓練是否改變 IC 結構？** 拆四個子問題：

- **(a) Δ_BTC**：pooled 訓練讓 BTC 測試列的 composite rank IC 上升還是下降
  （更多資料 = 正則化 vs 跨標的 regime 污染）？
- **(b) h=1 共性**：「h=1 組合天花板可破」是 BTC 特有還是 crypto 1MIN 共性
  （per-symbol 符號一致性）？
- **(c) 天花板差距**：pooled best_single 天花板與 BTC-only 天花板差多少？
- **(d) L-GW01 複現**：年代單調衰減在其他標的上是否複現？

## 1. 觀測宇宙（凍結）

**9 標的**：ADA, AVAX, BNB, BTC, DOGE, ETH, SOL, TRX, XRP（皆有 `{SYM}USDT_1min_OHLCV.npy` raw cache）。

**SHIB 剔除**：只有 `SHIBUSDT_1min.npy`（v1 舊 processed cache，不可當 raw）；重建需走
SQL `crypto.klines`，違反「資料一律走 npy」約束且 9 標的已達任務可接受規模——不納入。

勿碰清單：`*_kembed*`、`*_v2*`、`*_v5*`、`*_v3_mtf*`、`BTCUSDT_1hour/4hour*`（舊 campaign 遺物）。
`BTCUSDT_1min_v3.npy`（2026-07-06 版，前輪基準所依）**已存在、勿重建**。

## 2. Phase A：資料工程（先做完、驗證過 gate 才進 Phase B）

1. **派生 raw**：8 個非 BTC 標的的 loader `force_raw` 路徑在 `enable_data_volume=false`
   時找 `_raw` 檔（僅 BTC 有）→ 先從 `{SYM}USDT_1min_OHLCV.npy` 剝掉 Volume 欄派生
   `{SYM}USDT_1min_raw.npy`（object array，欄位 Date/Open/High/Low/Close，含配對 `.txt`
   5 行），格式與 `BTCUSDT_1min_raw.npy` 逐位同構。
2. **materialize v3 cache**：逐標的執行
   `uv run python tools/process2npy.py --config configs/btcusdt_1min.yaml
   --data.symbols {sym}usdt --data.enable_data_process true --data.processor_version v3`
   （`enable_data_volume` 維持預設 false → OHLC-only，94 特徵與 BTC 完全同構；
   sequential 執行）。輸出 `{SYM}USDT_1min_v3.npy` + `.txt`。
3. **硬性驗證 gate（任一失敗的標的不得進 Phase B）**：
   - `.txt` 欄位清單與 `BTCUSDT_1min_v3.txt` **逐行相同（99 欄）**；
   - npy 為數值 dtype、shape[1]=99、rows = raw rows − 100（v3 warmup 裁切）；
   - Date 欄嚴格遞增、與 raw 尾段對齊；
   - BTC 用 §3 calendar 窗選列必須精確重現前輪 row 幾何（train 460,000 / test 115,000
     per fold），否則 BTC-only 可比性破功、全案停下重報。
4. 產出 per-symbol 資料範圍表（首末 bar、dev 內 bar 數、各 fold 覆蓋率）寫入本檔 §12。

## 3. Fold 幾何（凍結；calendar 時間窗版）

前輪 4 折 rolling 幾何以 **UTC calendar 邊界**重述（數值 = 前輪 design.md §4 的期間欄，
閉區間；per-symbol 依 timestamp 對齊選列）：

| fold | train（UTC，閉區間） | test（UTC，閉區間） | test 年代 |
|------|---------------------|---------------------|----------|
| 0 | 2017-08-20 17:00 ～ 2018-07-08 20:30 | 2018-07-09 20:31 ～ 2018-09-27 17:10 | 2018 |
| 1 | 2018-09-23 10:13 ～ 2019-08-10 00:23 | 2019-08-11 00:24 ～ 2019-10-30 05:03 | 2019 |
| 2 | 2019-10-25 22:06 ～ 2020-09-10 04:10 | 2020-09-11 04:11 ～ 2020-11-30 00:50 | 2020 |
| 3 | 2020-11-25 17:53 ～ 2021-10-12 03:17 | 2021-10-13 03:18 ～ 2021-12-31 23:57 | 2021 |

- train 迄與 test 起之間的 calendar 間隔即前輪 purge+embargo 1,440+1 分鐘，per-symbol
  自動繼承（同一 calendar 邊界）。
- **per-symbol 頭部棄置 5000 bars**（v3 warmup ffill 非真實區，沿用前輪；以各標的自身
  cache row index < 5000 排除）。
- **frozen test（Date ≥ 2022-01-01 UTC）完全不接觸**：程式不讀任何該區 row。
- **標籤 per-symbol 在完整連續序列上先算再 pool（L-FF01）**：`r_h(t) = log(C[t+h]/C[t])`
  於各標的自身序列內計算，跨標的邊界不得計算 forward return；lookahead row 的
  Date ≥ 2022-01-01 或超出該標的序列 → 該 row 丟棄（標籤不跨入 frozen test）。

## 4. 標的入折規則（凍結）

定義覆蓋率 = 窗內實際 bar 數 ÷ 窗 calendar 分鐘數（閉區間）。

> **入折條件：test 窗覆蓋 ≥ 0.99 且 train 窗覆蓋 ≥ 0.50。**

- test 門檻取 0.99 而非字面 100%：Binance 全所維護停機使所有標的（含 BTC）存在
  ~0.1–0.5% 缺 bar，字面 100% 會把整個池清空；0.99 等價於「整窗上市且正常交易」。
  此為對任務建議值的唯一詮釋性調整，開跑前在此凍結。
- 覆蓋率同時受 head-drop 5000 影響（計入「實際 bar 數」前先排除）。
- **symbol × fold 覆蓋矩陣**（Phase A 產出，§12）決定入折名單；矩陣寫定後不得再改。

**組成 confound 對策（凍結）**：fold 間標的組成不同 = n 與 composition confound。
跨折比較一律同時報兩版：

- **P_full**：該折全部入折標的（主讀數，回答 (a)(b)(c) 與經濟 gate）；
- **P_fix**：「四折皆入折」的固定子集（依上市日先驗預期 = {BTC, ETH, BNB}，以覆蓋矩陣
  為準）——**獨立訓練**（train/eval 皆限固定子集）的第二組 pooled regressor，供跨折
  衰減比較（回答 (d)），排除「fold3 IC 高其實是 fold3 多了 meme coin」。
  P_fix 只跑 regressor 層（rank IC；衰減判讀不需經濟讀數），classifier 兩階段只跑 P_full。

## 5. 三臂、horizon、標籤、模型（凍結；照抄前輪，零改動）

- **三臂**：A94（全集）/ B47（stable 核心集，drop 47 欄清單照抄前輪 design.md §2 全文）/
  C91（僅剔 `BB_Width_{20,50,100}`）。**stable-47 是 BTC-derived**：套用到其他標的與
  pooled 屬 off-spec 延伸檢驗，B 臂全部格子在報告中註明此點；h∈{1,240} 依前輪照標
  `off_spec=true`。
- **h ∈ {1, 5, 30, 60, 240}** bars；**c ∈ {5, 7, 10} bps**；兩階段分解
  `y_activity = 1{|r_h|>c}`（全列）、`y_direction = 1{r_h>0}`（限 move 子集），不做 3-class。
- **模型**：sklearn HGB，`max_depth=4, max_iter=400, learning_rate=0.03,
  l2_regularization=5, min_samples_leaf=40, early_stopping=False, random_state=42`，
  三臂共用、不調參。Regressor（連續 r_h → composite 分數）每 (universe, arm, h, fold)
  fit 一次；Classifier×2（activity / direction|move）每 (P_full, arm, h, c, fold) 各一。
- **特徵矩陣 = 94 特徵欄**；原始 OHLC 排除；Close 只用於標籤。v3 正規化為 per-symbol
  rolling zscore(100)（因果、跨 fold 無洩漏），天然跨標的可比 → pooled 直接 concat。
- **經濟讀數**：`P(move)>0.5` 的 test bar 上，方向 = sign(P(up)−0.5)，
  `net_bps = mean(sign×r_h)×1e4 − 10`；round-trip 成本固定 10bps，與 c 解耦。

## 6. 讀數 scope（本輪新增結構）

每 (arm, h, [c,] fold) 報三種 scope（同一 P_full 模型，eval 切片）：

| scope | test 列 | 用途 |
|-------|--------|------|
| `pooled` | 該折全部入折標的 test 列合併 | 主讀數；G1/G2/G3 gate 對象 |
| `btc` | 僅 BTC test 列（與前輪同列） | Δ_BTC 直接可比 |
| `sym:{SYM}` | 單一標的 test 列 | (b) 共性、(d) 衰減 |

- **pooled best_single 同折重算**：94 特徵各算 Spearman（pooled test 列），取 max |rank IC|；
- **per-symbol best_single 各自重算**（該標的 test 列）；
- P_fix regressor 讀數另報 `pooled_fix` scope（P_fix 訓練、fix 子集 test 列合併）
  與其 per-symbol 切片。

## 7. Null 與 positive control（凍結；鏡像前輪 §8）

- **label-roll null × 20 offsets**：P_full × arm A × fold 0（pooled train/test 列），
  fast-HGB（max_iter=60, lr=0.1, max_leaf_nodes=15, l2=1；null_cap=120k 抽樣），每 (h, c)
  × 兩層 → p95 套用至同 (h, c) 全臂/折。label roll 在 **pool 後的串接向量**上循環位移
  （特徵凍結）；n/marginal/模型規格決定 null 帶，跨臂折恆定的論據不變。
- **positive control**：中位數二值化特徵洩漏，P_full × arm A × fold 0 × 每 (h, c) × 兩層，
  full-spec HGB；MI_LB 應逼近 H(y)。
- MI「過 null」判定 = `MI_LB > max(mi_null_p95, 0)`（context 用，非主 gate）。

## 8. 預登記判準（凍結，之後不得修改）

### 8.1 主判定 (a) — Δ_BTC：IC 是否改變

對每個 (arm, h)：

> `Δ_BTC(arm,h) = median_folds( rank_ic[pooled 模型, btc scope] ) − median_folds( rank_ic[前輪 BTC-only] )`
> **|Δ_BTC| > 前輪跨折 IQR 的一半 → 「有改變」（記方向）；否則判 Noise。**

前輪錨點（由 `gbdt_wf_results.tsv` 重算，凍結於此；rank_ic 為 threshold 無關、per-fold 去重）：

| arm | h | 前輪 med rank_ic | 前輪 IQR | 半 IQR（門檻） |
|-----|---|-----------------|----------|---------------|
| A | 1 | +0.06692 | 0.05138 | 0.02569 |
| A | 5 | +0.06428 | 0.04866 | 0.02433 |
| A | 30 | +0.06277 | 0.03386 | 0.01693 |
| A | 60 | +0.05492 | 0.04729 | 0.02365 |
| A | 240 | +0.03640 | 0.01815 | 0.00908 |
| B | 1 | +0.05185 | 0.03138 | 0.01569 |
| B | 5 | +0.06219 | 0.03599 | 0.01800 |
| B | 30 | +0.08152 | 0.03121 | 0.01560 |
| B | 60 | +0.07344 | 0.06030 | 0.03015 |
| B | 240 | +0.03138 | 0.01666 | 0.00833 |
| C | 1 | +0.06720 | 0.04514 | 0.02257 |
| C | 5 | +0.06425 | 0.04149 | 0.02075 |
| C | 30 | +0.06510 | 0.03358 | 0.01679 |
| C | 60 | +0.05068 | 0.04939 | 0.02469 |
| C | 240 | +0.02769 | 0.01966 | 0.00983 |

輔助讀數（非判準）：per-fold paired Δ 的符號一致性（4 折同號 = 方向穩健）。

### 8.2 主判定 (b) — h=1 共性檢驗

對 arm A × h=1（主格；C 臂同報作 robustness）：

> 標的計為「跨折一致」iff 該標的**所有**入折 fold 上
> `rank_ic[sym scope] > best_single_rank_ic[該 sym 同折重算]`。
> **≥ 7/9 標的跨折一致 → 「h=1 組合可破天花板」升級為 crypto 1MIN 共性**；
> 4–6/9 = 部分共性；≤3/9 = BTC 特異。

### 8.3 經濟 gate（不變；照抄前輪 §9，對象改 pooled scope）

cell = (arm, h)；GO 需三條全過：
- **G1**：pooled composite median rank_ic > pooled best_single median rank_ic（同折同池重算）；
- **G2**：per-fold（composite − pooled best_single）差值 Q1 > 0；
- **G3**：存在 c ∈ {5,7,10} 使 across-fold median `net_bps`（pooled scope）> 0。

任何 cell 要翻 NoGo→GO 仍須三條全過。**歷史對照原則不變**：gate 基準同折同池重算，
前輪數字只作 Δ 錨點不作 gate 門檻。**若任一標的出現 per-symbol net_bps median > 0，
立刻停下重驗（誠實預期外事件）。**

### 8.4 主判定 (d) — L-GW01 年代衰減複現

對每個入折 ≥ 3 折的標的（arm A，P_full 模型 sym scope；P_fix 版同報作組成不變對照）：

> 計算 per-symbol composite rank_ic 對 fold 序的 **Kendall τ**（h ≤ 60 各 h 分開）。
> τ = −1（嚴格單調下滑）計為「複現」；τ < 0 計為「方向一致」；
> **≥ 2/3 的合格標的在 h ≤ 60 多數 horizon 上 τ < 0 → L-GW01 升級為 crypto 共性。**

（入折 < 3 折的標的：只報數字，不進判定。）

## 9. 交付物

- 本檔（§12 於 Phase A 後補資料事實，判準 §8 凍結不動）
- `pool_results.tsv`：P_full 主網格（scope ∈ {pooled, btc}）＋ P_fix regressor 列
  （scope = pooled_fix）；欄位 = 前輪 COLUMNS + `scope, n_test_rows, n_train_rows, n_symbols`
- `persym_results.tsv`：per-symbol 切片（scope = sym:{SYM}），regressor 層
  （rank_ic / ic / per-symbol best_single）+ 兩階段讀數（P_full 模型切片）
- `reports/pool_001.md`、`research_tree.md`、`closure.md`
- 工具：`tools/feature_diagnostics/gbdt_wf_pool_probe.py`（新檔；不動前輪
  `gbdt_wf_probe.py`，預設行為即前輪 BTC-only 不變的要求以新檔方式滿足）＋
  Phase A 腳本 `tools/feature_diagnostics/pool_phase_a.py`（raw 派生＋驗證 gate）；
  `tools/` 在 gitignore，需 `git add -f`

## 10. 誠實預期（開跑前寫下）

- gate_006a 先例：pooling 主要是正則化（助泛化、不產生新 edge）；cross_asset campaign
  證明跨標的真 alpha 在橫斷面而非 pooled 時序。
- 先驗：**Δ_BTC 小幅正或 Noise**；**h=1 共性大概率成立**（bid-ask bounce 是微結構通性）；
  **G3 仍全滅**（成本牆是 leverage/池子不變式）。
- 若如此，本輪價值 = 把「h=1 組合可破天花板」從 BTC 單點升級為 crypto 1MIN 共性事實
  ＋確認 pooled 也翻不了經濟線，寫進 closure 即收。
- 真正的驚喜只會是 Δ_BTC 顯著為負（跨標的 regime 污染）或某標的 net_bps 轉正
  （依 §8.3 立刻停下重驗）。

## 11. 執行注意

- Phase A materialize 與 Phase B 訓練皆背景執行；TSV 逐列 append 可 `--resume` 續跑。
- pooled train 矩陣上限 ~9×460k×94 float32 ≈ 1.6GB/fold，可行。
- 全程 npy，不走 SQL。`Datas/` 產出不進 git。

## 12. Phase A 產出：資料範圍表與覆蓋矩陣（2026-07-09 23:30 填入；資料事實，非判準）

Phase A 執行紀錄：8 標的 `_raw` 派生（Volume 剝除）＋ v3 materialization 全部 exit=0
（18:22–23:21 CST，sequential）；**驗證 gate 9/9 ALL PASS**（.txt 逐行同構 99 欄、float64、
rows = raw−100、Date 嚴格遞增、BTC calendar 選列精確重現前輪 460,000/115,000 × 4 折）。

### Per-symbol 資料範圍（v3 cache）

| symbol | rows | 首 bar (UTC) | 末 bar (UTC) | dev 內可用 bar 數（<2022，扣 head-drop） |
|---|---|---|---|---|
| ADA | 4,280,636 | 2018-04-17 05:42 | 2026-06-11 | 1,940,035 |
| AVAX | 3,004,786 | 2020-09-22 08:10 | 2026-06-11 | 664,185 |
| BNB | 4,511,614 | 2017-11-06 05:34 | 2026-06-11 | 2,171,013 |
| BTC | 4,044,629 | 2017-08-17 05:40 | 2025-05-02 | 2,287,228 |
| DOGE | 3,643,611 | 2019-07-05 13:40 | 2026-06-11 | 1,303,010 |
| ETH | 4,627,829 | 2017-08-17 05:40 | 2026-06-11 | 2,287,228 |
| SOL | 3,065,297 | 2020-08-11 07:40 | 2026-06-11 | 724,696 |
| TRX | 4,200,989 | 2018-06-11 13:10 | 2026-06-11 | 1,860,388 |
| XRP | 4,255,908 | 2018-05-04 09:51 | 2026-06-11 | 1,915,307 |

### Symbol × fold 覆蓋矩陣（train cov / test cov；規則 train≥0.50 且 test≥0.99）

| symbol | fold 0 | fold 1 | fold 2 | fold 3 | 入折 |
|---|---|---|---|---|---|
| ADA | 0.243/1.000 ✗ | 0.996/0.996 ✓ | 0.997/1.000 ✓ | 0.997/1.000 ✓ | 1,2,3 |
| AVAX | —/— ✗ | —/— ✗ | 0.000/0.817 ✗ | 0.997/1.000 ✓ | 3 |
| BNB | 0.741/1.000 ✓ | 0.996/0.996 ✓ | 0.997/1.000 ✓ | 0.997/1.000 ✓ | 0,1,2,3 |
| BTC | 0.992/1.000 ✓ | 0.996/0.996 ✓ | 0.997/1.000 ✓ | 0.997/1.000 ✓ | 0,1,2,3 |
| DOGE | —/— ✗ | 0.100/0.996 ✗ | 0.997/1.000 ✓ | 0.997/1.000 ✓ | 2,3 |
| ETH | 0.992/1.000 ✓ | 0.996/0.996 ✓ | 0.997/1.000 ✓ | 0.997/1.000 ✓ | 0,1,2,3 |
| SOL | —/— ✗ | —/— ✗ | 0.082/1.000 ✗ | 0.997/1.000 ✓ | 3 |
| TRX | 0.071/1.000 ✗ | 0.996/0.996 ✓ | 0.997/1.000 ✓ | 0.997/1.000 ✓ | 1,2,3 |
| XRP | 0.190/1.000 ✗ | 0.996/0.996 ✓ | 0.997/1.000 ✓ | 0.997/1.000 ✓ | 1,2,3 |

> fold 1 全員 test cov = 0.996（Binance 全所維護缺 bar）——證實 §4 把「100%」凍結為
> ≥0.99 的必要性；字面 100% 會把 fold 1 整個清空。

### 入折名單（凍結；已貼進 `gbdt_wf_pool_probe.py` 並於 runtime assert）

```python
FROZEN_POOL = {
    0: ["BNB", "BTC", "ETH"],                                              # n=3
    1: ["ADA", "BNB", "BTC", "ETH", "TRX", "XRP"],                         # n=6
    2: ["ADA", "BNB", "BTC", "DOGE", "ETH", "TRX", "XRP"],                 # n=7
    3: ["ADA", "AVAX", "BNB", "BTC", "DOGE", "ETH", "SOL", "TRX", "XRP"],  # n=9
}
FIX_SUBSET = ["BNB", "BTC", "ETH"]   # 四折皆入折（P_fix；fold 0 上 P_fix ≡ P_full）
```

- §8.2 共性判準的分母照 §1 凍結為 **9 標的**（AVAX/SOL 僅 1 折、DOGE 2 折——單折標的
  「跨折一致」等於單折勝負，解讀時註明樣本弱）。
- 池規模逐折遞增（3→6→7→9）＝ n/composition confound 的具體形態，P_fix 3 標的
  恆定組成即為此而設（§4）。
