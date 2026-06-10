# Design — btcusdt_1min_kronos_embed

> 狀態：**設計中（planning）**。承接已結案的 `btcusdt_1min_kronos_forecast`（路徑 A）。
> Baseline 特徵集凍結參考：git ref `ef0bf5e`（cross_asset campaign 進行中，本子專案於 worktree 隔離）。

---

## 立項：路徑 A → 路徑 B 的轉向

舊 campaign `kronos_forecast` 用 **路徑 A：forecast-as-feature**——把 Kronos 預測的
**1 維純量報酬**（`pred_ret_240`）當特徵。其決定性結論（L-KRONOS-10）：

> **base@1min 全 horizon：IC_edge 很強（0.07–0.11）但 MI_edge 全負** →
> 「Kronos-base 是強**線性排名器**，但沒有超越 momentum 的**非線性**資訊」。

本子專案測 **路徑 B：hidden-state-as-embedding**——擷取 Kronos Transformer 的
**高維 hidden state**（`d_model` 維），而非壓成 1 維的純量預測。

**科學張力（本研究唯一核心問題）**：
路徑 A 把內部表徵壓成 1 維，把非線性資訊丟掉了 → MI gate 失敗。
路徑 B 保留的正是那塊被丟掉的高維非線性結構。
故問：

> **hidden embedding 是否帶有「純量 forecast 證明沒有」的增量非線性 MI（MI_LB）？
> 且是否增量於現有 CS + v5 baseline？**

### 資訊論定界（DPI）

embedding 與 v5/CS 特徵全源於 OHLCV，故受同一天花板 `MI(OHLCV;Y)` 約束。增量空間：
- **單標的臂**：`MI(BTC OHLCV;Y) − MI(v5;Y)`。路徑 A 已暗示此縫很小且天花板 ≪ 7bps
  → 預期 **null**。但它是「forecast 丟掉的非線性是否被 embedding 救回」最乾淨的檢驗。
- **Cross-sectional 臂**：多標的 OHLCV 可用 MI 更高（新資訊集），手工 CS（A3 lead-lag 已飽和）
  留的殘差更多 → 增量**可能 >0** = **本研究的賭注**。

---

## 技術可行性（已驗證程式碼出口）

**擷取點**：`tools/feature_diagnostics/kronos_vendor/model/kronos.py`
- `Kronos.decode_s1(s1_ids, s2_ids, stamp)` 第二回傳值 `x` = post-norm hidden state，
  shape `[B, seq_len, d_model]`（kronos.py:308）。取 `x[:, -1, :]` = 截至 anchor 的視窗表徵。
- **無需 autoregressive 生成**：embedding 只要對 context 跑一次 `decode_s1` forward，
  比 forecast（`auto_regressive_inference` 跑 pred_len=240 步）便宜 ~240×、確定性、lookahead-safe。
- Tokenize：`tokenizer.encode(x_norm, half=True)` → `(s1_ids, s2_ids)`；
  正規化沿用 `KronosPredictor` 的 per-window z-score + clip(±5)。
- 模型：**base (102.3M)**（決策已定；L-KRONOS-03 容量門檻：<base 不過 MI gate）。

**算力**：重型 forward 跑私有 GPU 雲（4060 Ti，舊 campaign 同機）；Mac（MPS-only）只跑下游 probe。
Gate 階段**不需全 1.9M bars**：沿用 L-KRONOS-09，n≥5000 anchor（subsample）即足夠可靠估 MI_LB。
全資料 materialize 僅在過 gate + 投 RL 時才需（本研究停在 gate 前，不做）。

---

## 方法：沿用 cross_sectional_probe 機器

`tools/mcts_oracle/cross_sectional_probe.py` 已具備：core5 載入、`solve_dp` 最優方向 target、
`run_gbdt` 量 **MI_LB（Barber-Agakov 下界）/ balanced_acc / sharpe_net**、walk-forward folds、
baseline vs augmented Δ。新 probe **import 重用**，只把 baseline/augmented 往上推一層：

| 比較 | baseline | augmented | 增量問題 |
|------|----------|-----------|---------|
| 本研究 | v5 + CS（現有全部） | v5 + CS + **Kronos embed** | embedding 是否增量於已飽和的手工特徵 |

- horizon：D = {60, 240}（主 240），4-fold walk-forward（沿用 cross_asset）。
- universe：core5 = {BTC, ETH, BNB, XRP, ADA}（沿用）。
- **embedding 降維**：base d_model 數百維 × 5 symbol → GBDT 易過擬合。Phase 0b 先做
  per-symbol PCA（保留 ~95% variance 或固定 k）再進 probe；raw 與 PCA 兩版對照。
- **cross-sectional 構造**：BTC embedding 與籃子平均 embedding 的相對量（relative / basket-diff），
  對齊 CS_RelStr 的精神；單標的臂 = BTC embedding only。

---

## 兩臂與排程（解開資料依賴）

| 臂 | 資料需求 | 現況 | 角色 |
|----|---------|------|------|
| **A 單標的** | 僅 BTC OHLCV | ✅ `BTCUSDT_1min_OHLCV.npy` 已存在 → **可立即開始** | null 對照 + 路徑A→B 前提的乾淨檢驗 |
| **B cross-sectional** | core5 全 OHLCV | ⏳ alt（ETH/BNB/XRP/ADA）OHLCV 待私有雲更新（耗時長） | 賭注 |

> **排程**：A 臂用現有 BTC 資料**現在就跑**（0a→0b→1→2-single）；B 臂待 alt OHLCV 落地。

---

## Phase 與 Gate

| Phase | 做什麼 | Kill-gate |
|---|---|---|
| **0a 消毒** | BTC OHLCV → tokenizer encode→decode 重建，量化誤差（`info_loss` 精神）| 7bps 微結構被量化抹平 → 全案死 |
| **0b 抽 embedding** | `decode_s1` hidden state，last-token；per-symbol PCA | — |
| **1 邊際 gate** | linear/shallow probe（WF CV）量 embedding OOS IC/IR | probe IC≈0 → 無單獨訊號，停 |
| **2 增量 MI** | baseline(v5+CS) vs augmented(+embed)；MI_LB Δ；兩臂；n≥5000 anchor | 增量 MI_LB ≤ 0 或不超 fold noise 或在 7bps 牆下 → NoGo |

**停損點（決策已定）**：**停在 Phase 2 增量 MI gate**，把數據交回再共同決定是否投 RL。

---

## 繼承的硬性教訓（必須遵守）

- **L-KRONOS-09**：|mi_edge|<0.015 必須 n≥5000 + bins≥20 複驗；n=1500 MI 估計在邊緣值會符號反轉。
- **L-KRONOS-11**：feature 過離線 gate ≠ RL 可用；舊 Phase B 因 direction-prediction collapse 失敗，
  換表徵無效。→ 本研究**只答「是否增量」，不投 RL**；即使過 gate，投 RL 前須先 debug direction collapse。
- **MCTS 紅線**：先過離線 MI gate 再投 RL；embedding 不直接餵 PPO value head、無 observation leakage。

---

## 風險

1. **量化損失**：OHLCV→BSQ token 有損，7bps 微結構可能被抹平（Phase 0a 直接測）。
2. **embedding 維度過擬合**：數百維 × 5 symbol；用 PCA + nested CV 緩解。
3. **生成式目標 ≠ 判別式 target**：embedding 為 next-token likelihood 優化，未必強調有方向 IC 的軸。
4. **domain shift**：Kronos 預訓練語料若偏高頻/股票，BTC 1min 可能 OOD（L-KRONOS-06 已見容量 scaling 反轉）。
5. **預期先驗偏空**：路徑 A 單標的全 GateFail；單標的臂大概率 null，賭注在 cross-sectional。

---

## 檔案規劃

| 路徑 | 職責 |
|------|------|
| `tools/kronos_embed/extract_kronos_embed.py` | 改自 `process2npy_kronos.py`：rolling anchor → `decode_s1` hidden state → 存 `Datas/{SYM}_1min_kembed.npy`（含 0a 重建誤差選項）|
| `tools/kronos_embed/kronos_embed_probe.py` | import `cross_sectional_probe` 的 `build_btc_v5`/`build_cs_features`；加 `build_kronos_embed_features`；baseline(v5+CS) vs augmented(+embed)；MI_LB Δ |
| `autoresearch/btcusdt_1min_kronos_embed/` | design / research_tree / reports / results TSV |
