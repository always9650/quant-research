# Closure — btcusdt_1min_kronos_forecast

> 狀態：**Phase B 500k probe 完成 → GateFail-PhaseB；campaign 結案**。
> T001-base Keep 被 n=5000 複驗推翻；唯一存活 mini@1hour h=240（n=5000 mi_edge=+0.003）。
> Phase B seed=42 500k：Kronos 特徵正確載入（pipeline 驗證），但無法改善 direction-prediction collapse，軌跡與 baseline 無異（CAGR=-1, total_assets~$1800, dir_acc=0.499）。

---

## 立項

用 Kronos（金融 K 線 foundation model）的 **forecast-as-feature**（路徑 A）取代
`realtime_dataprocessor_v2.py`。核心張力：
- 支持面：mcts_oracle 結案 root cause = observation 缺訊號 → Kronos 注入 learned prior 對症。
- 警告面：p0v2 lesson「V2 表徵層不是瓶頸，reward shaping 才是」→ 換表徵未必改善績效。

故本 campaign **不直接投 RL**，先做離線 IC/oracle-MI gate（P-RL-10 先論證 edge）。

---

## 方法

- Lookahead-safe rolling anchor：每個 anchor i 只餵 `data[i-512+1:i+1]`，預測 t+1..t+pred_len
- Momentum null 對照：以過去 h 步 realized return 為基準
- 三模型公平比較（ctx=512 固定）：mini(4.1M) / small(24.7M) / base(102.3M)
- FP16 autocast + batch_size=64：RTX 4060 Ti 16.9GB，實際 VRAM 使用 ~2.4GB

---

## 結果（test split）

### n=1500 初測（bins=10，已被 n=5000 複驗修正）

| model | 最佳 horizon | IC_kronos | IC_edge | MI_edge | n=1500 verdict | n=5000 verdict |
|---|---|---:|---:|---:|---|---|
| mini (4.1M) | h=240 | 0.038 | +0.073 | -0.021 | Refine | — |
| small (24.7M) | h=240 | 0.054 | +0.089 | -0.007 | GateFail | — |
| base (102.3M) | h=5 | 0.031 | +0.036 | +0.010 | ~~Keep~~ | **GateFail** |
| base | h=240 | 0.040 | +0.075 | +0.004 | ~~Keep~~ | **GateFail** |

### n=5000 複驗（bins=20，base@1min 全 horizon）

| h | IC n=5000 | IC_edge n=5000 | MI_edge n=5000 | verdict |
|--:|----------:|---------------:|---------------:|---------|
| 5 | -0.004 | +0.068 | -0.026 | Fail |
| 30 | +0.028 | +0.086 | -0.008 | GateFail |
| 60 | +0.044 | **+0.111** | -0.005 | GateFail |
| 240 | +0.056 | **+0.107** | -0.009 | GateFail |

**n=5000 結論**：base@1min **全 horizon GateFail**；IC_edge 強（0.07~0.11）但 MI_edge 全負。
T001 的 Keep 判定是假陽性，源自 n=1500 MI 估計偏差。

### Phase B RL 結果（T003, seed=42, 500k steps）

| eval 時間點 | CAGR | Sortino | WinRate | total_assets | 備註 |
|---|---|---|---|---|---|
| ~163k steps | +9.4% | inf | 1.00 | $11,717 | 僅 2.5 trades，degenerate best model |
| ~327k steps | -100% | -6.45 | 0.577 | $1,825 | slow-bleed 開始 |
| ~490k steps | -100% | -0.49 | 0.615 | $1,816 | 清算收尾 |

**Phase B 結論**：Kronos_h240 特徵正確整合（75 features, v2+kronos npy 驗證無誤），但 RL 行為與無 Kronos 的 baseline 完全一致。Direction-prediction collapse（dir_acc h5=0.499 ≈ random）是主導因素，換表徵無法修補。

---

## Lessons（baseline.md §C 候選）

### L-KRONOS-01：Kronos 在短視野（h=1）不可用，h≥5 起才有 IC edge

- 實測：h=1 三模型 IC 全為負，momentum h=1 IC=+0.012 反而有效
- Why：foundation model 預測擅長中長視野趨勢，1 分 K 的微觀噪音主導短視野
- How to apply：Kronos 特徵設計時排除 h=1 horizon；如需 1 分鐘特徵，保留原始 momentum

### L-KRONOS-02：Small 的 IC edge 最高（0.089）但 MI 不如 base，排序信號 ≠ 信息量

- 實測：small h=240 ic_edge=0.089 > base ic_edge=0.075，但 mi_edge(small)=-0.007 < mi_edge(base)=+0.004
- Why：MI 衡量非線性相依，small 可能預測分布集中（variance 小）→ 排序保留但信息量低
- How to apply：觀察 edge 時同時看 IC + MI；IC edge 不足以單獨判斷 edge，需 MI corroborate

### L-KRONOS-03：Base(102M) 存在 capacity threshold，小模型不符 MI gate

- 實測：mini/small 的 mi_edge 全程 < 0，base 在 h=5/240 mi_edge > 0
- Why：BTC 1min 的非線性結構需要足夠大的 prior；mini/small 不足以在 MI 層面超越 momentum
- How to apply：若未來嘗試 forecast-as-feature，最小應用模型為 base 等級（100M+ params）

---

## Phase B 規劃

1. **Materialize**：用 base model 對全資料 rolling forecast
   ```bash
   # 生成 pred_ret per horizon → Datas/BTCUSDT_1min_kronos.npy
   uv run python tools/process2npy_kronos.py --kronos-model base --horizons 5 30 60 240
   ```
2. **特徵整合**：在 v2 processor 新增 `KronosFeatures` group（或 new processor_version=`kronos`）
3. **RL 訓練**：沿用 baseline.md §A btcusdt_1min 冠軍參數，只改 `data.processor_version`

---

### L-KRONOS-04：模型容量 > context 長度（4.1M × 2048 ctx 輸給 102.3M × 512 ctx）

- 實測：mini-2k h=5 mi_edge=+0.003 vs base-512 h=5 mi_edge=+0.010；base 勝
- Why：mini 模型容量不足以整合 2048 bar 的長程資訊，過多 context 在中長 horizon (h≥30) 反而退步
- How to apply：優先提升模型容量；僅在容量已足夠時才考慮拉長 context

### L-KRONOS-05：1hour 是 Kronos 的最佳 operating frequency（T002）

- 實測：mini@1hour h=240 (n=5000) IC=0.045, MI_edge=+0.003；Keep confirmed
- Why：1hour bar 消除高頻噪音、保留趨勢結構；Kronos 的預測優勢在此頻率下最顯著
- How to apply：若使用 forecast-as-feature，1hour Kronos 特徵（h=240 視野）是可靠候選；1min 次之（需 base model）；15min 建議排除

### L-KRONOS-06：容量 scaling 在 1hour 完全反轉（mini > small > base）

- 實測：1hour h=5 n=1500 IC：mini=0.050 > small=0.030 > base=-0.002；n=5000 複驗 mini h=5 IC 跌至 0.008（假陽性），但 h=240 IC 穩定（0.045）
- Why：推測 Kronos 訓練資料以高頻為主 → base 過擬合 1min patterns，對 1hour domain shift 泛化較差；mini 低容量形成隱性正則化
- How to apply：在 1hour 頻率使用 Kronos 時，優先用 mini；但需 n≥5000 驗證，不可只靠 n=1500

### L-KRONOS-07：15min × h=240（=60hr）是 Momentum 陷阱

- 實測：15min h=240 的 IC_momentum=+0.038（正值），全模型 ic_edge < -0.060
- Why：BTC 的 2-3 天多日趨勢有動量持續性，Kronos 在此視野完全無法超越 trivial trend
- How to apply：15min 頻率若要用 Kronos，限制 h≤30（≤7.5hr）；h=240 絕對不可用

### L-KRONOS-08（修正）：1hour mini 僅 h=240 可靠，h=5 是假陽性

- n=1500 實測：mini@1hour h=5 IC=0.050, MI_edge=+0.002 → 看起來 Keep
- n=5000 複驗：mini@1hour h=5 IC=0.008, MI_edge=-0.011 → **假陽性**（n=1500 錨點抽樣偏差）
- n=5000 h=240：IC=0.045 ≥ 0.02, MI_edge=+0.003 > 0 → **Keep 確認（margin）**
- How to apply：Phase B Option B 僅用 h=240 特徵；h=5 排除；Phase B 前必須以 n≥5000 驗證所有邊緣值

### L-KRONOS-09：n=1500 MI 估計在邊緣值（|mi_edge|<0.015）不可信

- 實測：mini@1hour h=5 mi_edge n=1500=+0.002 → n=5000=-0.011（符號反轉）；base@1min h=5 mi_edge n=1500=+0.010 → n=5000=-0.026（符號反轉）
- Why：n=1500 bins=10 共 100 格，平均每格 15 點；MI 對 2D histogram 的 sparse bin 很敏感；錨點間隔大導致樣本代表性不足
- How to apply：**標準**：|mi_edge|<0.015 的結果必須以 n≥5000 + bins=20 複驗才可信；gate 的 mi_edge 門檻實際上需要 n=5000 才能可靠估計

### L-KRONOS-11：Kronos forecast-as-feature 通過離線 gate，但無法修補 RL 層 direction-prediction collapse

- 實測：T003 seed=42 500k — dir_acc h5=0.499（≈ random），CAGR=-1.0，total_assets~$1800；軌跡與無 Kronos baseline 無異
- Why：IC/MI gate 驗證的是「特徵對未來 return 的線性/非線性相關」，不等於「RL agent 能利用此特徵做出正確方向預測」。direction-prediction collapse 根因在 reward signal / agent 學習，換表徵無法繞過此問題
- How to apply：feature edge（IC/MI gate）是必要條件，非充分條件；若 baseline 已確認 direction-prediction collapse，應先修 reward/architecture 層再驗 feature 增量效果

### L-KRONOS-10：base@1min T001 Keep 是假陽性（n=5000 全 GateFail）

- 實測：n=1500 base@1min h=5 mi_edge=+0.010, h=240 mi_edge=+0.004 → n=5000 全 5 horizon MI_edge<0（最佳：h=240 -0.009）
- IC_edge 在 n=5000 反而更強（h=60 +0.111, h=240 +0.107），代表 Kronos-base 有強線性排名能力，但無非線性資訊超越 momentum
- Why：n=1500 MI 在 ±0.015 範圍內不穩定；base@1min 的真實 mi_edge 全為負，n=1500 的正值是估計誤差
- How to apply：gate 必須以 n≥5000 + bins=20 為準；IC_edge 強（>0.1）但 MI 負代表「linear ranker，非 nonlinear signal」，需另外評估此類 feature 在 RL 中的可用性

---

## Phase B 路線選項（T001v 複驗後最終更新）

### n=5000 驗證後存活者

| 選項 | 特徵來源 | 模型 | horizon | IC(n=5k) | MI_edge(n=5k) | gate | 備註 |
|------|---------|------|---------|--------:|--------------:|------|------|
| **B（唯一存活）** | 1hour | mini(4.1M) | h=240 | 0.045 | **+0.003** | **Keep(margin)** | 需 1hour→1min 特徵映射 |
| A'（IC-only 寬鬆）| 1min | base(102M) | h=60 | 0.044 | -0.005 | GateFail | IC_edge=+0.111 強，但 MI 門失敗 |

### 決策（已確認）

**嚴格 gate** → **Option B：mini@1hour h=240**

Phase B 技術計畫：

1. **Materialize**（新工具 `tools/process2npy_kronos.py`）
   - 讀取 `BTCUSDT_1hour_OHLCV.npy`，rolling anchor 全資料（非僅 test split）
   - 每個 1hour anchor → mini ctx=512 → pred_close[240] → `pred_ret_240 = log(pred_close[240]/close_0)`
   - Lookahead-safe：anchor i 只看 data[i-511:i+1]
   - 輸出：per-hour timestamp + pred_ret_240，存為 `Datas/BTCUSDT_kronos_1h240.npy`

2. **1hour→1min 對齊**
   - 對每個 1min bar 時間戳 t，取 `floor(t, 1h)` 對應的 kronos 預測值
   - 特徵在每小時刷新一次，小時內維持常數（step function）
   - 實作：forward-fill 將 1hour kronos npy 展開至 1min 時間軸

3. **特徵整合**
   - 在 `modules/processors/core/` 新增 `kronos_features.py`
   - 繼承 `BaseFeatureGroup`，介面 `compute(df, hp) → df`，讀取 forward-filled kronos npy
   - 在 `realtime_dataprocessor_v2.py` 新增 `KronosFeatures` group（`enable_kronos_features` flag）

4. **RL 訓練**（✅ 完成）
   - seed=42 500k probe：CAGR=-1.0，GateFail-PhaseB
   - seed=123 / seed=0：用戶中斷，未執行

---

## Open threads

- **15min 排除確認**（✅ 完成）：所有模型在 15min 均不通過 gate
- **mini-2k 結論**（✅ 完成）：base(102M, 512ctx) > mini(4.1M, 2048ctx)，容量優先確認
- **mini@1hour h=5 假陽性**（✅ 完成）：n=5000 確認假陽性，h=5 改為 Refine
- **base@1min T001 假陽性**（✅ 完成）：n=5000 全 GateFail，T001-base Keep 判定作廢
- **Phase B RL 驗證**（✅ 完成）：seed=42 500k → GateFail-PhaseB；Kronos 特徵 pipeline 驗證通過，但 direction-prediction collapse 主導，換表徵無效（L-KRONOS-11）
- **破局路徑**：依 baseline.md 最高優先 → debug direction prediction（Win Rate < 0.50 根因）
