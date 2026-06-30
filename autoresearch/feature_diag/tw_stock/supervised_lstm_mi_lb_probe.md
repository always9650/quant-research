# Feature Diagnostics Report

_Generated at: 2026-06-25T12:14:59_

# TW 監督式 LSTM MI-LB 方向／幅度探針

檢驗：用 RNN（`modules/network.py` 的 `LSTMFeaturesExtractor`，與 RL 同一顆）取代 tabular（Ridge/GBDT），能否在 V3 觀測上榨出 tabular 拿不到的方向／幅度訊號。**評估一律以 Barber–Agakov MI 下界（`mi_lower_bound`）對多 offset pooled null + positive control 為準，不用裸 IC**（RNN 裸 IC 因隱性正則化虛漲，見 L-KEMB-03）。

> 設定：TW 日線 `tw_daily.bars`（force_raw→V3 process）；tiers=['S', 'M', 'L']；targets=['direction', 'magnitude']；T=[20, 60]；readout horizons=[1, 5, 20]；3-class per-symbol Train-tercile；MI_LB = H(y)−CE（nats）；null = label-roll×20 重 refit；編碼器 hidden=64 layers=1，僅 Train fit、Val early-stop、標準化僅 Train。

## 判定規則（預先登記）

- **方向 Go** iff LSTM 方向 MI_LB 同時 (i) > null 95th pct、(ii) > tabular MI_LB、(iii) positive control 驗證 probe 有 power。否則 NoGo。
- **幅度** 同規則套 realized-vol 目標。
- **預先登記預測**：方向落 null 內（與 Kronos 一致 → 表徵非瓶頸、RNN 不破天花板）；幅度可能正（→ RNN 歸宿在 sizing/execution 非方向 alpha）。

## Positive control（probe power 驗證）

| tier | control | T | MI_LB(LSTM) | LSTM null95 | MI_LB(flat) | flat null95 | 判定 |
|---|---|---:|---:|---:|---:|---:|---|
| S | tabular-flat | 20 | — | — | +0.6207 | -0.0074 | ✅ 讀出器有 power |
| S | lstm-seq | 20 | +0.4357 | +0.0059 | +0.2443 | — | ✅ LSTM 抓到時序訊號（flat 抓不到） |
| S | tabular-flat | 60 | — | — | +0.6117 | -0.0085 | ✅ 讀出器有 power |
| S | lstm-seq | 60 | +0.1567 | -0.0030 | +0.0828 | — | ✅ LSTM 抓到時序訊號（flat 抓不到） |
| M | tabular-flat | 20 | — | — | +0.6424 | -0.0075 | ✅ 讀出器有 power |
| M | lstm-seq | 20 | +0.5069 | -0.0014 | +0.2563 | — | ✅ LSTM 抓到時序訊號（flat 抓不到） |
| M | tabular-flat | 60 | — | — | +0.6387 | -0.0040 | ✅ 讀出器有 power |
| M | lstm-seq | 60 | +0.2453 | -0.0018 | +0.1336 | — | ✅ LSTM 抓到時序訊號（flat 抓不到） |
| L | tabular-flat | 20 | — | — | +0.6509 | -0.0008 | ✅ 讀出器有 power |
| L | lstm-seq | 20 | +0.5116 | +0.0047 | +0.2583 | — | ✅ LSTM 抓到時序訊號（flat 抓不到） |
| L | tabular-flat | 60 | — | — | +0.6514 | -0.0048 | ✅ 讀出器有 power |
| L | lstm-seq | 60 | +0.2944 | -0.0025 | +0.1361 | — | ✅ LSTM 抓到時序訊號（flat 抓不到） |

> `posctrl-tabular-flat`：標籤 = 當前列特徵線性組合 → 證 HGB/MI_LB 讀出器在此 n 偵測得到已知訊號。
> `posctrl-lstm-seq`：標籤 = `feat[t]−feat[t−T/2]`（只有看整個窗才解得開的時序差分）→ LSTM 須 MI_LB ≫ null 且 ≫ flat，證 RNN probe 有抓時序結構的 power。

## 方向（forward log-return）：LSTM vs tabular vs null（MI_LB，nats）

> `signal` = MI_LB > null95 **且** MI_LB > 0.002（MI≥0；負值僅是過擬合底，微幅超過負 null band 不算訊號）。`>tab` = LSTM MI_LB 明顯高於 tabular。

| tier | T | h | n_test | H(y) | MI_LB(LSTM) | LSTM null95 | MI_LB(tab) | tab null95 | LSTM signal | LSTM>tab |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|
| S | 20 | 1 | 30000 | 1.087 | -0.0130 | -0.0119 | -0.0142 | -0.0178 | ⚪ | ⚪ |
| S | 20 | 5 | 30000 | 1.086 | -0.0698 | -0.0199 | -0.1094 | -0.0229 | ⚪ | ✅ |
| S | 20 | 20 | 30000 | 1.084 | -0.1298 | -0.0352 | -0.3222 | -0.0447 | ⚪ | ✅ |
| S | 60 | 1 | 30000 | 1.087 | -0.0119 | -0.0134 | -0.0090 | -0.0144 | ⚪ | ⚪ |
| S | 60 | 5 | 30000 | 1.087 | -0.0761 | -0.0202 | -0.1221 | -0.0229 | ⚪ | ✅ |
| S | 60 | 20 | 30000 | 1.085 | -0.1401 | -0.0360 | -0.3158 | -0.0500 | ⚪ | ✅ |
| M | 20 | 1 | 30000 | 1.091 | +0.0081 | -0.0122 | +0.0142 | -0.0155 | ✅ | ⚪ |
| M | 20 | 5 | 30000 | 1.091 | -0.0169 | -0.0144 | -0.0258 | -0.0142 | ⚪ | ✅ |
| M | 20 | 20 | 30000 | 1.092 | -0.0492 | -0.0179 | -0.0931 | -0.0222 | ⚪ | ✅ |
| M | 60 | 1 | 30000 | 1.091 | +0.0076 | -0.0119 | +0.0123 | -0.0142 | ✅ | ⚪ |
| M | 60 | 5 | 30000 | 1.091 | -0.0178 | -0.0124 | -0.0251 | -0.0150 | ⚪ | ✅ |
| M | 60 | 20 | 30000 | 1.092 | -0.0487 | -0.0133 | -0.0989 | -0.0197 | ⚪ | ✅ |
| L | 20 | 1 | 30000 | 1.093 | +0.0057 | -0.0087 | +0.0093 | -0.0091 | ✅ | ⚪ |
| L | 20 | 5 | 30000 | 1.094 | -0.0155 | -0.0109 | -0.0152 | -0.0096 | ⚪ | ⚪ |
| L | 20 | 20 | 30000 | 1.096 | -0.0302 | -0.0081 | -0.0603 | -0.0093 | ⚪ | ✅ |
| L | 60 | 1 | 30000 | 1.093 | +0.0080 | -0.0075 | +0.0102 | -0.0093 | ✅ | ⚪ |
| L | 60 | 5 | 30000 | 1.094 | -0.0116 | -0.0113 | -0.0193 | -0.0119 | ⚪ | ✅ |
| L | 60 | 20 | 30000 | 1.096 | -0.0319 | -0.0061 | -0.0693 | -0.0108 | ⚪ | ✅ |

## 幅度（realized vol）：LSTM vs tabular vs null（MI_LB，nats）

> `signal` = MI_LB > null95 **且** MI_LB > 0.002（MI≥0；負值僅是過擬合底，微幅超過負 null band 不算訊號）。`>tab` = LSTM MI_LB 明顯高於 tabular。

| tier | T | h | n_test | H(y) | MI_LB(LSTM) | LSTM null95 | MI_LB(tab) | tab null95 | LSTM signal | LSTM>tab |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|
| S | 20 | 1 | 30000 | 1.081 | -0.0148 | -0.0259 | -0.0126 | -0.0238 | ⚪ | ⚪ |
| S | 20 | 5 | 30000 | 1.048 | -0.0834 | -0.0615 | -0.0669 | -0.0677 | ⚪ | ⚪ |
| S | 20 | 20 | 30000 | 1.026 | -0.1785 | -0.0887 | -0.1487 | -0.1192 | ⚪ | ⚪ |
| S | 60 | 1 | 30000 | 1.081 | -0.0138 | -0.0246 | -0.0138 | -0.0240 | ⚪ | ⚪ |
| S | 60 | 5 | 30000 | 1.048 | -0.0772 | -0.0608 | -0.0610 | -0.0732 | ⚪ | ⚪ |
| S | 60 | 20 | 30000 | 1.026 | -0.1686 | -0.0950 | -0.1507 | -0.1361 | ⚪ | ⚪ |
| M | 20 | 1 | 30000 | 1.083 | +0.0150 | -0.0203 | +0.0196 | -0.0212 | ✅ | ⚪ |
| M | 20 | 5 | 30000 | 1.066 | +0.0156 | -0.0330 | +0.0206 | -0.0347 | ✅ | ⚪ |
| M | 20 | 20 | 30000 | 1.058 | -0.0227 | -0.0462 | -0.0256 | -0.0604 | ⚪ | ✅ |
| M | 60 | 1 | 30000 | 1.084 | +0.0171 | -0.0135 | +0.0207 | -0.0213 | ✅ | ⚪ |
| M | 60 | 5 | 30000 | 1.066 | +0.0242 | -0.0334 | +0.0310 | -0.0401 | ✅ | ⚪ |
| M | 60 | 20 | 30000 | 1.055 | -0.0228 | -0.0437 | -0.0275 | -0.0539 | ⚪ | ✅ |
| L | 20 | 1 | 30000 | 1.086 | +0.0144 | -0.0170 | +0.0180 | -0.0187 | ✅ | ⚪ |
| L | 20 | 5 | 30000 | 1.076 | +0.0272 | -0.0254 | +0.0285 | -0.0284 | ✅ | ⚪ |
| L | 20 | 20 | 30000 | 1.070 | +0.0030 | -0.0240 | -0.0033 | -0.0398 | ✅ | ✅ |
| L | 60 | 1 | 30000 | 1.088 | +0.0205 | -0.0131 | +0.0232 | -0.0135 | ✅ | ⚪ |
| L | 60 | 5 | 30000 | 1.075 | +0.0173 | -0.0211 | +0.0209 | -0.0276 | ✅ | ⚪ |
| L | 60 | 20 | 30000 | 1.072 | +0.0054 | -0.0235 | +0.0009 | -0.0330 | ✅ | ✅ |

## Go / NoGo 結論

- **方向：0/18 個 (tier×T×h) 同時 (MI_LB>null95 且>0) 且勝 tabular → NoGo。**
- **幅度：2/18 → NoGo（但「軸」本身有真訊號，見下）。**

### Probe power（先確認非 underpowered）

兩個 positive control 皆以巨大邊際觸發，證明 NoGo 是「真實不存在」非「測不到」：

- `posctrl-tabular-flat`：MI_LB **+0.61～+0.65** vs null95 ≈ −0.008（所有 tier）→ HGB/MI_LB 讀出器在此 n（test 30k）對已知 flat 訊號偵測力極強。
- `posctrl-lstm-seq`：LSTM MI_LB **+0.24～+0.51**（T=20）vs null95 ≈ 0，且 ≫ flat（+0.24～+0.26）→ **LSTM 臂能抽出 flat 看不到的純時序訊號**（標籤 = `feat[t−T/2]`，flat 只能靠自相關部分還原）。RNN probe 確實有抓 sequence 結構的 power。

### 預測 vs 實測對照

| 預先登記預測 | 實測 | 對照 |
|---|---|---|
| 方向落 null 內（Kronos 一致 → 表徵非瓶頸、RNN 不破天花板） | h≥5 LSTM MI_LB 全落 null 內或更負；唯一正 MI 在 h=1（M/L，**+0.006～+0.008 nats，<H 的 1%**），且該處 **tabular ≥ LSTM**（M h1：tab +0.014 > lstm +0.008）。RNN 在任何 cell 都沒贏 tabular 出真訊號 | ✅ **完全符合** |
| 幅度可能正（→ RNN 歸宿在 sizing/execution 非方向 alpha） | realized-vol MI_LB **10/18 cell 超 null 且為正**（M/L，h=1/5，+0.014～+0.027 nats）→ 波動確實可預測（vol clustering 真實）。**但每個有實質訊號的 cell，tabular ≥ LSTM**；唯二「LSTM>tab」落在 L h=20，那裡 tabular 已過擬合塌到 ≈0、LSTM 只以 +0.003～+0.005 微幅勝出（非新訊號） | ✅ 幅度軸有真訊號（符合預測），但 **RNN 並未在表徵層贏過 tabular** |

### 關鍵 lesson

1. **RNN 不破方向天花板（NoGo）。** 與 [[project_kronos_embed_campaign]]（更強的預訓練序列 Transformer 兩臂全落 null）一致：把 tabular 換成 RNN，在 V3 觀測上榨不出方向 MI。方向唯一的正 MI 是 h=1 短期自相關（均值回歸），tabular 早已吃滿。**瓶頸是觀測資訊量 + regime 非穩態，不是表徵層** ——本探針是對該假說的乾淨否證實驗，結論支持假說。

2. **幅度軸是真訊號、但屬「觀測層」非「表徵層」。** realized vol 的 MI_LB 穩定超 null（不像方向），證實 [[project_tw_supervised_bias_variance]] 的「波動因子（BB_Width / MS_Range / Regime_VolHigh）方向比動量穩」在 MI 下界層級成立。但 **RNN 與 GBDT 打平（多數 cell tabular 還略高）** → 這個可預測的波動訊號是觀測本身就帶、tabular 也拿得到的，不是 RNN 表徵獨有。**RNN 的唯一合理歸宿仍是 sizing / vol-targeting，但即使在那裡，GBDT 就夠了，不需要 RNN。**

3. **裸 IC vs MI 下界的價值再次驗證。** LSTM 裸 IC 會因隱性正則化虛漲（L-KEMB-03）；本探針一律以 MI 下界對多 offset pooled null + posctrl 判定，方向/幅度的 NoGo 才站得住。

### 不該做 / 該做

- **不投** 把 RL encoder 從 tabular-style 換 LSTM 來追方向 alpha（無增量 MI）。
- 若要用 RNN，僅在 **vol-targeting / 部位 sizing** 軸有意義，且須先確認 GBDT 不夠用（本探針顯示 GBDT 已等價）。
- 前進方向與 saga 既有結論一致：瓶頸在**觀測模態**（L2 / on-chain / 跨資產橫斷面），非序列表徵深度。

> 方法備註：編碼器在代表性 horizon（方向 h=5、幅度 h=20）shaped，representation 凍結後跨 horizon 探測（標準 representation-probe 設定）；幅度 h=1 為退化單 bar |r|（`_lib.compute_realized_vol` min_periods 對 h=1 無效，工具內就地以 |r_{t+1}| 處理，不改共用 `_lib`）。null = label-roll×20 重 refit（破壞 feature↔label 對齊、保留標籤邊際與自相關 → 對 vol clustering 自相關穩健）。
