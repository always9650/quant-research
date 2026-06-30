# 以互資訊下界探針檢驗循環神經網路表徵能否突破台股日線的方向與幅度可預測性天花板

**A Mutual-Information Lower-Bound Probe of Whether Recurrent Representations Break the Directional and Magnitude Predictability Ceiling on Taiwan Daily Equities**

---

## 摘要（Abstract）

強化學習量化交易系統常假設「換用更強的時序編碼器（如 LSTM／Transformer）即可從市場觀測中萃取更多 alpha」。本研究對此假說做一次乾淨的否證實驗：在台股日線（`tw_daily.bars`，V3 特徵共 92 維）上，將強化學習擬使用的同一顆循環編碼器 `LSTMFeaturesExtractor` 加一個輕量分類頭做監督訓練，凍結其表徵後，量化其對「方向（未來對數報酬）」與「幅度（未來已實現波動）」的可預測性，並與表格式基線（HistGradientBoosting，以下簡稱 GBDT）並排比較。為避免循環網路裸 IC 因隱性正則化而虛漲，評估一律採用 **Barber–Agakov 互資訊下界（MI lower bound）**，對照一個 **20-offset 標籤輪轉的 pooled 虛無分布（null）**，並以兩個 **正控制（positive control）** 證明探針具備檢定力。在 S／M／L 三個資料規模層級（39／120／300 檔）上，結果為：**方向 0/18 通過、幅度 2/18 通過（實質亦為 NoGo）**。循環表徵在任一格點都未在「具實質訊號處」勝過 GBDT；方向唯一的正向 MI 出現在 h=1（+0.006~0.008 nats，不足目標熵的 1%），且該處 GBDT 不劣於 LSTM；幅度軸雖帶有穩定超越 null 的真實可預測訊號（波動聚集／GARCH），但每一個訊號實質的格點 GBDT 皆不劣於 LSTM。結論是：**瓶頸在於觀測本身的資訊量與市場機制（regime）非穩態，而非表徵層的深度或時序記憶能力**。此結論與先前 Kronos 預訓練序列 Transformer 探針（更強的編碼器，兩臂皆落於 null 內）一致。

**關鍵詞**：互資訊下界、表徵學習、時序探針、可預測性天花板、波動聚集、強化學習量化交易

---

## 1. 引言

### 1.1 研究問題

在以 PPO + Transformer/LSTM 為核心的強化學習交易系統中，一個反覆出現的工程直覺是：若策略表現不佳，應換用更具表達力的觀測編碼器。然而「表徵層是瓶頸」這一假說很少被直接、可否證地檢驗。本研究提出一個明確的虛無假設與其對立：

- **H0（表徵非瓶頸）**：在相同觀測下，循環編碼器（LSTM）所能萃取的方向／幅度可預測性，不超過表格式模型（GBDT）對同一觀測單列特徵所能萃取者。
- **H1（表徵是瓶頸）**：LSTM 能利用時序窗內的歷史結構，萃取出 GBDT（僅見當前列）拿不到的增量可預測性。

若 H1 成立，應觀察到「LSTM 的 MI 下界同時超越 null 並明顯高於 GBDT」。若 H0 成立，兩者應等價，且皆落於或接近 null。

### 1.2 為何用互資訊下界而非 IC

循環網路的原始秩相關（IC）會因隱性正則化而虛漲：在訓練樣本上，RNN 可對高維雜訊形成看似有結構的擬合，使 OOS IC 顯著但不具可交易資訊（前期 Kronos 子專案 lesson L-KEMB-03）。因此本研究的特徵力以資訊論量度為準——**Barber–Agakov 互資訊下界**：對任一分類器輸出的條件機率 $q(y\mid x)$，

$$\hat{I}_{\text{LB}} = H(Y) - \mathrm{CE}\big(Y,\, q(Y\mid X)\big) \le I(X;Y),$$

其中 $H(Y)$ 為目標的邊際熵、$\mathrm{CE}$ 為交叉熵（皆以 nats 計）。$\hat{I}_{\text{LB}}$ 唯有在分類器於 OOS 上「校準且具資訊」時才為正；過擬合或失校準會使其為負，故它對虛漲免疫。判定一律相對虛無分布而非絕對值。

---

## 2. 相關工作與既有結論

本實驗承接同一研究 saga 的數條結論：

1. **單因子 OHLCV 複合天花板 ~0.06（`project_ohlcv_composite_ic_ceiling`）**：XGBoost 二次組合與手工複合皆無法突破單因子 IC 天花板，OOS 甚至低於單因子。
2. **台股監督式偏差／方差基線（`project_tw_supervised_bias_variance`）**：Ridge／GBDT 跨 S/M/L 8× 資料量全 NoGo；更多資料只壓樣本內膨脹、不產生 OOS edge；台股第三種 regime 失效為「方向翻轉」而非幅度縮水；V3（53→92 特徵）只拉峰值 |IC|、不改偏差／方差結構。
3. **Kronos 隱藏嵌入探針（`project_kronos_embed_campaign`）**：比 LSTM 更強的預訓練序列 Transformer，其隱藏表徵在單標的與橫斷面兩臂的真實 Δ 皆落於 3-offset null 內；正控制 Δ 證明探針有檢定力。此即「同源 OHLCV 高維表徵打不破天花板」的最強既有證據。

上述工作多以 tabular 模型或預訓練 Transformer 嵌入為載體；**本研究首次以「RL 實際擬用的那一顆循環編碼器」直接做監督探針**，故所量到的是「該 RL 編碼器在此觀測上的方向／幅度上界」，對工程決策最為對齊。

---

## 3. 方法

### 3.1 編碼器與探測設定

編碼器沿用 `modules/network.py` 的 `LSTMFeaturesExtractor`（hidden=64、1 層、dropout=0.2），後接線性分類頭（3 類）。每一個 (tier, target, T) 以 Adam + 交叉熵在 Train 上訓練、於 Validation 早停（少 epoch、小模型，避免追求最佳化）。編碼器在一個**代表性 horizon**（方向 h=5、幅度 h=20）shaped 後，其表徵**凍結**，再以凍結後的嵌入跨所有讀出 horizon 探測——此為標準的「representation probe」設定，量的是固定表徵所暴露的資訊量。

讀出器（MI 下界估計器）對兩臂一致：取凍結嵌入（LSTM 臂）或當前列標準化特徵（tabular 臂）餵入同一組 GBDT 分類器，於 Test 取條件機率後計算 $\hat{I}_{\text{LB}}$。如此 LSTM 與 tabular 的差異純由「輸入表徵」造成，而非讀出器差異。

### 3.2 輸入、目標與離散化

- **輸入**：每個錨點 $t$ 取回看窗 $T\in\{20,60\}$ 的 V3 特徵序列；標準化僅用 Train 統計、per-symbol、無洩漏。
- **方向目標**：未來對數報酬 $r_{t\to t+h}=\log(C_{t+h}/C_t)$。
- **幅度目標**：未來已實現波動 $\mathrm{RV}_{t,h}=\sqrt{\sum_{i=1}^{h} r_{t+i}^2}$（h=1 退化為 $|r_{t+1}|$，工具內就地處理）。
- **離散化**：以 per-symbol 的 Train 三分位（tercile）切為 3 類後 pool，使各標的貢獻類別均衡、跨標的可比；$H(Y)\approx\ln 3=1.0986$。horizon $h\in\{1,5,20\}$（日線尺度）。

### 3.3 虛無分布（null）

對每一臂、每一格點，採 **20-offset 標籤輪轉重擬合（label-roll refit）**：將 pooled（跨標的串接、Train-tercile 平衡）標籤以大位移循環輪轉，破壞特徵↔標籤對齊，但保留標籤的邊際分布與其自身的自相關結構；重新擬合 GBDT 後計 $\hat{I}_{\text{LB}}$，得到 20 個 null 樣本。此設計對「幅度目標的波動聚集自相關」穩健——因為輪轉後標籤雖仍自相關，但與特徵解耦，模型無從利用，故 null 反映的是過擬合地板，而非被自相關污染的虛高地板。判定門檻取 null 的第 95 百分位。

### 3.4 正控制（positive control）

為證明「NoGo 是真實不存在而非探針無力」，設計兩個已知有訊號的合成目標：

- **posctrl-tabular-flat**：標籤 = 當前列特徵的固定線性組合 + 小雜訊 → 證明 GBDT/MI 下界讀出器在此樣本量下能偵測到已知 flat 訊號。
- **posctrl-lstm-seq**：標籤 = 窗內 $T/2$ 步前的某通道值（純時序資訊，當前列模型只能靠特徵自相關部分還原）→ 訓練 LSTM 編碼器後讀出，證明 **LSTM 臂能萃取 flat 看不到的序列結構**。

### 3.5 判定規則（預先登記）

> **方向 Go** 當且僅當 LSTM 方向 MI 下界同時：(i) 超越 null 第 95 百分位、(ii) 明顯高於 tabular MI 下界、(iii) 正控制驗證探針有檢定力。否則 NoGo。**幅度** 套用同一規則於已實現波動目標。
>
> 為避免「微幅超過負值 null band」被誤判為訊號（互資訊非負，負估計值僅為過擬合地板），另要求 MI 下界須明顯為正（> 0.002 nats）方計入 `signal`。

**預先登記之預測**：方向落於 null 內（與 Kronos 一致 → 表徵非瓶頸）；幅度可能為正（→ 循環網路的歸宿在 sizing/execution 而非方向 alpha）。報告須誠實對照預測與實測。

---

## 4. 實驗設定

| 項目 | 設定 |
|---|---|
| 資料 | 台股日線 `tw_daily.bars`，經 `DataLoader` force_raw → V3 即時 process，92 共同特徵 |
| 分級 | S=39（`configs/tw_stock.yaml`）、M=120、L=300（3-archetype balanced，`tiers_ML_symbols.json`） |
| 切分 | per-symbol Train/Validation/Test 依日期；標準化僅 Train；pooled panel；per-split ≥80 列 |
| 視窗／horizon | T∈{20,60}；讀出 h∈{1,5,20} |
| 取樣上限 | Train pooled ≤60k、Test=30k、null refit ≤25k（為 Go/NoGo 探針足夠，控制算力） |
| 估計器 | Barber–Agakov MI 下界（重用 `tools/mcts_oracle/sequence_joint_probe.mi_lower_bound`） |
| 算力 | Apple MPS；GBDT 讀出（環境無 lightgbm，以 HistGradientBoosting 替代） |
| 工具 | `tools/feature_diagnostics/tw_supervised_lstm_probe.py`（flag-gated standalone，預設不改現有行為） |

---

## 5. 結果

### 5.1 探針檢定力（先確認非 underpowered）

兩個正控制皆以巨大邊際觸發，故後續 NoGo 為「真實不存在」而非「測不到」：

| tier | 控制 | T | MI_LB(LSTM) | MI_LB(flat) | null95 |
|---|---|---:|---:|---:|---:|
| S | tabular-flat | 20 | — | **+0.621** | −0.007 |
| M | tabular-flat | 20 | — | **+0.642** | −0.007 |
| L | tabular-flat | 20 | — | **+0.651** | −0.001 |
| S | lstm-seq | 20 | **+0.436** | +0.244 | +0.006 |
| M | lstm-seq | 20 | **+0.507** | +0.256 | −0.001 |
| L | lstm-seq | 20 | **+0.512** | +0.258 | +0.005 |

`lstm-seq` 的 LSTM 臂遠超 null（≈0）且明顯高於僅見當前列的 flat（後者只能靠自相關部分還原），直接證明**循環探針有萃取時序結構的能力**——若方向／幅度上真有 GBDT 拿不到的序列訊號，此探針會看到。

### 5.2 方向（forward log-return）：NoGo（0/18）

代表性數值（完整表見附錄 A）：

| tier | T | h | MI_LB(LSTM) | LSTM null95 | MI_LB(tab) | signal | LSTM>tab |
|---|---:|---:|---:|---:|---:|:--:|:--:|
| M | 20 | 1 | +0.0081 | −0.0122 | **+0.0142** | ✅ | ⚪ |
| M | 20 | 5 | −0.0169 | −0.0144 | −0.0258 | ⚪ | ✅ |
| M | 20 | 20 | −0.0492 | −0.0179 | −0.0931 | ⚪ | ✅ |
| L | 60 | 1 | +0.0080 | −0.0075 | **+0.0102** | ✅ | ⚪ |
| S | 20 | 20 | −0.1298 | −0.0352 | −0.3222 | ⚪ | ✅ |

- 在 h≥5，LSTM 的 MI 下界**落於 null 內或更負**——無可萃取方向資訊。
- 唯一正向 MI 出現在 h=1（M/L），數值僅 **+0.006~0.008 nats（不足 $H(Y)$ 的 1%）**，且該處 **tabular ≥ LSTM**（如 M h=1：tab +0.0142 > lstm +0.0081）。此為短期自相關（均值回歸），GBDT 早已吃滿。
- 多處出現「LSTM > tabular」，但全在兩臂皆為負的 h=5/20——那是「LSTM 比過擬合更嚴重的 tabular 少負一些」的過擬合地板現象，非真實訊號。
- **同時滿足（MI 下界 > null 且 > 0）且勝 tabular 的格點數 = 0/18 → 方向 NoGo。**

### 5.3 幅度（realized vol）：軸有真訊號，但表徵層 NoGo（2/18）

代表性數值（完整表見附錄 B）：

| tier | T | h | MI_LB(LSTM) | LSTM null95 | MI_LB(tab) | signal | LSTM>tab |
|---|---:|---:|---:|---:|---:|:--:|:--:|
| M | 60 | 5 | +0.0242 | −0.0334 | **+0.0310** | ✅ | ⚪ |
| L | 20 | 5 | +0.0272 | −0.0254 | **+0.0285** | ✅ | ⚪ |
| L | 60 | 1 | +0.0205 | −0.0131 | **+0.0232** | ✅ | ⚪ |
| L | 20 | 20 | +0.0030 | −0.0240 | −0.0033 | ✅ | ✅ |
| L | 60 | 20 | +0.0054 | −0.0235 | +0.0009 | ✅ | ✅ |

- 幅度的 MI 下界在 M/L、h=1/5 **穩定超越 null 且為正（+0.014~0.027 nats）**，共 10/18 格點 LSTM `signal=True`——**已實現波動確實可預測**（波動聚集／GARCH 為真實統計事實）。此呼應監督式基線中「波動因子方向比動量穩」的結論，並在 MI 下界層級成立。
- **但每一個訊號實質的格點，tabular ≥ LSTM**（如 L h=5：tab +0.0285 ≳ lstm +0.0272）。唯二「LSTM > tab」落在 L h=20，那裡 tabular 已過擬合塌至 ≈0、LSTM 僅以 +0.003~0.005 nats 微幅勝出——非新訊號。
- **同時滿足訊號且勝 tabular = 2/18，且該 2 格實質為零 → 幅度（表徵層）NoGo。**

---

## 6. 討論

### 6.1 預測 vs 實測

| 預先登記預測 | 實測 | 對照 |
|---|---|---|
| 方向落 null 內（表徵非瓶頸、RNN 不破天花板） | h≥5 全落 null 內或更負；唯一正 MI 在 h=1 且 tabular ≥ LSTM | ✅ 完全符合 |
| 幅度可能正（RNN 歸宿在 sizing/execution） | 幅度軸 10/18 超 null 為正（真訊號），但每個實質格點 tabular ≥ LSTM | ✅ 軸符合；但增益非來自 RNN 表徵 |

### 6.2 核心詮釋

1. **方向：循環表徵不破天花板。** 與 `project_kronos_embed_campaign`（更強的預訓練序列 Transformer 兩臂全落 null）一致。把 tabular 換成 RNN，在 V3 觀測上榨不出增量方向 MI。
2. **幅度訊號屬「觀測層」而非「表徵層」。** 已實現波動的可預測性是觀測本身就攜帶、GBDT 也能取得的，並非循環表徵獨有。RNN 與 GBDT 在此打平（多數格點 tabular 還略高）。
3. **方法層面：MI 下界＋null＋正控制三件套是必要的。** 若僅看裸 IC，循環網路會虛漲；唯有相對 null 的 MI 下界、加上證明檢定力的正控制，NoGo 才站得住。

### 6.3 工程意涵

- **不投**「把 RL encoder 從 tabular-style 換成 LSTM 以追逐方向 alpha」——無增量 MI。
- 若要使用循環網路，僅在 **vol-targeting／部位 sizing** 軸有意義；但本探針顯示即使在該軸，**GBDT 已等價**，故引入 RNN 的邊際效益亦低。
- 研究前進方向應指向**觀測模態的擴充**（L2 簿、on-chain、跨資產橫斷面），而非加深序列表徵——此與整個 saga 的收斂結論一致。

---

## 7. 限制（Limitations）

1. **編碼器未調參**：本研究刻意不追求最佳 LSTM（小模型、少 epoch）。但正控制證明此規模已足以萃取時序訊號，故「不存在」的結論對模型容量不敏感；不過更大模型在更大資料上的行為未測。
2. **代表性 horizon shaping**：表徵在單一 horizon shaped 後跨 horizon 探測。雖為標準 representation-probe 設定，端到端 RL 訓練的表徵動態可能不同。
3. **僅日線、僅台股**：未涵蓋 1-min 頻率（先前發現 1-min 的 |IC| 高 ~10× 但屬不可交易的 bid-ask bounce）與其他市場。
4. **3 類離散化**：將連續目標降為 tercile 三分類會損失部分資訊；但對方向／幅度的「是否有可預測結構」之 Go/NoGo 判定足夠，且使 Barber–Agakov 下界與既有 harness 直接相容。
5. **取樣上限**：為控制算力對 pooled 樣本設上限（Test=30k）。先前監督式研究已證「更多資料只壓樣本內膨脹、不產生 OOS edge」，故此上限不影響 NoGo 方向。

---

## 8. 結論

在台股日線 V3 觀測上，將強化學習擬用的循環編碼器做監督探針、以 Barber–Agakov 互資訊下界對 null 與正控制判定，得到：**方向 NoGo（0/18）、幅度（表徵層）NoGo（2/18，實質為零）**。循環表徵在任一具實質訊號處皆未勝過表格式 GBDT；方向僅在 h=1 有不足 1% 熵的短期自相關（且 GBDT 不劣），幅度軸雖帶真實可預測訊號但屬觀測層、GBDT 等價取得。兩個正控制以巨大邊際確認探針具檢定力，故此為「真實不存在」之否證。綜合本 saga 的證據鏈，**可預測性的瓶頸在於觀測本身的資訊量與市場機制非穩態，而非時序表徵的深度**。後續資源應投入觀測模態的擴充，而非更深的序列編碼器。

---

## 附錄 A：方向完整結果（MI_LB，nats；test n=30000；$H(Y)\approx1.09$）

| tier | T | h | MI_LB(LSTM) | LSTM null95 | MI_LB(tab) | tab null95 | LSTM signal | LSTM>tab |
|---|---:|---:|---:|---:|---:|---:|:--:|:--:|
| S | 20 | 1 | −0.0130 | −0.0119 | −0.0142 | −0.0178 | ⚪ | ⚪ |
| S | 20 | 5 | −0.0698 | −0.0199 | −0.1094 | −0.0229 | ⚪ | ✅ |
| S | 20 | 20 | −0.1298 | −0.0352 | −0.3222 | −0.0447 | ⚪ | ✅ |
| S | 60 | 1 | −0.0119 | −0.0134 | −0.0090 | −0.0144 | ⚪ | ⚪ |
| S | 60 | 5 | −0.0761 | −0.0202 | −0.1221 | −0.0229 | ⚪ | ✅ |
| S | 60 | 20 | −0.1401 | −0.0360 | −0.3158 | −0.0500 | ⚪ | ✅ |
| M | 20 | 1 | +0.0081 | −0.0122 | +0.0142 | −0.0155 | ✅ | ⚪ |
| M | 20 | 5 | −0.0169 | −0.0144 | −0.0258 | −0.0142 | ⚪ | ✅ |
| M | 20 | 20 | −0.0492 | −0.0179 | −0.0931 | −0.0222 | ⚪ | ✅ |
| M | 60 | 1 | +0.0076 | −0.0119 | +0.0123 | −0.0142 | ✅ | ⚪ |
| M | 60 | 5 | −0.0178 | −0.0124 | −0.0251 | −0.0150 | ⚪ | ✅ |
| M | 60 | 20 | −0.0487 | −0.0133 | −0.0989 | −0.0197 | ⚪ | ✅ |
| L | 20 | 1 | +0.0057 | −0.0087 | +0.0093 | −0.0091 | ✅ | ⚪ |
| L | 20 | 5 | −0.0155 | −0.0109 | −0.0152 | −0.0096 | ⚪ | ⚪ |
| L | 20 | 20 | −0.0302 | −0.0081 | −0.0603 | −0.0093 | ⚪ | ✅ |
| L | 60 | 1 | +0.0080 | −0.0075 | +0.0102 | −0.0093 | ✅ | ⚪ |
| L | 60 | 5 | −0.0116 | −0.0113 | −0.0193 | −0.0119 | ⚪ | ✅ |
| L | 60 | 20 | −0.0319 | −0.0061 | −0.0693 | −0.0108 | ⚪ | ✅ |

## 附錄 B：幅度完整結果（MI_LB，nats；test n=30000）

| tier | T | h | MI_LB(LSTM) | LSTM null95 | MI_LB(tab) | tab null95 | LSTM signal | LSTM>tab |
|---|---:|---:|---:|---:|---:|---:|:--:|:--:|
| S | 20 | 1 | −0.0148 | −0.0259 | −0.0126 | −0.0238 | ⚪ | ⚪ |
| S | 20 | 5 | −0.0834 | −0.0615 | −0.0669 | −0.0677 | ⚪ | ⚪ |
| S | 20 | 20 | −0.1785 | −0.0887 | −0.1487 | −0.1192 | ⚪ | ⚪ |
| S | 60 | 1 | −0.0138 | −0.0246 | −0.0138 | −0.0240 | ⚪ | ⚪ |
| S | 60 | 5 | −0.0772 | −0.0608 | −0.0610 | −0.0732 | ⚪ | ⚪ |
| S | 60 | 20 | −0.1686 | −0.0950 | −0.1507 | −0.1361 | ⚪ | ⚪ |
| M | 20 | 1 | +0.0150 | −0.0203 | +0.0196 | −0.0212 | ✅ | ⚪ |
| M | 20 | 5 | +0.0156 | −0.0330 | +0.0206 | −0.0347 | ✅ | ⚪ |
| M | 20 | 20 | −0.0227 | −0.0462 | −0.0256 | −0.0604 | ⚪ | ✅ |
| M | 60 | 1 | +0.0171 | −0.0135 | +0.0207 | −0.0213 | ✅ | ⚪ |
| M | 60 | 5 | +0.0242 | −0.0334 | +0.0310 | −0.0401 | ✅ | ⚪ |
| M | 60 | 20 | −0.0228 | −0.0437 | −0.0275 | −0.0539 | ⚪ | ✅ |
| L | 20 | 1 | +0.0144 | −0.0170 | +0.0180 | −0.0187 | ✅ | ⚪ |
| L | 20 | 5 | +0.0272 | −0.0254 | +0.0285 | −0.0284 | ✅ | ⚪ |
| L | 20 | 20 | +0.0030 | −0.0240 | −0.0033 | −0.0398 | ✅ | ✅ |
| L | 60 | 1 | +0.0205 | −0.0131 | +0.0232 | −0.0135 | ✅ | ⚪ |
| L | 60 | 5 | +0.0173 | −0.0211 | +0.0209 | −0.0276 | ✅ | ⚪ |
| L | 60 | 20 | +0.0054 | −0.0235 | +0.0009 | −0.0330 | ✅ | ✅ |

## 附錄 C：可重現性

```bash
uv run python tools/feature_diagnostics/tw_supervised_lstm_probe.py \
  --tiers S M L --targets direction magnitude \
  --t-windows 20 60 --horizons 1 5 20 --null-offsets 20 \
  --pool-cap 60000 --test-cap 30000 --val-cap 20000 --null-cap 25000 \
  --dump-tsv <scratch>/lstm_probe.tsv
```

- 編碼器：`modules/network.py:LSTMFeaturesExtractor`（hidden=64, layers=1, dropout=0.2）。
- MI 下界：`tools/mcts_oracle/sequence_joint_probe.mi_lower_bound`（Barber–Agakov，$H(Y)-\mathrm{CE}$）。
- 資料管線：`tools/feature_diagnostics/_lib.load_and_process_symbol`（force_raw → V3）。
- 評估報告：`autoresearch/feature_diag/tw_stock/supervised_lstm_mi_lb_probe.md`。

## 參考（內部研究檔）

- `project_kronos_embed_campaign` — 預訓練序列 Transformer 嵌入探針（兩臂全落 null；MI-LB null-offset + 正控制 harness 之來源）。
- `project_tw_supervised_bias_variance` — 台股監督式（Ridge/GBDT）IC／偏差／方差基線（單因子天花板、regime 方向翻轉）。
- `project_ohlcv_composite_ic_ceiling` — OHLCV 複合 IC 天花板 ~0.06。
- `project_ic_bias_variance_crossmarket` — 跨市場 IC 偏差-方差量化（regime 非穩態主導）。
