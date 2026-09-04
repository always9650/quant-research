# Design — xasset_daily_attention（跨標的 attention × 總經 conditioning，日線配置層）

> **假設**：Transformer 在本 saga 三次單標的「跨時間」探針皆未勝 HGB（L-CAA09、tw LSTM 0/18、tinyTF gate_001）。
> 唯一 OOS 真訊號來自 cross-sectional（cross_asset_alloc）。本 campaign 檢驗：把 attention 用在**跨標的 token 集合**
> （crypto 池 + 可交易 macro 載體 + FRED conditioning token），是否在**日線配置層**產生 (i) 超越 HGB 串接基線（A+）的
> 表徵增量、(ii) 超越 equal-weight TSMOM 池的淨 edge。零 RL、零 frozen 讀取（dev ≤ 2024-12-10，OOS_START 2024-12-11 不動）。

## 預先登記（2026-09-04，四輪討論定案，不得事後改）

### 資料（Phase 0）
- crypto 池 9 幣（BTC/ETH/BNB/XRP/ADA/TRX/DOGE/SOL/AVAX）Binance 1d API 全歷史；與既有 1min raw 重採樣交叉驗證（p0_pit_audit）。
- macro 載體（可交易、AdjClose 總報酬）：PAXG（24/7 黃金）、GLD、TLT、IEF、UUP、SPY、QQQ、ACWI、USO；conditioning token：
  10Y−2Y 期差、DFII10 實質殖利率、WALCL 4 週變化、M2 yoy、VIX、TNX 5 日變化（FRED 發布延遲 1/2/30 天 + macro shift 1）。
- carry：9 幣 fapi 真實 funding（2019-09 起）→ `carry7` token 特徵 + 績效扣除；ETF carry 內嵌總報酬。
- 對齊：日線 UTC、macro shift ≥1（shift 0 亦合法差 3h，僅作敏感度不入探針）、fresh mask 欄。
- 週末三網格：7d（主）/ 5d（週末併週一）/ drop_wkd（刪週末對照）。Dukascopy 1h 此環境不可達（429→timeout），已記錄。
- BTC 定位 = 高 beta 流動性資產非避險；token 角色不寫入模型。

### Label（純 log return，不含成本）
| label | 定義 | 回答 |
|---|---|---|
| `r{h}` 主 | h 日 log return / (σ60·√h)，per-asset **fold-train** 三分位 → 3 類 | 單資產方向 |
| `cs{h}` | 同上但先對 crypto 池去均值 | selection |
| `pool{h}` | crypto 池等權 h 日報酬符號（日級一列，2 類） | timing（macro conditioning 該答的） |
| `net{h}` 次 | (r − 2×5bps − h 日 funding)/σ 三分位；**預期與主 label 排序相同** | 成本敏感對照 |
h ∈ {5, 20} = 再平衡週期，不掃。WF K=3 expanding，train 尾端 purge h bar。每 label 各配 label-roll refit null（20 offsets，p95）。

### Phase 1 三臂同讀出器（MI-LB, Barber–Agakov nats）
| 臂 | 輸入 | 模型 |
|---|---|---|
| A | 資產自身 14 維 per-bar 特徵 + asset id | HGB |
| A+ | A + 其他 18 token × 14 特徵橫向串接 + fresh mask（attention 的表格等價物） | HGB |
| C | 19 token × T=20 天序列 → 小 Transformer（d64、2 層、4 頭）監督於 `r5` 後**凍結**，crypto token 嵌入 → 同一 HGB 讀出 | Transformer→HGB |
**Go**：C 同時 (i) > null p95、(ii) > +0.002 nats、(iii) > A+ + 0.002 nats，且每 fold 多數成立。只勝 A 不勝 A+ = 「看到其他資產」本身的增量，HGB 串接即可拿到，不算 Transformer 增量。
正控制：(P1) tabular-flat 合成標籤（A 臂須解）；(P2) 跨資產×跨時間交互合成標籤 `SPY.ret5[t−T/2] × sign(VIX regime[t])`（僅 C 可解；A+ 只見當列）。

### Phase 2 歸因 ablation（僅 Phase 1 有正向或 P2 通過才有意義；否則直接 STOP）
T ∈ {5, 20, 60, 120}；拿掉 macro+cond token；隨機打亂 token 對應。T 不抬 MI-LB → 時間軸非訊號源；拿掉 macro 無差 → 總經零貢獻。

### Phase 3 端到端組合目標（僅 Phase 2 正向才進）
分數→softmax / vol-parity 權重；損失 = −可微分 Sharpe + 週轉×成本 + carry。四對照：equal-weight TSMOM 池（L-CAA01）、
多頭 buy-and-hold 拆 alpha/beta（L-CAA08）、live W1v2、HGB 分數接同一權重轉換。

### Phase 4 經濟 gate
exec cost 解耦 maker 2bps / taker 5bps / taker+2bps 逆選擇全過；WF ≥3 折且跨 regime（L-CAA07）；shuffled null；
左尾共現（L-ES-02）；載體去重（L-ES-01）；funding/carry 真實序列。不讀 frozen。

### STOP 檢查點
P0 完（audit+weekend）→ P1 完（三臂 + posctrl + 三網格）→ P2 完 → P3/P4。每點寫 report 後停。

## 工具
`tools/xasset_daily/{fetch_data,build_panel,pit_audit,weekend_quant,probe_three_arm,ablation}.py`；資料落地 `Datas/external/xasset_daily/`（gitignored）。
