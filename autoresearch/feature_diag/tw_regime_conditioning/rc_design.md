# tw_regime_conditioning — 預註冊研究設計（2026-07-06，接觸任何結果前寫定）

> **Campaign 問題**：不再追求單一靜態分佈穩定資料集，而是把 regime 狀態顯式條件化——
> 若 P(x) 與 P(y|x) 在 regime 狀態內穩定，「非穩態」就被收編為可觀測條件變數。
> 全部離線、cheap、不投 RL。成功標準 = 誠實回答 A–D，不是找 alpha。

## 0. 繼承脈絡（來源：dist_stable / universe_gate / l3session / actsizing）

- L1 靜態池死（L-UG01~04）；L2 唯一強槓桿但撞不可達殘餘 floor（stable49 train-internal
  AUC 0.807；殘餘 = vol-regime 驅動的 K 棒形狀擴散漂移，dist_stable §5.2/§6.4）；L3 弱。
- 漂移主體 = 全市場共同 within-name regime 非穩態（dist_stable §5.5、universe_gate 第三次
  證實）→ 它不是股票屬性（換池無效）、只部分住在特徵座標（砍特徵只到 0.807）。
- 已知 test 期事實（dist_stable §5.5，事後描述性）：2022 後全市場「多頭低波→熊市高波」
  （Regime_VolHigh 0.444→0.560）——**test 期 regime 組成不同是條件化要顯式承接的對象**。

## 1. 預註冊判定問題

- **A. within-state P(x) 穩定性**：條件化後，同 regime 狀態內的早/晚子折 pooled
  domain-AUC 是否顯著低於無條件 baseline（stable49 0.807 / full109 0.989）？
- **B. within-state P(y|x,z) 穩定性**：分 state 的晚折 MI_LB 與 IC sign stability 是否
  優於 P(y|x)（資訊錨與 frontier 規則沿用 dist_stable §5.7）？
- **C. z 的 online 可用性**：z 因果可計算（禁未來資料）、辨識延遲（episode run length vs
  視窗長）、佔比跨時穩定性；Train→Test 佔比漂移本身要量測（僅 frozen 步）。
- **D. 否證出口**：within-state 仍不穩或 z 不可 online 辨識 → 誠實結案，宣告
  「資料集軸全關，僅剩觀測模態外移」，不硬凹。

## 2. 資料與基底（固定，非探索軸）

- 池 = 衛生 floor（L-UG 唯一 defensible 規則）：universe_gate `symbol_metrics.csv`
  1308 檔 ∩ 流動性 dollar_vol ≥ p25 → **981 檔**（排 late-entry、coverage≥600 已內含）。
- 特徵：日線 v3 zscore cache（Train-internal rows，pre-2022）；stable49 = 主判定集、
  full109 = 機制 cell（條件化是否吸收 L2 砍掉的 vol 水位座標）。
- 切分：`train_end = test_start = 2022-01-01`；per-symbol 3 等時折；row cap 2000/sym。
- test（post-2022）**僅最終 frozen 一次**；T001–T003 全 train-internal；若 train-internal
  全死則**不接觸 test 結案**（l3session T004 先例）。

## 3. z 候選（全因果、校準只用 Train 早段）

所有門檻**只用 fold0（Train 前 1/3）校準**；禁 expanding rank（L3 教訓：expanding
percentile 注入時間性）。基礎量：per-symbol σ20 = rolling 20d std of log-close returns
（min_periods 10）；trend = Close/SMA50 − 1（min_periods 25）。

| z 候選 | 定義 | states |
|---|---|---|
| `mkt_vol2` | 市場 V_t = 池內橫斷面 median(σ20)；VolHigh = V_t > q0.66(V_t \| **valid** 市場 calendar 前 1/3) | 2 |
| `mkt_quad4` | 上 × 市場 T_t = 橫斷面 median(trend)；quadrant = (T_t>0) × VolHigh | 4 |
| `sym_quad4` | per-symbol：(Close>SMA50) × (σ20 > 該檔自身 fold0 q0.66) | 4 |

- 對應 `core/regime_features.py` 的 MA×ATR 象限語意，但 (i) vol 用 close-only 實現波動
  （cache 無 High/Low）；(ii) 門檻固定於 Train-early 分位而非 5000-bar rolling rank。
- z 無平滑（v1）；任何平滑/hysteresis 改動 = 新 trial。
- 行有效性：state 未定義（warmup）標 −1；**該 z 候選的所有 cell（含無條件對照與 null）
  一律限定 state ≥ 0 的列**，保證同基底可比。
- **修訂（2026-07-06，接觸任何 A/B 結果前）**：raw 宇宙覆蓋斷崖——僅 ~44 檔回溯 2012，
  橫斷面 ≥ MIN_XSEC(100) 自 ~2017-06 起才成立（與 symbol_metrics first_train 一致，
  私有雲快照深度）。市場 z 校準窗改為「**valid 市場 calendar** 的前 1/3」（仍
  Train-early-only、仍因果）；invalid 日期列 z=−1 排除（≈4% rows，多屬 44 檔長歷史
  的 2012–2017 段）。市場 z 的有效判定域因此為 ~2017-06 之後。

## 4. 量測協定（硬性紀律，違反 = 重跑）

1. **test 僅 frozen 一次**，判讀規則先寫定（本檔 + frozen 前 report 預註冊段）再接觸。
2. **shuffled-z null（主 null）**：市場 z 對 calendar 序列做循環滾動（offset ≥ 250 交易日，
   同 replicate 全池同 offset）；per-symbol z 逐檔獨立循環滾動（offset ≥ 60 列）。滾動保留
   佔比與 episode run 結構、破壞與 x 的對齊——**天然 size-matched + calendar-episode-matched**
   （對應 L-UG01 size-matched random 教訓：分 state = 池變小，AUC 基線機械性移動）。
   每 z × 每判定 8 replicates（seed 7），取 p5/p95 帶。
3. **calendar-aware（L-UG02）**：主分割 = state 內 per-symbol 相對時間三折（與 0.807
   baseline 協定一致）；對照分割 = state 內 pooled calendar 日期三折。兩協定分歧 = fold
   幾何 artifact 旗標。每 state cell 報 calendar span（median date、跨度天數、episode 數）。
4. **效果量錨**：L2 軸 Train→Test 邊界效應 −0.21（0.889→0.678）；train-internal
   full→stable49 = −0.18。regime-conditioning 增量若 ≪ 此量級**且** ≈ shuffled-z null →
   判非槓桿結案。
5. h1/h5 經濟邊際、h20 NoGo、RL NoGo 的 saga 判定不因本 campaign 改變，除非 frozen
   證據等級達標。

## 5. 預註冊判準

- **A-lever ⟺** occupancy-加權 within-state domain-AUC（fold0 vs fold2，HGB 同
  domain_diag 超參，全 cell 統一 max_pool=120k）同時滿足：
  (i) ≤ 同協定無條件 AUC − 0.03；(ii) < shuffled-z null p5。
- **B-lever ⟺** occupancy-加權 per-state 晚折 MI_LB（per-state fit fold0+1 → read fold2；
  標籤 = per-symbol tercile、邊界只用早折擬合，同 `labels_by_fold`）同時滿足：
  (i) ≥ 無條件 MI + 0.005 nats；(ii) > shuffled-z null p95。輔助：global-fit/per-state-read
  診斷 cell、anchor IC sign stability per state。
- **C-gate**：z 中位 episode run length ≥ 20 交易日（低於此 = 辨識延遲吃掉狀態本身，
  online 不可用）；Train 內佔比跨三折漂移報告（無硬門檻，frozen 才判 Train→Test）。
- **D（結案規則）**：三個 z 候選在 A 與 B 皆非 lever → 資料集軸全關結案，不接觸 test。
  任一 lever 成立 → 追加機制分離 trial 後，以預註冊規則進 frozen T004。

## 6. Trial 階梯

| Trial | 內容 | kill gate |
|---|---|---|
| T001 | z build（佔比/run length/門檻）+ 判定 A：3 z × stable49 全套（real + 8 null）、full109 real 機制 cell | A 判準；全死 → A 軸關，仍續跑 T002（A/B 邏輯獨立：P(x) 不穩不排除 P(y\|x,z) 更穩） |
| T002 | 判定 B：conditional MI_LB + IC sign stability（同 null 紀律） | B 判準 |
| T003 | 判定 C：episode 結構、辨識延遲、佔比穩定；A/B 有訊號時的機制分離（calendar 對照分歧追查） | C-gate |
| T004 | frozen（僅當 A 或 B lever 成立；規則於 T003 報告預註冊後才接觸 test） | — |

## 7. 工具

`tools/feature_diagnostics/dist_stable/regime_conditioning.py`（新，重用 domain_diag
cache/AUC/KL + mi_frontier.labels_by_fold + lstm_probe.mi_lb_readout）：
`zbuild`（z 序列 + 佔比/episode 報告）、`sweep`（判定 A）、`mi`（判定 B）、`frozen`（T004）。
cache 沿用 PRIOR_CACHE（plain zscore tag 本輪重建）。
