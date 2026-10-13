# tw_breadth_sizing — 設計（橫斷面 breadth 當 sizing 分母：弱市加碼、強市減碼）

> campaign `TWD-PTF-001`，parent `TWD-LBL-003`（`tw_stock_strong_move`）。
> 假說卡來源 編排平台 issue **HH-103**（HypothesisLead 產卡，使用者 2026-09-30 改派 RLHF_Quant ＝批准）。
> **本檔在第一筆結果之前 commit**（DoD 1）。此後只追加 §7–§9（結果／裁決／後果），§1–§6 一字不改。

---

## 1. 動機 — 這是哪一個新格子

`tw_stock_strong_move`（TWD-LBL-003）留下兩條指著相反方向的 Converge lesson，而 campaign 只測了其中一條：

- **L-TSM06**：動能尾部的進場日報酬**對市場強度負相關**（Spearman −0.10～−0.22；mom60 × breadth 近單調
  **Q1 +735 → Q5 −63 bps**）。結論寫成「載體本質＝市場普遍走弱時買相對強勢股」。
- **L-TSM05**：市場層**二元棄權**對 H=20 動能尾部**有害且方向相反**——24/24 格 maxDD 比同比例隨機棄權更深，
  水下期 481 → 633～696 天。

**L-TSM05 的失敗正是 L-TSM06 的佐證：campaign 測了錯的符號。** G2.5 測的是「弱市不進場」（棄權）並失敗；
L-TSM06 指的是「弱市才是好進場日」。同一軸的**反向**（弱市加碼）從未被測過。

本卡只換一軸：**市場強度的使用符號與型態**，從二元棄權換成連續 sizing tilt。

### 攻擊的共同假設

saga 裡所有市場層條件化嘗試都是**減碼方向**，沒有一條試過加碼方向：

| lesson | 嘗試 | 方向 |
|---|---|---|
| L-TSM05 | breadth / ma60 二元棄權 | 減碼 |
| L-TRI06 | 日層擇日（三次） | 減碼 |
| L-WG7-01 | vol 狀態 sizing | 減碼 |

共同假設＝**「市場層資訊只能用來減少曝險」**。

### 已知的不利先驗（正面對決）

- **L-TSM13／L-TSM14**：「幅度是 regime 不是 alpha」。L-TSM06 的 Q1/Q5 跨度（+735 → −63 bps）很大，
  但 DEV 期的低 breadth 日很可能集中在少數年份（2022 熊市）⇒ 這是本卡**最可能的死法**，由 K1 當場擋下。
- **L-WG11-01**：孤立峰不立案。單調性是硬門檻，不是裝飾。
- **L-TSM08**：正漂移策略上任何 sizing 變動都結構性壓中位 ⇒ **禁用「中位不降」當判準**。
- **L-TSM04**：零參數規則第四度勝 ML ⇒ 載體用規則，不用 ML、不訓練。
- **先驗 50/50**（卡片 §5）。

---

## 2. 使用者裁決（2026-09-30，編排平台 HH-103 `[範圍修訂]` 留言）

本留言優先於卡片描述衝突之處：

1. 批准本卡，執行分兩段：**Stage 0 基準重測**（先做）→ **Stage 1 卡片原本的單軸變動**。
2. Stage 0：以現行 `origin/main` ＋現行資料重跑 parent 錨點，與原數字並列。
   **不要求逐位一致，也不因不一致而停**——位移本身就是讀數。欄位：錨點｜原值｜重測值｜Δ｜可能原因。
3. 範圍僅限規則、統計與機器學習；**不跑任何 RL 訓練**。
4. Stage 0 錨點：L-TSM06 mom60 × breadth Q1 +735 → Q5 −63 bps、Spearman −0.10～−0.22；
   L-TSM05 二元棄權 24/24 格 maxDD 更深。
5. 洩漏紀律 L-TWX09：只在 DEV 讀，frozen 面不碰；判準依 L-TSM08（Q1／maxDD／Sharpe，禁用中位不降）。

### 依賴 HH-101（H2，池層曝險量測）的結論

卡片原文要求「以修正後的池執行」。HH-101（`TWD-DAT-002`）已結出讀數並明文授權：

> 兩池在 aprime 上差 **0.018% 名字**、**0.02 bps/場**讀數，用 `orig` 池執行即可，讀數可引用。

**本卡依此用現行 `pool_mask(p, ex, "aprime")`（即 `orig` 池），不另建修正池。** 這不是繞過依賴，
而是依賴的結論本身。HH-101 的 `fixB` 建構程式（`tw_pool_exposure_calib/tools/s3_displacement.py`
的 `pool_variant()`）尚未併入 main，也沒有必要為 0.02 bps 引入。

---

## 3. 樣本規格與資料分級

| 項目 | 值 |
|---|---|
| 資料 | `Datas/tw_strong_move_panels.pkl`（panel ＋ exec cache，`tw_daily.bars` ＋ `tw_min.klines` 衍生） |
| `data_manifest_hash` | `f507be23a3063df787f76ff88f3f415fc641d099fc8a803090631790dc9188bc` |
| panel 範圍 | 2019-01-02 … 2026-09-03（1857 日 × 1189 symbol） |
| DEV | `dev_index()` ＝ 2019-01-02 … 2024-12-31，1452 日 |
| FROZEN | 2025-01-01 之後，**本卡一行不讀**（L-TWX09） |
| 池 | `pool_mask(p, ex, "aprime")`，均 573.8 名/日；0050 腿 **UNMASKED**（L-TWX08） |
| 折幾何 | `folds(1452, PURGE=41)`，K=4，TRAIN 711 / PURGE 41 / TEST 175 / STRIDE 175 |

### 評估面（**本節是本卡最重要的凍結決定，先寫死再跑**）

L-TWX09 已宣告：DEV 的四個 test 面被 G0–G2 花掉，任何新 campaign 在同一資料跨度上都是 in-sample。
因此**本卡在 DEV 上的任何正讀數都不能宣稱**，要宣稱得另開 forward 卡（卡片 §優先序已載明）。
既然如此，評估面的選擇不是「哪個面乾淨」，而是「哪個面讓讀數可以跟錨點對照」：

| 面 | 日數 | 用途 |
|---|---|---|
| **inner-val**（`dev[f.inner_val]`，4 × 175 = 700 日） | 700 | **主面**。L-TSM05／L-TSM06 都在這個面上算出來的（`g2_5_market_gate.py` 用 `f.inner_val`），錨點要能逐位對照就必須同面 |
| test（`dev[f.test]`，4 × 175 = 700 日） | 700 | 對照面。`g1_rules.py` 的已發表 mom20 +34.4 med／+30.4 Q1 在此面，Sharpe baseline 取自這裡 |
| 全 DEV（1433 個 breadth 有效日） | 1433 | **只給 breadth 分位診斷與 K1 用**。1433 日 ⇒ 每分位約 287 日，過得了 K1 的 200 日地板 |

**凍結**：Stage 1 的主讀數在 **inner-val**；test 面同步報一份當對照，兩面都報、都不挑。
breadth 五分位診斷與 K1 在**全 DEV** 上算（分位約 287 日），同時也在主面上算一份（分位約 140 日）
並**明文標示 140 日的 power 警告**——不拿它當通過依據，也不拿它當停止依據。

---

## 4. 變動規格（相對 parent 只換一軸）

載體（mom20／mom60 動能尾部，top-k EW）、池、成本檔、會計、null 協定、折幾何**逐字沿用 parent**。
唯一變動＝**開倉當日投入的資本倍率 w(t)**。

### 4.1 breadth 的定義（與 L-TSM06 逐字相同，不重新發明）

沿用 `g2_5_market_gate.gate_vars()`：

```
breadth(t) = #{池內 mom20 > 0} / #{池內}        # 已知於 close(t-1)
```

`mom20` 由 `adj_close.shift(1)` 建構，故 breadth 本身只用到 close(t−1) 資訊，13:00(t) 決策點有一天餘裕
（紅線 1）。沿用 `assert_no_lookahead(..., "pm")` 斷言。

### 4.2 sizing 函數（連續，一個自由參數）

```
u(t) = breadth(t) 在「只含過去」的經驗 CDF 上的分位   # expanding，min_periods = 250
w(t) = 1 + λ · (1 − 2·u(t))                          # λ ∈ [0, 1]
```

- **因果性是紅線**：`u(t)` 只能用 `{breadth(s) : s ≤ t}` 算。用全樣本分位數＝洩漏，報告作廢。
  `breadth(t)` 本身已知於 close(t−1)，放進自己的分母合法；**未來的 breadth 不得入列**。
  warmup 250 日 ⇒ `u` 於 2020-01 之後才有值，2019 年不開倉（`w = NaN → 0 曝險`，照 capital-neutral 記）。
- λ = 0 ⇒ w ≡ 1 ⇒ 完全退化回 parent baseline（正控制：必須逐位等於 baseline，否則儀器有 bug）。
- λ = 1 ⇒ w ∈ [0, 2]：breadth 最低日 2× 曝險、最高日 0×。端點可解釋、無須調參。
- **mean(w) ≈ 1**：u 近似均勻 ⇒ 平均曝險與 baseline 相同。**不事後除以實現平均**（那是洩漏）；
  改為報出逐折實現平均曝險，並把「同實現平均曝險、零擇時」的 scaled 線列為 null 3。

### 4.3 主格與自由度

| 項目 | 主格（唯一有裁決權） | 對照臂（不選、不裁決） |
|---|---|---|
| 載體 | mom20 | mom60 |
| k / H | 10 / 20 | — |
| 成本 | sticky ＋ slippage ＋ 58.5 bps | 47.1 / 38.0 / gross |
| λ | **1.0** | 0.25 / 0.50 / 0.75 |

**λ 的自由度處理**：主格 λ **先寫死 1.0**，理由是它是「可解釋的端點」（2×／0×）而非調出來的值，
且是訊號最強的一格——λ=1 死了這條軸基本上就死了。λ 網格只當**劑量反應曲線**報出，**不選 best-λ**。
拿 best-λ 當結論＝一個偷來的自由度，等同 L-TSM05 的 24 格 tau 搜尋，審查會退回。

---

## 5. 會計、null 與判準

### 5.1 會計（capital-neutral，L-TSM07）

`day_net()` 回傳的 `s_base(t)` 已是「每單位資本、每 H 日一場」的淨值（gross 扣成本）。
投入 w(t) 倍資本時 gross 與成本**同比例放大**，故

```
s_tilt(t) = w(t) · s_base(t)
```

逐日帳本（重疊 cohort）同步加權：

```
W = Σ_{j=0..H-1} (M.shift(j) · w.shift(j)) / (k·H)
```

- **年化分母是同一份日曆**，w=0 的日子記 0、不消失。只有「池內無可交易名字」的日子留 NaN（同 parent）。
- 這是 L-TSM07 的直接要求：若只對有曝險的日子年化，等於付錢給閒置資本。

### 5.2 null（三道，L-TSM07 ＋ L-RC01）

| null | 做法 | 殺的是什麼 |
|---|---|---|
| **N1 shuffle** | w 序列在評估面內 i.i.d. 重排，200 draws → 逐折 p95 ＋ maxDD 分布 | 分布一樣、擇時全無 ⇒ 殺「w 的邊際分布本身就賺」 |
| **N2 circular roll** | breadth 序列在 DEV 上環狀位移 20 個 offset（25…500，皆 > 2H）後重算 w → 逐折 p95 | 保留自相關與邊際分布、只破壞對齊（L-RC01 的正確 null） |
| **N3 scaled** | baseline 帳本 × 逐折實現平均曝險 | 同平均曝險、零擇時。誠實的「tilt 到底做了事嗎」線 |

λ=0 的退化等同性（§4.2）當**正控制**；N1／N2 於 λ=1 主格與 λ 網格各格皆算。

### 5.3 判準口徑（硬約束，L-TSM08）

**路徑軸只用 Q1／maxDD／Sharpe，禁用「中位不降」。**

```
Sharpe = mean(book_daily) / std(book_daily) · √245     # 評估面彙總帳本，年化
maxDD  = min(eq / eq.cummax() - 1)                     # 同一帳本
Q1     = 四折年化淨值排序的第二低（sort(vals)[1]，沿用 fold_stats）
```

---

## 6. 預註冊預測與 kill 條件（執行前凍結，事後逐條對照）

### 6.1 預註冊預測

| id | claim | 判定 |
|---|---|---|
| **P-BSZ-01**（主） | 相對 mom20 baseline，**Sharpe 位移 ≥ +0.25** 且 **maxDD 不惡化**（≥ baseline maxDD，負值越淺越好） | 成立／不成立 |
| **P-BSZ-02**（主） | breadth 五分位的進場日淨值**近單調遞減**：4 個相鄰差 `q_{i+1} − q_i` 中 **≥ 3 為負**，且 Spearman(breadth, cohort net) **< 0** | 成立／不成立 |
| **P-BSZ-03** | Sharpe 位移對 λ **單調遞增**（劑量反應）：λ 0.25→1.0 四格中 ≥ 3 個相鄰差為正 | 成立／不成立 |
| **P-BSZ-04** | L-TSM06 的錨點在本輪重現：mom60 × breadth 的 Q1 − Q5 跨度仍 > +300 bps，Spearman 落在 −0.05 … −0.30 | 成立／不成立 |
| **P-BSZ-05** | λ=0 逐位等於 parent baseline（正控制，儀器無 bug） | 必須成立；不成立即報告作廢 |

**「不成立」的明文定義（卡片 §5）**：Sharpe 位移 **< +0.10**；**或** P-BSZ-02 單調性斷裂
（相鄰差 ≥ 2 個為正，即孤立峰）——孤立峰不立案（L-WG11-01）。
`+0.10 ≤ 位移 < +0.25` 且單調性成立 ⇒ **GREY**，交 ResearchReviewer 裁，不自行升格。

> **P-BSZ-02 的口徑說明**：卡片原文寫「≥ 4 個分位同號」。5 個分位只給 4 個相鄰差，
> 字面的「4 個分位同號」無法唯一對應。本檔取**保守讀法**＝「4 個相鄰差 ≥ 3 為負」
> （容許一處斷裂、禁止孤立峰）＋ Spearman < 0。這個讀法比字面更嚴，不比它鬆。

### 6.2 kill 條件

| id | 條件 | 後果 |
|---|---|---|
| **K1** | breadth 最低分位（全 DEV，約 287 日）樣本 **< 200 日**，**或** ≥ **70%** 集中在 **≤ 2 個年度** | **不可讀，當場停**，不跑 sizing 與 null（L-TSM13／14） |
| **K2** | 加碼腿的 **Q1 比 baseline 更深** **且** **maxDD 惡化** | **kill**。這是 L-TSM05 的鏡像失敗 ⇒ 問題不在符號，整條「市場層 sizing」軸關掉 |
| **K3** | P-BSZ-05 正控制不成立（λ=0 ≠ baseline） | 儀器 bug，報告作廢，開 `role:research_engineer` 子 issue |

**GateFail 紀律**：K1／K2 觸發後**不自行重跑、不改判準**。懷疑儀器有 bug 須先以 smoke／恆等式證明，
證明成立才在判準一字不改下重跑。改判準讓它 PASS ＝ ResearchReviewer CRITICAL Reject。

---

## 7. 紅線（沿用 parent §7，違反即報告作廢）

1. 訊號只能用 13:00(t) 或 close(t−1) 的資訊；買在 t 日 pm 窗 VWAP。`w(t)` 的 `u(t)` **只含過去**。
2. 板別／衛生篩走 RAW 報價；報酬走還原價。**兩條還原軌不得相除**（`common.py` 開頭說明）。
3. 池 ＝ `pool_mask(p, ex, "aprime")`；0050 腿 UNMASKED（L-TWX08）。
4. 13:00 快照已鎖漲停的名字不可買（已在 `pool_mask` 內）。
5. 成本一律 sticky ＋ slippage ＋ 58.5 bps 當主讀數；其餘檔只當敏感度。
6. PURGE = 41（label 跨 20 個交易日，purge ≥ H+1）。
7. **FROZEN（2025-01-01 之後）一行不讀。**
8. 年化分母為同一份日曆（capital-neutral）。

---

## 8. 已知的誠實邊界

- **DEV 的正讀數不能宣稱**（L-TWX09）。本卡的產出是「值不值得開 forward 卡」的判斷，不是 edge 宣稱。
- **容量未測**：低 breadth 日的成交量本身偏低，2× 曝險的可成交性未在本卡量測（卡片 §3 已載明）。
  若 P-BSZ-01 成立，容量是 forward 卡的第一個 gate，不是本卡的。
- **左尾是溢價的來源，不是 bug**：買在刀口上 ⇒ Q1 可能比 baseline 深。K2 要求「Q1 更深**且** maxDD 惡化」
  才 kill，單獨一項不 kill——但兩項都要報。
- **survivor bias**：panel 由現存 symbol 構成，退場名字的處理沿用 parent，本卡未改善。
- **w 的 warmup 吃掉 2019 年**：expanding CDF 需 250 日，2019 年整年 w 無值。主面 inner-val 最早
  2021-03-31，不受影響；全 DEV 的分位診斷會少掉 2019（K1 的年度集中度檢查因此在 2020–2024 上算）。

---

## 9. 工具鏈

| 腳本 | 職責 | 輸出 |
|---|---|---|
| `tools/tw_strong_move/g2_5_market_gate.py` | **Stage 0** 錨點重測（一行不改）：L-TSM06 五分位 ＋ Spearman、L-TSM05 二元棄權 24 格 | `reports/stage0_g2_5_market_gate.tsv` |
| `autoresearch/tw_breadth_sizing/tools/s1_k1_feasibility.py` | **Stage A** K1：breadth 五分位 × 逐年樣本日數 ＋ 進場日報酬表 | `reports/stageA_k1.tsv` / `.md` |
| `autoresearch/tw_breadth_sizing/tools/s2_breadth_sizing.py` | **Stage 1** 連續 tilt ＋ 三道 null ＋ λ 劑量反應 ＋ 正控制 | `reports/stage1_sizing.tsv` |
| `autoresearch/tw_breadth_sizing/tools/s3_figs.py` | 三張標配圖 | `reports/fig/*.png` |

共用 `tools/`、`modules/` **一行不改**（本卡是 campaign 內的一次性量測，依 agent 指引放
`autoresearch/<campaign>/tools/`；證明可重用後才另開 PR 晉升）。

---

## Errata（2026-10-13，HH-776／HH-780；凍結區外，不改任何 verdict）

P-BSZ-02 的口徑說明說「比字面更嚴」，這個說法不成立。卡片的「≥4 分位同號」如果讀成 4 個相鄰差全部同號，卡片其實比 design 嚴。不過不論哪一種讀法，mom20 在 inner-val 都沒過（相鄰差 2/4；分位水準 +285／+333／−102／−159／+55，只有 3/5 同號，正好觸發卡片的「≤3 不成立」），裁決不變。
