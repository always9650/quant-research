# 資料分級稽核 — 並據此重新裁決 G2.5

> 2026-09-02，用戶指令：「嚴格要求同過去研究的資料分級，fold 1 to 4 與 freeze data」。
> 工具 `tools/tw_xsec/folds.py`（分級）+ `tools/tw_xsec/g2_5_folds.py`（協定下重跑）。

## 0. 結論先講

本 campaign（G0/G1/G2.5）**沒有**遵守 saga 既有的資料分級協定。把協定補上重跑之後，
**G2.5 的裁決由 Keep 翻為 GateFail**：

| | 第一版（walk-forward，pooled） | 協定下（4 折 + inner-val 選擇） |
|---|---|---|
| 頭條 | **+14.8%/年** | median(4 折) **+12.3%** |
| 對 roll null | z=+4.90 **PASS** | median +12.3% vs null p95 median +12.7% → **FAIL** |
| 跨折一致性 | 未量 | per-fold Q1 **−7.0% → FAIL**（逐折 −52.0 / +40.6 / +8.0 / +16.6） |
| 對零參數（永不旋轉） | +14.8 vs +18.2 → FAIL | median PASS，但**逐折勝率僅 1/4** |
| 對 0050 | FAIL | **FAIL，逐折 0/4** |

差異的來源不是資料，是**選擇協定**：第一版的 +14.8% 是在 OOS 面上對
**4 臂 × 6 個 f = 24 個讀數取最大值**得到的。那是在 test 面上做選擇。

## 1. 過去研究的分級協定（git log 溯源）

`gbdt_*` 系列五輪 campaign 的 design 都寫「**fold 幾何逐字沿用**」，協定為三層：

| 層 | 內容 |
|---|---|
| **HEAD_DROP** | 特徵 rolling 視窗吃掉的暖身段，不計分 |
| **DEV** | **K=4 rolling folds**。每折 = TRAIN / **PURGE** / TEST；每折的 TRAIN **再切** inner-train / PURGE / **inner-val**，inner-val 長度**鏡像 TEST_LEN** 且位於 train 尾端（時間上最貼 test）。**選擇只在 inner-val 發生**；一折的 test 面只花在**一個**預登記比較上 |
| **FROZEN TEST** | **零接觸**。單次具名消費；消費後該區間**永久 in-sample** |

BTC 側的字面值（`btcusdt_1min_gbdt_3class/design.md` §3、`gbdt_hgbparam/design.md` §1、
`gbdt_execdom/design.md`）：`HEAD_DROP=5000 / DEV_END=2292228 / TRAIN=460000 /
PURGE=1440 / TEST=115000 / STRIDE=570262 / 4 折；frozen test 2022+ 零接觸`，
inner 切割 `inner-train 343,560 / PURGE 1440 / inner-val 115,000`。

三條配套紀律：

1. **gate 形式** = `median(4 折) > null p95` **且** `per-fold Q1 > 0`（跨折一致），
   外加 per-fold 容量下限（如 `n_live ≥ 50`，4 折全數）。**從不用 pooled 單一數字。**
2. **禁止單折選擇**（`gbdt_hgbparam/design.md` §3）：「不用 fold 0 選、fold 1–3 驗——
   fold 3 baseline IC 僅 fold 0 的 1/3（h60: 0.146/0.135/0.089/0.046），折間 regime
   異質性大，fold 0 單折選擇會挑到吃 fold 0 regime 的 config，且燒掉 fold 0 證據。」
3. **frozen 消費的不可逆性**（`ca6d365` / `073d1c8`，baseline.md L-FT01）：
   「frozen test 已花費，2022+ 此後任何調參/選點 = in-sample」。

> 同族表述亦見 `f8b1f50` design(portfolio_div)：「inner-val adjudication,
> test = single named reweighting read」。

## 2. tw_xsec 對照稽核

| 協定要求 | 本 campaign 實況 | 判定 |
|---|---|---|
| HEAD_DROP 明文 | 實質存在（label frame 已在特徵暖身後起算）但未宣告 | ◐ |
| **DEV / FROZEN 兩層** | **不存在**。G0 普查掃全樣本；G1 在全樣本上報 dev/test；G2.5 walk-forward 吃到最後一天 | ✗ |
| **K=4 rolling folds + PURGE** | **不存在**。G2.5 用 expanding window、每年重擬合 | ✗ |
| **inner-val 選擇、test 面只花一次** | **不存在**。G2.5 直接在 OOS 面比較 4 臂 × 6 個 f，並取 argmax | ✗ |
| **gate = median 且 per-fold Q1 > 0** | 用 pooled 單一數字 + roll null | ✗ |
| frozen 零接觸 / 單次消費 | 無 frozen；同一段資料被 G0、G1、G2.5 反覆讀取 | ✗ |
| 前視防護（assert） | `assert_no_lookahead` 全程強制 | ✓ |
| 成本不進 label | 全程只在評估階段加（L-CA02） | ✓ |
| shift/roll null、junk 臂、positive control | 三者皆有 | ✓ |

**最嚴重的一條是「在 test 面上選 f」。** 第一版 G2.5 報告 §5 的 `best f` 是對 OOS
序列取 argmax，`g2_5_gate.py` 的 section E 逐字如此。那使 +14.8% 成為
**24 個讀數的選擇性最大值**，而非估計值。

## 3. 重新分級（`tools/tw_xsec/folds.py`）

1811 個可評估交易日（2019-01-29 ~ 2026-08-27）：

```
DEV     1432 天 2019-01-29..2024-12-31   (79.1%)
FROZEN   379 天 2025-01-02..2026-08-27   [封存]
TRAIN 711 / PURGE 21 / TEST 175 / STRIDE 175, K=4
inner: inner-train 515 / PURGE 21 / inner-val 175 (= TEST_LEN)
```

| 折 | inner-train | inner-val | **TEST** |
|---|---|---|---|
| 1 | 2019-01-29..2021-03-26 | 2021-05-03..2022-01-10 | 2022-02-18..2022-10-31 |
| 2 | 2019-11-01..2021-12-09 | 2022-01-11..2022-09-29 | 2022-11-01..2023-07-26 |
| 3 | 2020-07-23..2022-08-30 | 2022-09-30..2023-06-27 | 2023-07-27..2024-04-17 |
| 4 | 2021-04-15..2023-05-25 | 2023-06-28..2024-03-15 | 2024-04-18..2024-12-31 |

TEST 窗**恰好無縫鋪滿** DEV 尾端 700 天。`PURGE=21` 覆蓋最長特徵 rolling 視窗（20）
加隔夜 label 跨日的 1 天 embargo（design §3）。

`frozen_index()` 需傳 `unlock='consume-frozen-test-once'` 才回傳資料——不是安全機制，
是讓「花掉 frozen test」變成一個刻意且可 grep 的動作。

## 4. G2.5 在協定下的重跑

**協定**：模型只 fit 在 inner-train；實現頻率 f 的門檻 τ 在 **inner-val** 校準；
勝出的 (臂, f) = **4 折 inner-val 中位數的 argmax**；該單一凍結選擇再**一次性**
花在 4 個 TEST 面上。

### 4.1 選擇階段（只看 inner-val）

前五名：

| 臂 / 特徵 | f | fold1 | fold2 | fold3 | fold4 | median | Q1 |
|---|---|---|---|---|---|---|---|
| **hold / int+us** | **0.1** | +19.2 | −39.0 | +41.3 | +14.9 | **+17.1** | +1.5 |
| hold / int | 0.1 | +13.4 | −49.9 | +32.9 | +18.9 | +16.1 | −2.5 |
| hold / int+us | 0.3 | +24.7 | −59.6 | +22.8 | +7.5 | +15.2 | −9.3 |
| hold / int | 0.2 | +13.5 | −52.1 | +30.7 | +12.8 | +13.1 | −3.4 |
| flat / int+us | 0.1 | +4.9 | −14.8 | −4.4 | −3.3 | −3.8 | −7.0 |

**凍結選擇 = hold / int+us / f=0.1。**

值得單獨記一筆：**折間異質性大到變號**（fold2 −39.0 vs fold3 +41.3）。
這正是 `gbdt_hgbparam` §3 警告的情形，而第一版 G2.5 的 pooled 讀數把它平均掉了。
flat 臂在 inner-val 全數為負，與第一版的 positive control 結論（flat 臂先驗判死）一致。

### 4.2 TEST（四個折面，一次性）

| 折 | share | turn/yr | **GATE** | no-gate | 永不旋轉 | random@f | oracle@f | 0050 | roll-null p95 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.029 | 7 | **−52.0** | −135.4 | −47.4 | −50.6 | −28.8 | −50.1 | −43.3 |
| 2 | 0.080 | 20 | **+40.6** | −63.7 | +46.1 | +48.0 | +80.2 | +43.2 | +49.2 |
| 3 | 0.120 | 29 | **+8.0** | −58.3 | +19.1 | +9.3 | +60.2 | +34.2 | +17.4 |
| 4 | 0.057 | 14 | **+16.6** | −54.1 | −0.6 | +0.1 | +24.2 | +37.5 | +8.1 |
| **median** | | | **+12.3** | −61.0 | +9.3 | +4.7 | +42.2 | **+35.9** | +12.7 |
| **Q1** | | | **−7.0** | | | | | | |

### 4.3 裁決

| 判準 | 結果 |
|---|---|
| `median(4 折) > roll-null p95` | **FAIL**（+12.3 vs +12.7） |
| `per-fold Q1 > 0` | **FAIL**（−7.0） |
| > 永不旋轉（零參數） | median PASS，但**逐折勝率 1/4** |
| > 0050（`L-CAA08`） | **FAIL，逐折 0/4** |

**G2.5 = GateFail。棄權軸的「學出來的 gate」在協定下不成立。**

第一版報告的三個結論**仍然成立**且未被本輪推翻：
（i）旋轉本身值 −33.59 bps/day；（ii）價值在頻率而非選日；（iii）零參數永不旋轉
勝過學出來的 gate。本輪只是把（iii）從「輸一點」加強為「**連自己的 null 都過不了，
且逐折 1/4**」。

## 5. 對 G0 / G1 的影響

G0（普查）與 G1（基準線）**沒有擬合模型**，不存在「在 test 面上選超參數」的問題，
所以它們的讀數**不因本次稽核作廢**。但兩點必須修正措辭：

1. **G0/G1 的 dev(<2022)/test(≥2022) 不是 hold-out**，只是描述性切分——那段資料在
   G0 普查時就已被完整觀察。今後引用時應稱「**期間切分**」而非 OOS。
2. **G1 §4 的 0050 對照在折面上更強**：本輪四個 TEST 窗中，0050 中位數 +35.9%
   而不棄權中位數 −61.0%，且 gate 逐折 0/4 輸給它。G1 的結論
   「binding 的是 0050」在折面上重複確認。

## 6. 本 campaign 到底是怎麼 label 的

### 6.1 樣本單位與可見性

一個樣本 = 一個 `(symbol, date)`。入池條件**全部於 t-1 收盤可觀測**：
成交額榜 top-100 ∩ 衛生 floor（Volume>0、Close≥5、20 日中位成交額 ≥ 2e7）
∩ t 日 13:00-13:25 與 t+1 日 09:01-09:15 皆有 1min 成交。
排序訊號經 `assert_no_lookahead()` 強制檢查（紅線 1）。

### 6.2 價格軌（雙軌，不可混用）

| 用途 | 價格 |
|---|---|
| 榜建構 / universe | **raw 未還權息**（重現當時榜上看到的樣子） |
| label / 報酬 | **還權息 adjusted**（OHLC-only 重建，>10.5% 閾值） |

1min 價格為 **volume-weighted**（`Σ close·volume / Σ volume`），時窗過濾一律用
`ts::time`，**禁用 row number**（2025 前的 bar 未補齊）；`ts` 是台北時間貼 UTC 標籤，
**禁做時區轉換**。

### 6.3 三層 label（design §4）

| 層 | 定義 | 用途 |
|---|---|---|
| **raw** | `V_t = vwap(13:00-13:25, t) → vwap(09:01-09:15, t+1)`，**gross 不含成本** | 評估、部署 P&L |
| **demeaned** | `raw − 當日池內平均` | 訓練 selector（G2） |
| **day-mean** | 當日池內平均本身 | 訓練 gate（G2.5） |

**成本永遠不進 label**，只在評估階段加（`L-CA02`）。編碼形式有兩種：
橫斷面百分位 rank（rank-IC 用，對厚尾免疫）與**在 raw 上以 ±58.5 bps 切的三分類**
（down 23.0% / flat 39.0% / up 38.0%）。厚尾強制：raw skew 5.63 / kurt 598.5、
demeaned kurt 1167.0 → **禁用 MSE 回歸**。

### 6.4 G2.5 另外用到的兩個衍生量（**這一項未預登記，記在此處**）

- **W leg（日內段）**：`W_t = vwap(09:01-09:15, t) → vwap(13:00-13:25, t)`。
  design §4 的三層沒有這一項；它是「續抱」語意下持有部位實際承受的那一段。
- **hold 臂的訓練目標**：`(V̄_pool − c) − ((1+W̄)(1+V̄) − 1)`，即**旋轉相對續抱的優勢**。
  這**不是** design §5 寫的「學 day-mean」，而是續抱語意下正確的決策量。

**自我稽核**：嚴格的預登記紀律下，這兩項應在執行前寫進 design 再跑。它們是
裁決 9（棄權=續抱）的直接推論、不是事後挑出來的，但**成本不進 label** 這條在
hold 臂目標裡被技術性地違反了——`c` 出現在訓練目標中。理由是那裡的 `c` 是
**決策的一部分**（旋轉才付費）而非 label 的一部分，但這需要明文，故記於此。

### 6.5 G2.5 特徵的資訊集（兩臂不同）

| 臂 | 決策時點 | 最新可用的隔夜段 | 當日盤中 |
|---|---|---|---|
| flat | 13:00(t) | V(t−1)（09:15(t) 完成） | 09:30–13:00(t) 可用 |
| hold | 09:00(t) | **V(t−2)**（V(t−1) 要到 09:15(t) 才完成） | 不可用 |

美股特徵用 `US[t−1]`（台北 04:00(t) 收盤，兩臂決策時點皆已完成，design §6.5）。

## 7. frozen test 的誠實等級

**這個 frozen test 不是處女地。** BTC 側的 frozen test 是 by construction 零接觸；
本 campaign 的 2025-01-02~2026-08-27 在本次分級**之前**已被 G0（逐年 base）、
G1（逐年 net）、G2.5 第一版（逐年 ann）以**聚合形式**看過。它從未被擬合或選點，
但已被觀察。

因此它的等級是「**檢疫區（quarantined）**」而非「凍結（virgin）」，
消費它得到的是**降級的 OOS**。本 campaign 真正乾淨的 hold-out 只有兩個：

1. **2026-09-02 之後累積的交易日**（前向、逐日長出來）。
2. **Study B 的 +51 檔**（design §10）——那批標的的 1min 資料仍在回補，
   從未進入任何讀數。

**本輪未消費 frozen test。**

## 8. 尚欠

- G1 的三條基準線尚未逐折重報（無擬合，優先度低；§5 已給出折面上的關鍵對照）。
- design.md 的 §4/§5 應補上 W leg 與 hold 臂目標的預登記條文（§6.4）。
- 若日後要消費 frozen test，須先在 design 寫明「消費什麼、判準是什麼」，再單次讀取。

## 9. 複現

```bash
uv run python tools/tw_xsec/folds.py            # 印出分級與四折邊界
uv run python tools/tw_xsec/g2_5_folds.py       # 協定下的 G2.5 重跑
```
