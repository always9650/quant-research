# 統計層通過、經濟層否決：台股一分 K activity/vol-clustering 訊號的 sizing 軸兌現檢驗

**作者**：RLHF_Quant autoresearch（2026-07-06）
**關鍵詞**：vol-targeting、realized volatility 預測、QLIKE、日內季節性、Moreira-Muir bound、
換手率下界、台股 1 分 K

---

## 摘要

前作系列已確立台股 1 分 K 的方向軸全線 NoGo（根因 A：經濟量級），但 h=60 的統計訊號語意
被鎖定為純 activity/vol-clustering——方向上無用、sizing 上未判。本文執行該殘值的兌現檢驗：
以 per-session realized vol / activity 為目標、以「增量於 trailing 類基線」為唯一判準
（BTC sizing 軸的 kill 先驗：vol 殘差 IC 0.6–0.8 仍可對 Trailing_RV 零增量），三段推進——
基線鋪滿（T001）、特徵增量 kill gate（T002）、解析經濟 bound（T003）。三項發現：
(1) **統計增量真實，BTC「零增量」教訓在 TW 1min 不複現**：穩定 101 特徵集 stacked 於
14 個 trailing/EWMA/HAR-session 預測子 + 日內季節性欄位的 GBDT（M0′）之上，rv60
ΔQLIKE_trim −0.0254~−0.0273（null 帶 [−0.006, +0.004]、1.7× leak-posctrl power 尺標）、
act60 ΔR² +0.051~+0.055（≥ posctrl），六個 L3 臂 × 特徵集組合全數複現。
(2) **表面增量的 35% 是日內季節性的錯誤歸屬**：特徵集帶 hour/minute 而 trailing 基線
天生無 time-of-day，T002a→T002b 的基線修正把 rv60 Δ 從 −0.038 砍到 −0.026——
「季節性屬於基線、不屬於特徵集」應為水位型目標 probe 的常設紀律；無 tod 變異的
rvnext（收盤取樣）Δ 僅 1/6 為此提供了設計內的旁證。(3) **經濟 bound 決定性為負**：
Moreira-Muir 式上界在每個自由參數都取 GO 有利端（常數條件均值、pooled 離散度、最佳臂、
30bps 單邊、S_carrier=1.0）下，股票執行的 cost/gain 仍為 4.8–32×。結構矛盾不可調和：
增量載體在 60 分鐘尺度——bar 級調倉換手率 0.4–0.8/day（成本 −28~−60%/y），退到日調倉
則增量縮到 rvnext 的 ΔR² +0.007。sizing 軸在 TW 1min 股票執行域關閉；與 BTC 形成互補
結論：**BTC 死在統計層，TW 死在經濟層**。T004 frozen 依預登記放棄，post-2022 test 期
本 campaign 完好未動。

---

## 1. 引言

### 1.1 問題

tw_1min_featfilter 的 MI 語意分解（PAPER §4.3）給出一個精確的殘值定位：1 分 K 的 h=60
統計訊號幾乎是純 activity/vol-clustering（activity +0.0158 vs direction|move +0.0064
nats）。方向軸已死，這個成分的唯一可能歸宿是 sizing/vol-targeting。tw_1min_l3session
結案將其列為未來工作 (1)，並附帶兩件素材：per-session 標籤協定（h≥60 必用，MI +70~78%）
與 rank1350 臂一致的 h60 MI 增量（+0.007）。

但 saga 已經在 BTC 上為這條軸立過墓碑：vol 殘差 IC 0.6–0.8 的「高可預測性」對
Trailing_RV 基線零增量（exposure_cost 結案）。**波動的絕對可預測性不值錢**——波動聚集
是一階效應，任何 trailing 統計都能吃掉大半。因此本 campaign 的可否證問題必須且只能是：
**穩定 101 特徵集對 trailing 類基線的最強非線性組合，在部署頻率原生的 per-session
vol/activity 目標上，有無 OOS 增量？若有，其經濟 bound 是否過 TW 60bps 成本牆？**

### 1.2 貢獻

1. **BTC sizing kill 先驗的跨市場否證（統計層）**：TW 1min 上特徵集對 trailing+季節性
   基線有乾淨的 OOS 增量——saga 首次有 sizing 軸候選通過「增量於 trailing」kill gate。
2. **季節性歸屬紀律**：日內 vol U 型結構是免費知識，必須放進基線而非讓特徵集
   （hour/minute 欄位）冒領。缺此修正的增量估計膨脹 ~1.5×；提供一個廉價的設計內
   偵測器（對照一個無 tod 變異的目標）。
3. **水位型目標的 probe 協定**：tercile-MI 讀出在持續性水位目標上依賴 panel 寬度
   （3 檔 smoke 連 posctrl 都為負），主判準應為 ΔQLIKE_trim；`VOL_FLOOR=1e-5` 處理
   稀疏標的零 RV 窗的 −18σ 離群；增量 null 用 feature-block roll。
4. **統計/經濟分層 kill 的完整範例**：解析 bound（收益上界 × 換手率下界）在 backtest
   之前否決部署——增量的時間尺度與成本結構的不相容是結構性的，不是參數可調的。

---

## 2. 相關工作（saga 脈絡）

- **exposure_cost / OQ-34（BTC）**：sizing 軸 kill 先驗的出處——vol 殘差高 IC、對
  Trailing_RV 零增量。本文全部判準設計繼承此教訓。
- **tw_1min_featfilter（L-FF01）**：h60 語意=純 activity；穩定 101 集；label 完整序列
  先算再 subsample；40 檔基底與 3 時折幾何。
- **tw_1min_l3session（L-L3S01）**：per-session 標籤協定（h≥60 bar-based 44% 跨隔夜）；
  雙 cache（zscore deployed + NaN-preserving raw）與事後 L3 變換機件全數重用。
- **Moreira & Muir (2017)**：vol-managed portfolio 的理論框架；本文取其 lognormal
  常數均值特例作收益上界。

---

## 3. 資料與方法

### 3.1 基底與協定

同前作：40 檔 1min（37 `.TW` + 3 `.TWO`，back-adjust、session=日曆日 09:00–13:30），
train-internal 3 等時折（pre-2022；fit=fold0+1、read=fold2），**test（post-2022）全程
未接觸**。所有目標與基線在完整序列上先算再 subsample（15k rows/檔；rvnext 保留全部
session 列）。特徵不重算——直接重用 `.diag_cache/tw1min_featfilter/` 雙 cache。

### 3.2 目標（全部 per-session，L-L3S01）

| 目標 | 定義 | 有效列 |
|---|---|---|
| `rv60` | 前向 60 bar per-bar RV（√(Σr²/60)），t+60 同 session | 600k pooled |
| `rvrest` | session 剩餘 per-bar RV | ≥30 bar 剩餘 |
| `rvnext` | 下一 session 全場 per-bar RV | 每 session 末 bar 一列（25.6k） |
| `act60` | 前向 60 bar 非零報酬比例 | 同 rv60 |

rv 類目標與預測子皆以 `log(max(x, 1e-5))` 進模型（VOL_FLOOR 見 §3.5）。

### 3.3 基線矩陣

trailing RV w∈{30,60,120,270,1350}、EWMA halflife∈{30,120,600}、HAR-session
（前 1/5/22 session 的 per-bar RV，日/週/月類比）、activity 類比（act 目標）；
T001 以 OLS 校準逐 cell 評估，T002 以全預測子 HGB（M0）為 frontier。**T002b 基線增補
確定性時間結構欄**：tod_frac/sin/cos、log1p(bars_remaining)、weekday（M0′）。

### 3.4 指標與推斷

QLIKE（variance 尺度）+ 0.5% trimmed（主判準）、R²(log)、Spearman、MI_LB（per-symbol
tercile、早折 edges）。每輪：8-offset label-roll MI null、4-offset **feature-block-roll
ΔQLIKE null**（滾動 fit 集特徵塊、read 集不動，與 Δ 同向），posctrl=前視 rv5（僅含目標窗
1/12 資訊的洩漏欄，給出 power 尺標）。

### 3.5 過程發現即協定（T001 的三項修訂，預登記進 T002）

1. **零 RV 窗病理**：稀疏標的存在 60 連續零報酬窗，log 尺度產 −18σ 離群、single-cell
   mean QLIKE 炸至 1e5 級 → `VOL_FLOOR=1e-5`（0.1bp/bar，遠低於可交易水位）+ trimmed
   QLIKE 常設。
2. **tercile-MI 的 panel 寬度依賴**：3 檔 smoke 全負（含 posctrl）——vol regime 使晚折
   標籤邊際偏斜、分類機率失準；40 檔恢復正常。水位型目標的主判準移至迴歸空間。
3. **frontier 是 M0 GBDT 而非任何單一 OLS cell**（all_combo trimmed 已勝單一 ewma）。

---

## 4. 結果

### 4.1 T001：基線鋪滿——vol-clustering 一階效應巨大（H1 證實）

| 目標 | 最強單一 | QLIKE(trim) | 最強組合(all_combo trim) | R²(log) | const floor |
|---|---|--:|--:|--:|--:|
| rv60 | ewma_rv_120 | 0.246 (0.199) | 0.175 | 0.72 | 1.22 |
| rvrest | ewma_rv_120 | 0.218 (0.171) | 0.154 | 0.73 | 1.11 |
| rvnext | ewma_rv_600 | 0.165 (0.140) | 0.126 | 0.78 | 0.91 |
| act60 | trail_act_270 | — | R² 0.386 | 0.39 | −0.11 |

基線吃掉無技能 floor ~80% 的 QLIKE gap——正如 BTC 先驗所預告，特徵集要跨的 bar 極高。
probe 雙空間 powered：MI null p95 −0.002~−0.047 / posctrl +0.07~+0.10；迴歸空間 leak
posctrl Δqlike −0.017 = **power 尺標 ~0.015**。目標漂移溫和（log-vol mean −6.65→−6.56、
act60 0.384→0.457，與已知 activity 漂移一致）。

### 4.2 T002a→b：特徵增量 kill gate——季節性校正後存活（H2 通過）

T002a（M0=trailing-only）18 cell 全數大幅過 null（rv60 Δtrim −0.038、act60 ΔR² +0.084），
但含歸屬混淆：101 集帶 hour/minute、M0 無 tod。**旁證內建於設計**：rvnext 永遠在收盤
取樣（無 tod 變異），其 Δ 僅為 rv60 的 1/6。T002b 以 M0′（+tod/bars_left/weekday）重測：

| 目標 | M0′ | stacked Δ（6 臂範圍） | Δ-null 帶 | posctrl | 判定 |
|---|--:|---|---|--:|---|
| rv60 | trim 0.1744 / R² 0.730 | **−0.0254 ~ −0.0273**（R² +0.056~+0.067） | [−0.006, +0.004] | −0.0421 | 過 |
| act60 | R² 0.4328 | **+0.0508 ~ +0.0550** | [−0.001, +0.006] | +0.0507* | 過 |
| rvnext | trim 0.1309 / R² 0.771 | −0.0056 ~ −0.0064（R² +0.005~+0.007） | [−0.002, +0.001] | n/a | 統計過、量級小 |

\* leak 是 vol 洩漏，對 activity 目標本就弱，posctrl 為保守下界。季節性吃掉表面增量
~35%，存活部分乾淨：rv60 1.7× power 尺標、63% posctrl；ΔMI（輔助）17/18 cell > null。
**H2 通過：BTC Trailing_RV 零增量教訓在 TW 1min 不複現。**

**H3 否證（臂等價）**：{cacheref, rank1350, prefill} × {101, 111} 六臂內 rv60 Δ 全距僅
0.002（≈ null 帶寬）。L3 正規化協定對 sizing 無關緊要；stable101 ≈ full111——被方向軸
拒絕的漂移特徵（MS_BodyRatio_1/5）在 sizing 預測上不主動誤導，與方向軸 h5 符號反轉
（L-FF01）成鮮明對照。**部署含義：維持現行 cacheref×stable101，零 pipeline 改動；
`fill_before_normalize` 不因 sizing 立案。**

### 4.3 T003：解析經濟 bound——H4 kill 觸發

lognormal + 常數條件均值（對 vol timing 最有利）下 Sharpe 乘數 `M(R²)=exp(2s²R²)`；
增量換手率下界取 AR(1) 創新 `E|Δw|/w = 2√(2(1−φ))·√ΔR²·s·√(2/π)`。所有自由參數取
GO 有利端（pooled s=0.70/0.60 含跨標的成分、最佳臂 ΔR²、30bps 單邊、S_carrier≤1.0、
φ 至 0.99）：

| 路徑 | 毛利上界 %/y | 成本下界 %/y | net %/y | cost/gain |
|---|--:|--:|--:|--:|
| bar 級（rv60 ΔR² +0.067、時調倉） | ≤2.76 | 30.8–61.6 | **−28 ~ −59** | 11–32× |
| session 級（rvnext ΔR² +0.007、日調倉） | ≤0.17 | 0.84–2.67 | **−0.67 ~ −2.5** | 4.8–22× |
| （範圍外）指數期貨 3bps | ≤0.17 | 0.08 | +0.04~+0.09 | 0.5–0.7× |

**結構矛盾**：增量載體在 60 分鐘尺度——兌現須小時級調倉（換手 10×），省換手退到日調
則增量縮到 1/10。兩頭皆輸一個數量級以上，且此消彼長不存在中間最優。唯一 net>0 的
指數期貨格範圍外（per-symbol 預報在指數層的聚合對消未測）且上界 +0.09%/y——經濟量級
為零。**不建 backtest、不跑 T004 frozen。**

---

## 5. 討論

### 5.1 「可預測」與「值錢」之間的兩道牆

BTC 與 TW 的 sizing 軸死於不同的牆：BTC 死在第一道（統計——trailing 基線已吃盡），
TW 過了第一道卻死在第二道（經濟——增量時間尺度 × 成本結構不相容）。這組互補結論
把「1min activity 訊號無經濟殘值」寫成一般陳述：**水位型訊號的增量若活在高頻尺度，
其兌現成本與其資訊半衰期成反比，而 TW 股票 30bps 單邊把 60 分鐘尺度的一切增量定價
出局**。未來任何 sizing 候選應先問「增量活在什麼時間尺度、該尺度的調倉成本是多少」，
再問統計顯著性。

### 5.2 季節性歸屬是水位型目標的普遍陷阱

方向目標的日內季節性弱（bounce 無方向偏），但 vol/activity 的 U 型結構強而確定。
任何帶 time 欄位的特徵集對 trailing 基線的「增量」都會冒領這塊免費知識；本文量測其
規模為表面增量的 ~35%。**設計內偵測器**：保留一個無 tod 變異的目標（如收盤取樣的
rvnext）作對照——若其增量遠小於 tod 有變異的目標，即為歸屬混淆的旁證。

### 5.3 讀出空間必須匹配目標型態

方向 campaign 的 tercile-MI 協定直接移植到水位目標會失效：持續性水位使晚折標籤邊際
偏斜，小 panel 下連 leak posctrl 都為負。這不是 power 不足而是讀出失準——校準依賴的
邊際分佈在 fit/read 間漂移。迴歸空間（QLIKE）以預測誤差為讀出，不經過類別邊際，對
regime 漂移穩健得多。**協定：水位型目標主判準 ΔQLIKE_trim，MI 只作輔助且必附 null。**

### 5.4 解析 bound 作為 backtest 的前置 gate

T003 的推導只用了 T002 已產出的 R² 與兩個結構參數（s、φ），在 backtest 之前以
收益上界 × 成本下界的形式否決部署。當 bound 的兩端相差 5–32× 時，backtest 的唯一
功能是把同一個否決變貴。此模式（bound-before-backtest）值得作為 sizing/execution 類
candidate 的常設 gate。

### 5.5 限制

- Moreira-Muir 上界取常數條件均值特例；若 TW 日內存在強 risk-return tradeoff 反轉，
  真實可兌現增量更低（bound 方向不變）。
- pooled R² 含跨標的成分，timing 可用量被高估——同樣只會使 bound 更負。
- 換手率下界的 AR(1) 假設未直接量測增量預報成分的自相關；φ=0.99 的慷慨端已覆蓋
  「近乎不動」的情境。
- 指數層聚合（唯一 net>0 格）未測：per-symbol activity 增量在指數 vol 上可能對消，
  也可能部分存活——但上界 +0.09%/y 使此問題不值得獨立 campaign。
- HGB 單 seed；六臂複現與 null 帶寬遠大於已知 seed 噪音，但未做 seed 帶。

---

## 6. 結論

在 40 檔台股 1 分 K 上，我們對 h60 activity/vol-clustering 成分的 sizing 兌現做了
三段檢驗：基線鋪滿證實 vol-clustering 一階效應巨大（trailing 類基線吃掉 80% 可預測
性）；季節性校正後的特徵增量乾淨存活（rv60 ΔQLIKE_trim −0.026，saga 首次 sizing 候選
過統計 kill gate，BTC 零增量教訓不複現）；但解析經濟 bound 在全慷慨假設下 cost/gain
仍 4.8–32×——增量活在 60 分鐘尺度，與 30bps 單邊成本結構性不相容。**sizing 軸在 TW
1min 股票執行域關閉**；方法學遺產為水位型目標 probe 協定（ΔQLIKE_trim 主判準、
VOL_FLOOR、季節性歸屬紀律、feature-block-roll null）與 bound-before-backtest gate。
test 期完好未動。

**未來工作**：無（本軸關閉）。指數層 vol 聚合僅在未來出現指數/期貨執行域 campaign 時
作先驗參考；`fill_before_normalize` 維持不立案。

---

## 附錄

### A. 工具
- `tools/feature_diagnostics/dist_stable/act_sizing_probe.py`：`--stage targets`
  （T001 目標×基線矩陣 + 雙空間 null/posctrl）、`--stage increment`（T002 stacked vs
  M0/M0′ + feature-block-roll Δ-null）；`--baseline-extra tod`（T002b，flag-gated 預設關）。
- `tools/feature_diagnostics/dist_stable/act_sizing_bound.py`：T003 解析 bound
  （讀 as_001/as_002b JSON，零新擬合）。
- Cache 重用：`.diag_cache/tw1min_featfilter/*_v3_hm.npz`（close/date/features）+
  `*_v3_rawnf_hm.npz`（rank1350/prefill 臂經 `l3_session_sweep.transform_raw`）。

### B. 關鍵設定
- 折幾何/subsample/caps 同前作；VOL_FLOOR=1e-5；trimmed QLIKE 0.5%；
  MI null 8 offsets、ΔQLIKE null 4 offsets（cap 60k、max_iter 150）。
- M0′ 額外欄：tod_frac（09:00→0、13:30→1）、tod_sin/cos、log1p(bars_remaining)、weekday。
- bound 情境網格：φ∈{0.80,0.95}（bar）/{0.90,0.99}（session）、S_carrier∈{0.7,1.0}、
  vol_target=0.20、成本單邊 30bps（股票）/3bps（期貨，範圍外參考）。

### C. 可複現
三個 trial 的 JSON（`as_001_targets.json`、`as_002_increment.json` +
`as_002b_increment_tod.json`、`as_003_bound.json`）與報告（`reports/as_00{1..3}.md`）
位於 `autoresearch/feature_diag/tw_1min_actsizing/`；決策骨架見 `research_tree.md`，
終態見 `closure.md`（baseline.md §C-5 **L-AS01**、§D #21）。
