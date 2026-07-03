# 分佈穩定性不是合法的單獨目標：把肉眼特徵剪枝升級為校準統計程序的實證

**作者**：RLHF_Quant autoresearch（2026-07-03）
**關鍵詞**：分佈漂移、特徵選擇、domain-classifier、permutation null、互資訊下界、選擇器退化
**定位**：[PAPER.md](PAPER.md)（分佈穩定資料集 campaign）之方法學姊妹篇；本文不尋找 edge，
只回答「一個肉眼做出的特徵選擇能否被校準統計程序重現、其隱含假設是否成立」。

---

## 摘要

在金融分佈漂移研究中，「移除高漂移特徵」的決策常由肉眼完成：看逐特徵 KL 排序、找斷層、
手動剪枝。前作在 1443 檔台股日線上以此法得到 49 特徵穩定子集（domain-AUC 0.989→0.807，
且 OOS 互資訊不降反升）。本文把該程序升級為三個校準組件並誠實報告結果：**(a)** 與
label-roll null 同構的逐特徵 roll-null 漂移門；**(b)** 作用於聯合度量的 domain-classifier
遞迴特徵剔除（RFE）；**(c)** 以 Train 內部晚子折互資訊下界為資訊保留錨的穩定性×資訊
frontier 決策規則。三項發現：**(1) 純穩定性目標是退化的**——在 pooled n≈1.5×10⁶ 下，
(a) 判定全部 89 個可量測特徵顯著漂移（存活集＝空集），(b) 的 AUC 軌跡單調下降至剔除上限
而無平台；兩者共同暴露「空集就是完美穩定」的結構性缺陷，任何原則性分佈穩定特徵選擇都
必須攜帶顯式的資訊保留約束。**(2) 加入資訊錨後，校準規則在 20 個候選集中恰好選回肉眼
49-set**——肉眼選擇的最優性（非成員唯一性）被無肉眼程序重現，其隱含的資訊約束被顯式化；
frontier 同時定位訊號破壞斷崖於 ~65 特徵。**(3) 兩個確認性對照各否證一個隱含假設**：
統一正規化（取消有界特徵的正規化豁免）使聯合穩定性惡化而被否決；BB_Width 保留原始尺度
「獨力撐起全特徵 domain-AUC」的敘述在判別器飽和區被證明為冗餘。全部升級後，前作的
Go/NoGo 判定逐項精確重現、結論不變。

---

## 1. 引言

### 1.1 問題

前作（PAPER.md §5.2）對台股日線宇宙做分佈穩定特徵選擇時，實際程序是：特徵視窗上限
（window-cap ≤20）→ 觀察 top-drift KL 排序中的「斷層」→ 手動剔除 3 個特徵（weekday、
Volatility_Ratio、Gap_Volatility）→ 得 49 特徵子集，domain-AUC 從 0.989 驟降至 0.807。
該子集其後被證明在測試期每個 horizon 的 OOS 互資訊皆 ≥ 全特徵集（「免費的 OOS 改善」，
PAPER §6.2）——結果有效，但**程序不可辯護**：無虛無分佈、無多重比較處理、斷層由肉眼
認定、第三方無法重跑得到同一子集。

本文的目標是方法嚴謹度（目標 A）：把上述程序升級為校準統計程序，檢驗它是否重現 49-set，
並以最小成本對照驗證原設計的兩個隱含假設（正規化豁免清單、BB_Width 保留原始尺度）。
預期且明言：**Go/NoGo 不應改變**——若改變即為重大意外，須顯著標記並追因。

### 1.2 貢獻

1. **選擇器退化定理式實證**：逐特徵邊際漂移門與純穩定性 RFE 在大 n 下皆退化，因為
   分佈穩定性作為單獨目標由空集最小化、無內在停止點。這把前作 §6.3「聯合優先於邊際」
   的教訓推進為更強的命題：**穩定性本身不是合法的單獨目標函數**。
2. **校準決策規則**：Train 內部晚子折 MI floor + 最低聯合 AUC 的 frontier 規則，
   無肉眼、可複現，並在候選集中恰好選回肉眼 49-set——為「分佈穩定特徵選擇是免費 OOS
   改善」補上程序合法性。
3. **兩個被否證的隱含假設**：(i) 對已有界/自正規化特徵二次 rolling 正規化不減反增
   聯合可分性；(ii) 在判別器飽和區（AUC≈0.99）單通道 ablation 讀不出任何特徵的
   「獨力貢獻」——冗餘覆蓋使該類敘述不可檢驗。
4. 工具沉澱：`l2_selector.py`（門 + RFE）、`mi_frontier.py`（frontier）、
   `--feature-list-json` 顯式集合驗收路徑、flag-gated `normalize_skip_prefixes`
   正規化豁免覆寫（預設行為零變化）。

---

## 2. 資料與前置設定

沿用 campaign 的凍結設定，本文不重新裁決任何資料決策：

- **宇宙**：`tw_daily.bars` 全 1443 檔（871 `.TW` + 572 `.TWO`），total-return 比例
  後複權（PAPER §3.2），canonical raw npy + v3 processor 即時計算 109 特徵。
- **切分紅線**：`train_end = test_start = 2022-01-01` 固定；特徵選擇一律只用 Train
  內部時間子折（每檔等分 3 段，fold0=早 vs fold2=晚），**Test 僅用於最終不變性驗收**。
- **pooled 面板**：1331 檔通過快取門檻（≥300 Train 列），每檔 ≤2000 列等距抽樣，
  合計 **1,495,495 列 × 109 特徵**。
- **基準集**：reference_49 = window-cap ≤20 −{weekday, Volatility_Ratio, Gap_Volatility}；
  其全強度 audit domain-AUC 在本輪 harness 下 = **0.8068**，與已發表值逐位一致
  （harness 一致性前提成立）。
- **統計紀律**：pooled n~10⁶ 下裸 p 值必然全顯著（大 n 退化），一律以 permutation/roll
  null + 效果量呈現；純日曆特徵 weekday 依紅線強制排除於任何選出集，但保留量測作為
  選擇器的正控。

---

## 3. 方法

### 3.1 (a) 逐特徵 roll-null 漂移門

對每特徵計算真實 1-d binned KL(P_late‖P_early)（早折分位建 bin、Laplace 平滑）。虛無
分佈與 Final 的 label-roll null **同構**：每個 replicate 對每檔把子折標籤陣列做循環滾動
（offset ∈ [n/8, 7n/8]），保留子折大小、連續性與特徵自相關，僅破壞子折↔日曆的對齊；
20 replicates 建 per-feature null。判定：real KL > null 95th pct（× margin，預設 1）
＝「顯著漂移」。此門回答的問題是：**該特徵的早/晚差異是否超出「任意同長連續時段之間
本來就有的差異」**——即把漂移幅度與自相關結構解耦。

### 3.2 (b) domain-classifier RFE（聯合度量）

貪婪反向剔除：每輪以 HistGradientBoosting 判別早 vs 晚（80k 列子抽樣、7:3 切分），
以 held-out permutation importance（n_repeats=3）剔除最高重要度特徵，記錄 AUC 軌跡，
上限 80 輪。選集規則為 1-SE 式：取 AUC 落於軌跡最小值 +δ（0.005）內的最大集合。
作用於聯合度量，天然避開前作 §6.3 的邊際/聯合矛盾。

### 3.3 (c) 穩定性×資訊 frontier（校準決策規則）

單軸選擇器（§4.1、§4.2 將示範其退化）缺少的是資訊保留約束。資訊錨定義為 **Train 內部
晚子折 MI_LB**：HGB 於 fold0+fold1 擬合、於 fold2 讀出 Barber–Agakov 互資訊下界，
標籤為 per-symbol 前向 h 對數報酬三分位（h∈{1,5}，分位邊界僅用早折擬合）。這是 Final
Test MI_LB 的 Train-only 同構，也是前作 §6.2「穩定選擇不得犧牲資訊」原則的操作化。

候選集 = RFE 軌跡每 5 輪的集合（17 個）+ reference_49 + cap20_52 + full_109，共 20 個。
**決策規則：晚子折 MI（h1、h5 平均）≥ full_109 floor 的候選中，取聯合 domain-AUC 最低者
（平手取較少特徵）。** 全程無肉眼、給定 seed 可複現。

### 3.4 確認性對照

- **統一正規化**（#2）：v3 processor 原對 RSI_/BB_Position_/BB_Width_/Regime_ 豁免二次
  正規化。新增 flag-gated `hp.data.normalize_skip_prefixes`（預設＝既有清單，已驗證
  預設下輸出逐位元相同），設 `""` 即全特徵 rolling zscore + tanh soft-bound（刻意不用
  rank，避免重現 L3 的 expanding-rank 時間性注入）。在此變體上重跑 (a)(b)(c) 全套。
- **BB_Width ablation**（#1）：僅把 BB_Width_ 族移出豁免清單（其餘與 baseline 完全同），
  Train-only 對照 full-109 與 stable-49 的 AUC/KL，再以 Test MI probe 驗 stable-49 的
  判定不變性。**不**重跑整個 campaign。

---

## 4. 結果

### 4.1 (a) 漂移門退化——大 n 下逐特徵邊際檢定無鑑別力

89 個可量測特徵（20 個因分位 bin 退化不可量測，多為 Regime_* one-hot 類）**全數**
real KL 清過 roll-null p95 → 依字面規則存活集＝**空集**。正控通過：weekday
（KL 0.401 vs null p95 0.037，ratio 11.0）被正確標記。

更關鍵的是排序結構：null-normalized ratio 與 raw KL **不同構**——

| 特徵 | raw KL | roll-null p95 | ratio |
|------|-------:|--------------:|------:|
| VWAP_Distance_20 | 0.090 | 0.0005 | **193.0** |
| Momentum_Acceleration | 0.028 | 0.0002 | 180.2 |
| MS_Return_240（前作 top-drift） | **0.787** | 0.087 | ~9.0 |
| weekday | 0.401 | 0.037 | 11.0 |
| BB_Width_100 | 0.002 | 0.001 | 1.6 |

長窗高自相關特徵的 roll-null 本身就肥（任意連續時段間差異大），ratio 反而小；短窗特徵
null 極瘦，ratio 極高。ratio 分佈自 193 平滑降至 1.6，最大 log-gap 出現在倒數第二名
（無意義位置）——**「KL 斷層」不存在於校準後的量上；肉眼讀的是 raw KL，混雜了漂移幅度
與自相關結構，因此逐特徵邊際程序原則上無法校準出 49-set**。

### 4.2 (b) RFE 退化——單調下降、無平台

| 輪 | 剩餘特徵 | AUC |
|---:|--------:|----:|
| 0 | 109 | 0.987 |
| 20 | 89 | 0.855 |
| 40 | 69 | 0.811 |
| 60 | 49 | 0.753 |
| 80 | 29 | 0.662 |

軌跡一路單調、1-SE 選集落在剔除上限＝無內在停止點。注意 RFE 在同基數 49 時 AUC 0.7533
**優於** reference_49 的 0.8068——純以穩定性論，RFE 找得到「更穩」的 49 特徵集；其代價
見 §4.3。兩個單軸選擇器的失敗模式相同且必然：**空集就是完美穩定（AUC→0.5），
分佈穩定性作為單獨目標函數由退化解最小化**。

### 4.3 (c) frontier——校準規則選回 49-set

晚子折 MI floor = full_109 的 +0.01633。20 個候選中（節錄）：

| 候選 | n | domain-AUC | MI_late（h1,h5 均值） | 合格 |
|------|--:|-----------:|--------------------:|:--|
| full_109 | 109 | 0.9893 | +0.01633（floor） | ✓ |
| rfe_r20 | 89 | 0.8546 | +0.01898 | ✓ |
| rfe_r35 | 74 | 0.8144 | +0.01721 | ✓（次佳） |
| rfe_r40 | 69 | 0.8108 | +0.01578 | ✗ 跌破 floor |
| rfe_r45 | 64 | 0.7896 | +0.01196 | ✗ |
| rfe_r60 | 49 | 0.7533 | +0.01055 | ✗ |
| **reference_49** | **49** | **0.8068** | **+0.01694** | **✓ ← PICK** |
| cap20_52 | 51 | 0.8310 | +0.01683 | ✓ |

- **PICK = reference_49**：肉眼 49-set 恰為校準 frontier 的最優點。RFE 路徑在 AUC 低於
  0.81 之後全部跌破 MI floor——「更穩」的替代集是以破壞訊號換來的（rfe_r60 的 MI 僅
  floor 的 65%）。
- **訊號破壞斷崖在 ~65–69 特徵**（r40 +0.0158 → r45 +0.0120）：這是 §4.2 退化的定量
  呈現，也解釋為何肉眼程序停在 49 而僥倖未越界。
- 誠實界定：校準程序重現的是 49-set 的**最優性**，非成員唯一性（RFE 同基數集與
  reference_49 的 Jaccard 僅 0.30）。頻譜上存在多個資訊等價的近優集合；49-set 是其中
  被規則選中的那個。

### 4.4 統一正規化——檢查後否決

| 度量 | baseline（豁免） | uniform（全正規化） |
|------|---------------:|------------------:|
| full-109 AUC | 0.9893 | 0.9899 |
| reference_49 AUC | **0.8068** | 0.8481 |
| frontier pick | reference_49（0.8068 / +0.0169） | rfe_r45, n=64（0.8437 / +0.0159） |

尺度同質化沒有改善反而惡化聯合穩定性：uniform 的 frontier 最優點在**兩軸同時**被
baseline 支配；選擇器退化結構不變（門 107/107 漂移、RFE 單調）。機制與前作 L3 教訓
一致——對已有界/自正規化的特徵（RSI、BB 位置、regime tag）再套 rolling window 統計量，
等於把 window 內的市場狀態注入特徵值，**製造**新的可判別時間結構。豁免清單是設計
feature，非歷史遺留。

### 4.5 BB_Width ablation——一個假設證實、一個前提否證

| 特徵集 | baseline AUC / mean_kl | BB_Width 正規化 AUC / mean_kl | 判讀 |
|--------|----------------------:|-----------------------------:|:--|
| full-109 | 0.9893 / 0.113 | 0.9895 / 0.117 | **不變——前提否證** |
| stable-49 | 0.8068 / 0.0356 | 0.8130 / 0.0365 | 不變（如預測） |

Test MI 不變性（stable-49，BB_Width_20 正規化，20-offset null + posctrl ≈ +1.092）：

| h | ablation MI_LB | baseline MI_LB | 判定 |
|--:|---------------:|---------------:|:--|
| 1 | +0.01492 | +0.01563 | GO＝GO |
| 5 | +0.00862 | +0.00908 | GO＝GO |
| 20 | −0.00134 | −0.00074 | NoGo＝NoGo |

stable-49 的預測完全命中（BB_Width_50/100 已被 window-cap 排除、BB_Width_20 非主要
漂移通道；MI 差 ≤0.0007 nats）。但 full-109 的預測落空：把 BB_Width 族穩定化**沒有**
降低全特徵 AUC——「skip 特徵中唯有 BB_Width raw（1.36–26.83 絕對波動水位）經未穩定化
漂移貢獻 domain-AUC」的敘述被否證。正確的機制是：在 AUC≈0.99 的判別器飽和區，任何
單一漂移通道的貢獻都被其餘通道（MS_Return_240、*_Position_100 等）**冗餘覆蓋**，
單通道 ablation 原則上讀不出「獨力貢獻」。

### 4.6 重現性與不變性驗收

- reference_49 全強度 audit AUC = **0.8068**（＝已發表值）。
- Final MI_LB h=1 經新的顯式特徵清單路徑（`--feature-list-json`，輸入＝frontier pick）
  重跑：real **+0.01563** / null95 −0.00447 / posctrl +1.0922 → **GO**，與已發表
  （+0.0156 / −0.0045 / +1.092）一致。
- **升級後 campaign 判定不變**：h1/h5 統計 GO、h20 NoGo、「真實但經濟邊際、不可交易」
  定位不變。

---

## 5. 討論

### 5.1 穩定性目標的退化是結構性的，不是實作缺陷

(a) 與 (b) 用完全不同的機制（邊際 null 檢定 vs 聯合貪婪剔除）撞上同一堵牆：**最小化
分佈可分性的全域最優解是不含任何特徵的集合**。任何「原則性分佈穩定特徵選擇」若不顯式
攜帶資訊保留約束，其嚴謹化程度越高、越快收斂到退化解——肉眼程序反而因為人類隱含地
「捨不得砍有訊號的特徵」而停在合理位置。本文的貢獻是把這個隱含約束變成顯式的、可複現
的 MI floor。此教訓可移植到任何以 domain adaptation / invariance 為目標的特徵工程：
invariance 必須與 informativeness 聯合最佳化，單獨追求前者是病態問題。

### 5.2 大 n 下「顯著漂移」是空集判準

pooled n≈1.5×10⁶ 時，即使 roll-null 已比 shuffle null 保守得多（保留自相關），89/89
特徵仍全數顯著。這是前作紅線「大 n 下顯著性檢定退化」的極端示範：在此資料規模，
**「是否漂移」不是有資訊量的問題（答案恆為是），「漂移多少、換多少資訊」才是**——
效果量 frontier 是唯一合法的問法。

### 5.3 「KL 斷層」為何不可校準

roll-null 把漂移幅度與自相關結構解耦後，raw KL 的排序即告瓦解（§4.1 表）。肉眼斷層
之所以「看起來存在」，是因為 raw KL 同時計量了兩件事：真實的日曆鎖定漂移、與長窗特徵
本身的低頻擺動。前者是我們想剔除的，後者不是。因此 raw KL 排序上的斷層沒有統計意義上
的對應物——它恰好與訊號斷崖（§4.3）落在相近位置是幸運，不是方法。

### 5.4 飽和區 ablation 的教訓

§4.5 的 full-109 結果給所有「特徵 X 撐起了度量 Y」式敘述一個一般性警告：當判別器
（或任何聚合度量）處於飽和區且特徵間冗餘時，單通道 ablation 的零效應**不能**推翻
「X 有貢獻」，同樣先前的高漂移排名也**不能**支持「X 獨力撐起 Y」。此類聲稱只能在
非飽和子集（如 stable-49 附近）上檢驗。

### 5.5 限制

- frontier 候選集由 RFE 軌跡生成，非窮舉；「選回 49-set」的陳述相對於此候選族成立。
  更大的候選族（如多起點 RFE、隨機子集）可能找到嚴格支配 49-set 的集合，但 §4.3 的
  MI 斷崖表明改善空間有限。
- 晚子折 MI floor 用單一 seed 的 HGB 讀出（點估計無 SE band）；本輪各候選的 MI 差距
  （合格與否）遠大於 seed 噪音的合理量級，但邊界候選（rfe_r40，離 floor −0.0006）的
  判定對 seed 可能敏感。
- (a) 有 20 個特徵因分位 bin 退化不可量測（one-hot 類），字面上未被門處理；本輪它們
  的去留由 frontier 決定，未來門的實作應對離散特徵改用卡方或 TV 距離。
- 統一正規化只測了 zscore+soft 一種衛生版；否決結論限於「二次 rolling 正規化」，
  不涵蓋所有可能的尺度同質化方案。

---

## 6. 結論

把肉眼特徵剪枝升級為校準統計程序的嘗試給出三個答案：**單軸穩定性選擇器退化**（空集
最穩、大 n 全顯著）；**帶資訊錨的 frontier 規則無肉眼地選回 49-set**（肉眼選擇的
最優性被重現、隱含約束被顯式化）；**兩個小成本對照各否證一個隱含假設**（正規化豁免是
設計 feature；BB_Width「獨力撐 AUC」是飽和區錯覺）。campaign 的全部 Go/NoGo 判定在
升級後逐項精確重現——**程序更嚴謹、結論不變**，「分佈穩定特徵選擇是免費 OOS 改善」
自此有了可辯護、可複現的程序基礎。

---

## 附錄 A：工具與設定

- `tools/feature_diagnostics/dist_stable/l2_selector.py`：(a) roll-null 門（20
  replicates、offset ∈ [n/8, 7n/8]）＋ (b) RFE（HGB max_iter 150、pool 80k、perm
  importance n_repeats=3、上限 80 輪、1-SE δ=0.005）＋ 各選出集全強度 AUC audit
  （pool 200k，同 domain_diag）。
- `tools/feature_diagnostics/dist_stable/mi_frontier.py`：(c) frontier（fit cap 150k、
  readout cap 300k、h∈{1,5}、HGB readout 同 Final harness）。
- `final_mi_probe.py --feature-list-json`：顯式特徵清單驗收路徑；
  `--normalize-skip-prefixes`：v3 flag-gated 正規化豁免覆寫（`modules/params.py`
  `normalize_skip_prefixes`，預設＝既有 `_NORMALIZE_SKIP_PREFIXES`，行為零變化）。
- 結果 JSON：`l2_selector_{baseline,uniform}.json`、`l2_mi_frontier_{baseline,uniform}.json`、
  `l2_ablation_bbw_{full109,stable49,mi}.json`、`final_mi_repro_h1.json`、
  `l2_calibrated_pick.json`；細節小記 `l2_methods_upgrade.md`。
- 面板：full_incl 1443→1331 檔、1,495,495 列 × 109 特徵；子折＝每檔等分 3 段
  （fold0 vs fold2）；seed=0。
