# L2 方法嚴謹度升級小記 — 校準選擇器 + 統一正規化否決 + BB_Width ablation

> 學術體例完整版見姊妹篇 [PAPER_L2_selector.md](PAPER_L2_selector.md)（含討論與限制節）。

> 2026-07-02 事後方法學升級（目標 A：可辯護性/可複現性，非找 edge）。範圍：把 §5.2 的
> 「window-cap + 肉眼 KL 斷層 + 手動砍 3 特徵」升級為校準過的統計程序，並以兩個小成本
> 對照（統一正規化、BB_Width ablation）驗證原設計的兩個隱含假設。
> **預期並確認：Go/NoGo 不變**（h1/h5 統計 GO、h20 NoGo、不可交易）。
> 工具：`tools/feature_diagnostics/dist_stable/{l2_selector,mi_frontier}.py`；
> 結果 JSON：`l2_selector_{baseline,uniform}.json`、`l2_mi_frontier_{baseline,uniform}.json`、
> `l2_ablation_bbw_{full109,stable49,mi}.json`、`final_mi_repro_h1.json`。
> 全程 Train 內部早/晚子折（fold0 vs fold2）；Test 僅用於最後的重現性/不變性驗收。

## TL;DR

1. **單軸選擇器皆退化**：(a) 逐特徵 roll-null 漂移門在 pooled n≈150 萬列下 89/89 可量測
   特徵全數「顯著漂移」→ 存活集=空集；(b) domain-classifier RFE 的 AUC 軌跡單調下降到
   round 上限、無平台。根因相同：**空集就是完美穩定——純穩定性目標沒有內在停止點**，
   肉眼 49-set 隱含編碼了「保留有訊號特徵」的資訊約束。
2. **(c) 穩定性×資訊 frontier 規則（Train-only、無肉眼）在 20 個候選集中恰好選出
   reference_49**：晚子折 MI ≥ full-109 floor 的候選中取最低 domain-AUC → pick =
   reference_49（AUC 0.8068 / MI_late +0.0169）。**肉眼 49-set 的最優性被校準程序重現**
   （成員資格則非唯一：RFE 同基數集更穩但 MI 跌破 floor）。
3. **統一正規化（衛生版 #2）檢查後否決**：讓 RSI/BB/Regime 也走 rolling zscore+soft 後，
   frontier 最優點在兩軸上被 baseline 支配（0.8437/+0.0159 vs 0.8068/+0.0169）、ref-49
   聯合 AUC 反升到 0.8481——再證 §6.3「變換可注入可判別聯合結構」；原設計豁免有界特徵
   是正確的。
4. **BB_Width ablation：預測 (b) 證實、預測 (a) 的前提被否證**：stable-49 不變
   （0.8130 vs 0.8068）；但 full-109 也不變（0.9895 vs 0.9893）——BB_Width raw 的漂移
   貢獻在 AUC≈0.99 飽和區與其他長窗通道**冗餘**，並非「唯一經未穩定化漂移貢獻 AUC」。
5. **重現性**：reference 49-set 全強度 audit AUC = 0.8068 精確重現；Final MI_LB h=1 經
   `--feature-list-json` 路徑重跑 = +0.01563 / null95 −0.00447 / posctrl +1.092 → GO，
   與已發表數字一致。

## 1. 校準選擇器（baseline normalization，1,495,495 列 × 109 特徵）

### (a) 逐特徵 roll-null 漂移門 — 退化（誠實記錄）

Null 與 `final_mi_probe.py` 的 label-roll null 同構：對每檔把子折標籤做循環滾動
（offset ∈ [n/8, 7n/8]，保留子折大小/連續性/特徵自相關，破壞子折↔日曆對齊），20 次
replicate 建 per-feature null。結果：

- 89 個可量測特徵（20 個因分位 bin 退化不可量測，多為 Regime_* one-hot）**全數**
  real KL > null p95 → 依字面規則存活集=空集。大 n 下逐特徵邊際檢定對「可接受 vs 致命」
  漂移無鑑別力——這正是紅線「大 n 顯著性退化」的實證。
- **weekday 正控通過**：kl 0.401 vs null p95 0.037（ratio 11.0），被門正確標記。
- **null-normalized ratio 排序與 raw KL 排序不同構**：roll-null 對高自相關長窗特徵給出
  肥 null（MS_Return_240 raw KL 0.787 但 ratio 僅 ~9），短窗特徵 ratio 反而極高
  （VWAP_Distance_20 ratio 193）。ratio 分佈平滑（193→1.6）無斷層（最大 log-gap 在底部，
  無意義）。**肉眼「KL 斷層」讀的是 raw KL，混雜漂移幅度與自相關結構；逐特徵邊際程序
  無法校準出 49-set。**

### (b) domain-classifier RFE — 單調、無平台

Permutation-importance 貪婪剔除，80 rounds：AUC 0.987 (109) → 0.662 (29) 一路單調。
1-SE 式選集規則選在 round 上限＝無自然停止點。同基數對照：RFE 砍到 49 特徵時
AUC 0.7533 **優於** reference_49 的 0.8068（更穩），但晚子折 MI +0.0106 ≪ floor
+0.0163（丟訊號）——穩定性單獨最小化會犧牲資訊。

### (c) 穩定性×資訊 frontier — 校準決策規則（主結果）

資訊錨＝Train 內部晚子折 MI_LB（HGB fit 於 fold0+1、readout 於 fold2，per-symbol
三分位標籤、邊界只用早折擬合——§6.2「免費改善」原則的 Train-only 操作化）。
決策規則：**MI_late ≥ full-109 floor 的候選中取最低 domain-AUC**（平手取較少特徵）。

| 候選 | n | domain-AUC | MI_late(h1,h5 mean) | 合格 |
|------|--:|----------:|--------------------:|:--|
| full_109 | 109 | 0.9893 | +0.01633（floor） | ✓ |
| rfe_r20 | 89 | 0.8546 | +0.01898 | ✓ |
| rfe_r35 | 74 | 0.8144 | +0.01721 | ✓ |
| rfe_r40 | 69 | 0.8108 | +0.01578 | ✗（跌破 floor） |
| rfe_r45 | 64 | 0.7896 | +0.01196 | ✗ |
| rfe_r60 | 49 | 0.7533 | +0.01055 | ✗ |
| **reference_49** | **49** | **0.8068** | **+0.01694** | **✓ ← PICK** |
| cap20_52 | 51 | 0.8310 | +0.01683 | ✓ |

- **PICK = reference_49**：肉眼 49-set 落在校準 frontier 的最優點。
- **MI 斷崖在 ~65-69 特徵**（r40 +0.0158 → r45 +0.0120）：RFE 砍超過此點開始破壞訊號，
  是「純穩定性退化」的定量呈現。

## 2. 統一正規化 arm（#2 衛生版）— 否決

`--normalize-skip-prefixes "" --clip-strategy soft`（全特徵 rolling zscore + tanh
soft-bound；flag-gated，預設行為不變，已驗證預設下與舊輸出逐位元相同）：

| 度量 | baseline（豁免） | uniform（全正規化） |
|------|---------------:|------------------:|
| full-109 AUC | 0.9893 | 0.9899 |
| reference_49 AUC | **0.8068** | 0.8481 |
| frontier pick | reference_49（0.8068 / +0.0169） | rfe_r45 n=64（0.8437 / +0.0159） |

Uniform 的 frontier 最優點在**兩軸同時**被 baseline 支配；ref-49 在 uniform 下 MI_late
最高（+0.0202）但 AUC 輸給 pick 0.0044。選擇器退化結構不變（gate 107/107 漂移、RFE 單調）。
**結論：尺度同質化不改善反而輕微惡化聯合穩定性（正規化製造新的可判別時間結構），
baseline 的豁免設計（有界特徵不二次正規化）維持 canonical。**

## 3. BB_Width ablation（#1，Train-only + Test MI 不變性）

`--normalize-skip-prefixes "RSI_,BB_Position_,Regime_"`（僅 BB_Width_ 族改走正規化，
其餘與 baseline 完全相同）：

| 特徵集 | baseline AUC / mean_kl | BB_Width 正規化 AUC / mean_kl | 判讀 |
|--------|----------------------:|-----------------------------:|:--|
| full-109 | 0.9893 / 0.113 | 0.9895 / 0.117 | **不變——前提否證**（冗餘） |
| stable-49 | 0.8068 / 0.0356 | 0.8130 / 0.0365 | 不變（如預測） |

- **預測 (b) 證實**：stable-49 對 BB_Width 正規化不敏感（BB_Width_50/100 已被 window-cap
  排除；BB_Width_20 非 top-drift 通道）。
- **預測 (a) 的前提被否證**：full-AUC 沒有掉。BB_Width raw（1.36–26.83 絕對波動水位）
  確實漂移，但在 AUC≈0.99 的飽和區其貢獻與 MS_Return_240/BB_Position_Momentum_100 等
  長窗通道完全冗餘——移除單一漂移通道不動聯合可分性。「skip 特徵中唯有 BB_Width 經
  未穩定化漂移貢獻 domain-AUC」的敘述應修正為「BB_Width 的漂移貢獻非唯一亦非必要」。
- **Test MI 不變性**（stable-49，BB_Width_20 正規化，20-offset null + posctrl）：

| h | ablation MI_LB | baseline MI_LB | 判定一致？ |
|--:|---------------:|---------------:|:--|
| 1 | +0.01492（null95 −0.00437） | +0.01563 | GO＝GO ✓ |
| 5 | +0.00862（null95 −0.00427） | +0.00908 | GO＝GO ✓ |
| 20 | −0.00134（null95 −0.00208） | −0.00074 | NoGo＝NoGo ✓ |

  三個 horizon 判定與 baseline 完全一致，幅度差 ≤ 0.0007 nats（posctrl ≈ +1.092 不變）
  ——stable-49 對 BB_Width 正規化在 Test MI 層級亦不敏感，預測 (b) 全面證實。

## 4. 重現性驗收

- reference 49-set 全強度 domain-AUC audit：**0.8068**（= 已發表值）。
- Final MI_LB h=1 經新 `--feature-list-json` 路徑（校準 pick 集）：real **+0.01563**、
  null95 −0.00447、null mean −0.00509、posctrl +1.0922 → **GO**（= 已發表
  +0.0156/−0.0045/+1.092）。

## 5. 方法學 lessons（升級進 CLOSURE）

- **L-DS-M1**：分佈穩定特徵選擇的目標函數必須帶資訊保留錨（晚子折 MI floor）；
  純穩定性目標退化（空集最穩）。肉眼程序碰巧編碼了這個錨，校準程序把它顯式化。
- **L-DS-M2**：大 n（~10⁶）下逐特徵邊際漂移檢定全數顯著、無鑑別力；漂移判定要在
  聯合度量（domain-AUC）＋效果量 frontier 上做，與 §6.3「聯合優先」一致且更強。
- **L-DS-M3**：roll-null 把「漂移幅度」與「特徵自相關」解耦後，raw KL 排序不再成立
  （長窗特徵 null 肥、短窗 ratio 高）；「KL 斷層」式肉眼讀法不可校準、不可複現。
- **L-DS-M4**：對已有界/自正規化特徵二次 rolling 正規化（統一正規化）不減反增聯合
  可分性；normalization 豁免清單是設計 feature 不是 bug。
- **L-DS-M5**：在判別器飽和區（AUC≈0.99）單通道 ablation 讀不出貢獻（冗餘覆蓋）；
  「某特徵撐住 AUC」的說法必須在非飽和子集上驗證。
