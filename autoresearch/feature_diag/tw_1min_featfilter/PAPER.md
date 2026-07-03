# 一分鐘頻率下的特徵家族漂移歸因：穩定特徵選擇的不可遷移性與決定性 OOS 改善

**作者**：RLHF_Quant autoresearch（2026-07-04）
**關鍵詞**：分佈漂移、domain-classifier、特徵選擇、微結構、互資訊下界、台股 1 分 K

---

## 摘要

先前工作（tw_dist_stable）在台股日線上證明：分佈穩定性的唯一強槓桿是特徵選擇（L2），
移除長視窗與絕對波動水位特徵可將 domain-classifier AUC 自 0.989 降至 0.807，且該選擇
是免費的 OOS 互資訊改善。本文把同一診斷框架推進到 `kline_freq=1MIN`，回答一個日線結論
無法外推的問題：**一分鐘頻率下，哪些 v3 特徵家族造成 train 內部時間分佈落差？只用
Train 內部子折的特徵過濾能否降低漂移而不犧牲資訊量？**

四個 trial（pilot 歸因 → 全基底 2×2 拆解 → 最小砍集與 MI 語意分解 → 一次性 frozen
test）給出三項主要發現：(1) **1min 的漂移載體與日線不同構，穩定特徵集不跨頻率**——
漂移幾乎全由兩個有號短週期實體比例特徵（`MS_BodyRatio_1/5`，單特徵 KL 0.372）攜帶，
砍 2 個特徵即重現整族移除的 AUC 崩塌（0.917→0.751）；而日線的槓桿（長視窗、波動水位）
在 1min 全數失效（window-cap 階梯全平），日線 stable-49 映射至 1min 幾乎不降 AUC。
(2) **分佈穩定特徵選擇在 1min 從「免費改善」升級為「決定性改善」**：凍結測試（post-2022
一次性）中，全特徵集在 h=5 的 OOS MI_LB 為 −0.069 nats、**顯著低於 label-roll 虛無分佈
帶**——漂移特徵使模型在 OOS 主動學壞；穩定 101 特徵集同 panel 同標籤為 +0.072，
0.141 nat 的符號反轉。(3) **統計 GO 不等於可交易**：以 activity（P(ret≠0)）與
direction|move（P(ret>0|ret≠0)）雙軌分解證明 h=1 的資訊主體是不可交易的微結構均值回歸
方向、h=60 幾乎純為波動聚集之 activity 可預測性；概念漂移為零（IC 符號翻轉率 0.00）。
依既有成本先驗（台股 1min 幅度 11–27bps ≪ 60bps 成本），**RL 判定 NoGo**，瓶頸歸類為
observation edge 的經濟量級，而非 feature／label／concept drift。

---

## 1. 引言

### 1.1 問題與動機

tw_dist_stable campaign 交付了日線的分佈穩定資料集與「L2 特徵選擇 = 唯一強槓桿」的
結論，其 §5.6 頻率階梯（1DAY→5MIN）進一步顯示分佈穩定性隨頻率單調改善、且日線選出的
穩定特徵子集跨頻率不變（stable-AUC ~0.85–0.90）。但 1MIN 一格因處理成本（v3 ~267s/檔）
停跑，留下兩個懸念：(i) 最細取樣粒度下漂移結構是否仍與日線同構？(ii) 該頻率的
`MS_Return_1440`/`MS_Range_1440` 僅 ≈5.3 個交易 session（非日線的 5.7 年），日線
「長窗 = warmup 假影 + 高漂移」的結論**在語意上就不可照搬**。

本文以「family 歸因」為單位補上這一格：不問「哪個特徵漂」，而問「哪一**類**特徵、
因**什麼機制**漂」，並以 Train-only 的校準規則產生一個可交付的穩定觀測集。

### 1.2 貢獻

1. **1min 漂移的機制級歸因**：漂移載體被定位到 2 個特徵（`MS_BodyRatio_{1,5}`），機制
   為 tick 粒度／zero-return 佔比隨盤中活躍度的漂移——rolling zscore 無法正規化掉
   分母（H−L）的離散粒度。此為**微結構 activity 漂移**，與日線的 vol-regime 長窗水位
   漂移不同構。
2. **「穩定特徵集不跨頻率」的否證性結論**：修正前作 §5.6——「L2 子集頻率不變」僅在
   1DAY→5MIN 成立，1MIN 破功；頻率階梯的 full-AUC 單調性亦在最細一格反轉上翹
   （1MIN 0.917 > 5MIN 0.903，同 40 檔基底）。
3. **決定性 OOS 改善的凍結驗證**：全特徵集在 OOS 中 h=5 顯著低於虛無帶（主動誤導），
   穩定選擇將其反轉為正——把前作「免費正則化」精煉為「高漂移零增量特徵是 OOS 的
   主動誤導源」。
4. **MI 語意分解協定**：activity／direction|move 雙軌 2-class 探針，解決 1min 三分位
   標籤 29–58% zero-return 造成的語意混淆，為 intraday MI 判讀提供可重用的誠實工具。

---

## 2. 相關工作（saga 脈絡）

- **tw_dist_stable**（直接前作）：日線 L2 唯一強槓桿、L3 弱且度量打架、穩定選擇=免費
  OOS 改善、§5.7 校準 frontier 規則（本文直接繼承其決策規則與 MI_LB harness）。
- **tw_supervised 系列**：TW 1min |IC| ~10× 日線但冠軍全為微結構均值回歸（11–27bps ≪
  60bps 成本）；1MIN 符號 0/4 翻轉（概念穩定）——本文的 signflip=0 與不可交易性判定
  直接呼應。
- **supervised-LSTM／Kronos 探針**：幅度（vol clustering）軸有真訊號但 tabular 已吃滿；
  方向瓶頸在觀測模態——本文 h=60 的 activity 主導與 RL NoGo 歸類與此一致。

---

## 3. 資料與方法

### 3.1 資料

40 檔 1min 基底（前作 §5.6 的 l4 basis：37 `.TW` + 3 `.TWO`，session-aware 09:00–13:30、
日級公司行為 back-adjust），2018-12 至 2026-06。時間切分固定 `train_end = test_start =
2022-01-01`；Train 內部 per-symbol 3 等時折（fold0 早 ≈2019、fold2 晚 ≈2021）。
**Test 僅於 T004 凍結評估接觸一次。**

### 3.2 觀測

v3 processor 全特徵 **111 個**（zscore rolling w=100、hard clip、volume+microstructure
開啟、`enable_hour_minute_features=True`），依名稱規則分 **11 個 family**（tech 18、
price 25、regime 18、ms_range 10、micro 9、volume 8、stat 6、hlc3_stat 6、ms_return 5、
interaction 3、time 3）。名稱無數字的**隱性長窗**特徵（`Momentum` 的 252-bar rank、
`Momentum_Bull/Bear` 的 MA200、Regime VolPct 的 5000-bar rank ≈ 3.5 天）於 family map
中顯式標記——window-cap 類規則對其結構性失明。

### 3.3 度量（全部 Train 內部，沿用前作）

pooled domain-classifier AUC（主）、逐特徵 1-d binned KL 與 |Δmean|（輔）、標籤
H(y)／類別佔比逐折（label drift）、IC 符號翻轉率（concept drift）、晚折 MI_LB
（fold0+1 擬合、fold2 讀出，per-symbol 三分位標籤僅早折擬合邊界；資訊保留錨）。
決策規則沿用前作 §5.7 frontier：**晚折 MI ≥ 全特徵 floor 的候選中取最低 AUC**。

### 3.4 1min 特有的方法修正

(i) **標籤先算再抽樣**：1min 每檔 Train 列數（~20 萬）遠超 pooling 列上限，forward-h
標籤必須在**完整連續序列**上計算後才可作列抽樣（直接抽樣會毀掉 horizon 語意）；
(ii) **MI 語意分解**：h≤5 三分位標籤有 29–58% zero-return，中類 ≈「不動」——以
activity（全列，y=1{ret≠0}）與 direction|move（非零列，y=1{ret>0}）雙軌 2-class 探針
分解 MI 語意；(iii) probe power：每輪以 label-roll null band + positive control
（posctrl ≈ ln3 上限）確認非 underpowered。

---

## 4. 結果

### 4.1 Family 歸因：漂移集中於 ms_range 的短週期有號通道（T001/T002）

40 檔 pooled（600k 列）候選掃描摘要：

| 候選 | 砍掉 | n | domain-AUC | 晚折 MI(mean h1,5,60) |
|------|------|--:|---------:|---------:|
| full_v3 | — | 111 | 0.9172 | +0.0446（floor） |
| no_ms_range | 全 family（10） | 101 | 0.7395 | +0.0462 |
| no_msr_body | MS_BodyRatio_*（5） | 106 | 0.7511 | +0.0468 |
| no_msr_short | p∈{1,5} 兩通道（4） | 107 | 0.7413 | +0.0465 |
| no_msr_level / no_msr_long | 無號 level / 長週期 | 106/107 | 0.9155 / 0.9170 | — |
| drop_body1 | 單特徵 | 110 | 0.8044 | +0.0471 |
| **drop_body15** | **2 特徵** | 109 | **0.7513** | +0.0469 |
| cap240 → cap10 | window-cap 階梯 | 108→29 | 0.944–0.947（**全平**） | — |
| stable49_map | 日線 stable 規則映射 | 49 | 0.9430 | +0.0416 |
| **msr_short_no_stat** | short 4 + stat 6 | 101 | **0.7385**（PICK） | +0.0466 |

- `MS_BodyRatio_1` 單特徵 KL 0.372（#2 = `MS_BodyRatio_5` 0.086，#3 = Lower_Shadow
  0.061）：**砍 2 個特徵重現整族移除**（0.7513 vs 0.7511）；無號 range level 與長週期
  完全無辜。殘餘 AUC ~0.74 為 Shadow/Body/OC_Gap 擴散殘餘——與日線 §5.2 的殘餘結構
  同構（vol-regime 驅動、無單點可砍）。
- **日線槓桿全數失效**：cap 階梯 240→10 全平；stable49_map 幾乎不降 AUC（其 cap20 規則
  保留了 `MS_Range_1/5`、`MS_BodyRatio_1/5`——1min 漂移軸與日線正交）。
- 12 檔 pilot（T001）正確排出 drift 槓桿，但其 MI 排序（no_ms_range 丟 h5 MI −0.045）
  在 40 檔下**反轉**——**pilot 只可排 drift，MI 資格判定必須全基底**。

### 4.2 三種漂移的分離

- **Feature drift**：如上，單點集中（BodyRatio 短通道）+ 擴散殘餘。
- **Label drift**：中等，主成分即同一機制的標籤面——zero-return 佔比早→晚下降
  （h1 0.59→0.52、h5 0.38→0.31，2019 低活躍 → 2021 高活躍），H(y) 漂移 ≤0.06。
- **Concept drift**：**≈0**。IC 符號翻轉率 0.00（全候選、h=5）——日線的「方向翻轉」
  失效模式在 1min 不存在（與 saga 1MIN 先例一致）。

### 4.3 MI 語意分解：統計資訊的可交易性定位（T003）

| h | activity（全列） | direction\|move（非零列） | move_frac(late) |
|--:|---------------:|------------------------:|---------------:|
| 1 | +0.0285 | **+0.1006** | 0.478 |
| 5 | +0.0393 | +0.0457 | 0.694 |
| 60 | +0.0158 | +0.0064 | 0.895 |

h=1 的資訊主體是 direction|move（≈14.5% of ln2）——即 saga 已定量的 bid-ask bounce
微結構均值回歸，**真實但不可交易**；h=5 兩語意各半；h=60 幾乎純 activity（vol
clustering）。**五個分解候選的數值全部 ±0.001 內一致**：被砍特徵對兩種語意皆零貢獻，
是教科書級「高漂移零增量」特徵。

### 4.4 凍結測試：決定性 OOS 改善（T004，test 唯一一次）

40 檔全序列、winner 與 full 共用同一 panel、20-offset label-roll null、posctrl ≈ ln3：

| h | winner（101 特徵） | full（111 特徵） | 判定 |
|--:|-----------------:|---------------:|:--|
| 1 | **+0.04209** | +0.04205 | 兩者 GO（打平） |
| 5 | **+0.07218** | **−0.06892** | winner GO ／ full **顯著低於 null 帶** |
| 60 | +0.00116 | −0.00988 | winner 邊際 GO ／ full NoGo |

與日線（前作 §5.4：stable 每 h ≥ full、最大差距 h20 的 −0.0007 vs −0.0141）對照，
1min 的 h=5 出現**符號反轉**（0.141 nat swing）：full set 不只是浪費維度，其漂移特徵
使 GBDT 在 OOS **比拿到打亂標籤的模型更差**——訓練期學到的 BodyRatio 粒度規則在
測試期系統性反向。

---

## 5. 討論

### 5.1 穩定特徵選擇：從免費正則化到主動誤導源的移除

前作將日線結論表述為「分佈穩定特徵選擇是無代價的正則化」。1min 結果把它加強一級：
當漂移特徵的漂移軸與標籤生成機制耦合（activity 同時驅動 BodyRatio 分佈與 zero-return
佔比），模型會把漂移特徵當成有效規則學進去，OOS 時**系統性反向**。此時特徵過濾不是
「省維度」，是**移除主動誤導源**——這解釋了為何改善幅度（0.141 nat）遠大於日線。

### 5.2 頻率軸上的結構斷裂

「穩定特徵集頻率不變」在 1DAY→5MIN 成立、1MIN 破功，且 full-AUC 單調性同時反轉上翹。
兩者同因：bar 粒度特徵（單 bar 實體比例）只在最細取樣格上暴露 tick 粒度漂移，任何
聚合（≥5MIN）都會稀釋它。**方法學結論：分佈穩定性診斷必須在部署頻率上原生執行，
不可自鄰近頻率外推**——即便相隔僅一級（5MIN→1MIN）。

### 5.3 統計 GO ≠ 可交易（不變式第三次確認）

本文所有凍結 GO 的語意都被分解鎖定在（不可交易的）微結構方向與 vol-clustering
activity，與前作 §5.6 15MIN 的判定、saga 監督式 1MIN 的幅度定量完全一致。**RL NoGo**：
瓶頸不是可過濾的 feature drift、不是不存在的 concept drift，而是 observation edge 的
經濟量級（根因 A 家族）。正面遺產是：h=60 的 activity 成分（+0.016 nats）屬 sizing／
vol-targeting 素材，銜接已重開的 sizing 軸脈絡。

### 5.4 限制

- **L3 未在 1min 重掃**：固定 zscore 繼承日線先驗（rank 注入聯合結構、zscore 勝）；
  1min 的 normalization 重排序未被否證，僅被先驗跳過。
- 40 檔基底承襲倖存者快照與 intraday 處理成本上限；漂移歸因的機制（tick 粒度）
  理應與池組成弱相關，但未在更大池上驗證。
- bar-based horizon 跨隔夜／午休黏合（h=240 ≈ 0.9 個 session）；per-session 特徵
  與 horizon 定義為 open thread。
- 三分位標籤的 zero-inflation 由雙軌分解緩解而非消除；等價的 conditional-tercile
  標籤族未掃。
- HGB 單 seed（deterministic）；候選間差異遠大於已知 seed 噪音，但未做 seed 帶。

---

## 6. 結論

在 40 檔台股 1 分 K 上，我們把分佈漂移歸因到 2 個特徵與一個明確機制（tick 粒度／
activity 漂移），證明日線的穩定特徵結論不可跨頻率外推；以 Train-only 校準規則交付
穩定 101 特徵觀測集（`msr_short_no_stat`），並在一次性凍結測試中證明它把全特徵集的
OOS 主動誤導（h5 −0.069）反轉為 +0.072——分佈穩定特徵選擇在 1min 是**決定性** OOS
改善。同時誠實判定：該統計訊號的語意是不可交易微結構 + activity，成本牆不破，
**不投 RL**。`MS_BodyRatio_1/5` 進入拒絕清單；未來任何 tw 1min 監督／RL 工作應以
穩定集為預設觀測。

**未來工作**：(1) L3 normalization 的 1min 原生重掃；(2) per-session 特徵與 horizon
（去隔夜黏合）；(3) h=60 activity 成分接入 sizing／vol-targeting 軸；(4) 殘餘 0.74
的 Shadow/Body 擴散漂移——疑似 1min 的不可達 floor，與日線 0.807 同類。

---

## 附錄

### A. 工具
- `tools/feature_diagnostics/dist_stable/family_sweep.py`：family 歸因掃描（cache →
  標籤先算再抽樣 pooling → 24 候選 × {AUC, KL, |Δmean|, 晚折 MI, signflip} + label
  drift + null/posctrl + MI 語意分解 + frontier 決策）。
- `tools/feature_diagnostics/dist_stable/final_mi_probe.py`（1MIN 擴充，flag-gated）：
  `--feature-sets-json` 多集共 panel、`--max-rows-per-split` intraday 記憶體護欄
  （標籤先算）、`--enable-hour-minute` 觀測對齊。
- 1min v3 特徵 cache：`.diag_cache/tw1min_featfilter/`（40 檔，~267s/檔可重建）。

### B. 關鍵設定
- 切分：`train_end = test_start = 2022-01-01`；Train 內 per-symbol 3 等時折。
- 觀測：v3、111 特徵、zscore(w=100)+hard clip、volume/micro/hour-minute 開。
- 標籤：per-symbol 三分位（僅早折/fit 擬合邊界）；MI h∈{1,5,60}；null 20 offsets
  （Train 內部校準 8）；HGB 同前作附錄 B。
- 決策：晚折 MI ≥ full floor 中取最低 domain-AUC（前作 §5.7）。

### C. 可複現
四個 trial 的完整 JSON（`ff_00{1..4}_sweep/frozen.json`）、報告（`reports/ff_00{1..4}.md`）、
winner 清單（`t004_sets.json`）皆位於 `autoresearch/feature_diag/tw_1min_featfilter/`；
決策骨架見 `research_tree.md`，終態見 `closure.md`（baseline.md §C-5 L-FF01）。
