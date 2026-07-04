# Fill 順序即漂移載體：一分鐘頻率下 normalization 重掃、L2×L3 替代性與 per-session 標籤協定

**作者**：RLHF_Quant autoresearch（2026-07-04）
**關鍵詞**：分佈漂移、正規化、缺失值處理順序、pipeline artifact、per-session horizon、台股 1 分 K

---

## 摘要

前作（tw_1min_featfilter）將台股 1 分 K 的分佈漂移歸因到兩個有號短週期實體比例特徵
（`MS_BodyRatio_1/5`，單特徵 KL 0.372），機制陳述為「tick 粒度／zero-return 佔比隨活躍度
漂移，rolling zscore 救不了分母粒度」，並以移除特徵（穩定 101 集）取得凍結驗證的決定性
OOS 改善；L3 normalization 軸則被日線先驗（zscore 勝 rank）跳過。本文補上該懸念：在同
40 檔基底上原生重掃 L3（11 臂、單次 NaN-preserving raw cache + 事後變換）、以 9-cell
交互網格對決「濾特徵 vs 換正規化 vs 並用」、並量測隔夜黏合對 drift/MI 的貢獻。三項發現：
(1) **主漂移載體不是本質 tick 粒度，而是 fill 順序的 pipeline 產物**——`MS_BodyRatio_{p}`
在零振幅窗（H−L=0）產 NaN，processor「normalize→ffill→fillna(0)」把 NaN 變成 run-length
隨活躍度漂移的 stale-fill 結構；把順序反過來（先補洞再 normalize）即令 body1 KL
0.372→0.0053、full-AUC 0.917→0.746，**不砍任何特徵到達與砍特徵路線相同的 frontier 點**；
同時日線「zscore 勝 rank」的聯合 AUC 排序在 1min **反轉**（rank 0.788 < zscore 0.917），
L3 結論與 L2 一樣不可跨頻率外推。(2) **修 pipeline 與砍特徵是替代品而非互補品**：交互
網格中給定 prefill，drop_body15 完全多餘（ΔAUC 0.0001），兩路同撞 ~0.734–0.75 的
Shadow/Body 擴散殘餘 floor。(3) **bar-based horizon 在稀疏 1min 資料上有結構性缺陷**：
h=60 的 label 有 44% 跨隔夜（低流動性標的每 session bar 數遠低於 270），session-pure
標籤使晚折 MI +70~78%（+0.0132→+0.0225）且歸因乾淨在標籤協定；但時段分層（size-matched）
顯示漂移於 session 內均勻，processor 級 session-reset 不立案。所有效應的絕對量級仍
~2% H(y)：**成本牆不破、RL NoGo 不變**；凍結測試依預登記規則主動放棄（邊際支配不值得
同一 test 期的第二次接觸）。

---

## 1. 引言

### 1.1 問題

tw_1min_featfilter 結案時留下兩條 open thread：(i) L3 normalization 在 1min 的重排序
「未被否證，僅被日線先驗跳過」；(ii) 1min 序列跨隔夜黏合對 drift 與 MI 的貢獻未量測。
本 campaign 執行這兩項，核心的可否證假設是：**rank 類變換能否「救回」被拒特徵
`MS_BodyRatio_1/5`**——若 granularity 漂移在 rank 空間消失，則「移除特徵」與「換正規化」
是同一 frontier 上可比的兩條路，穩定特徵集的拒絕清單就不是唯一解。

### 1.2 貢獻

1. **機制級改寫**：前作「rolling zscore 救不了分母粒度」的陳述被精修為「救不了的是
   normalize→fill 順序下的 NaN/stale-fill 結構」——一個可修復的 pipeline artifact，
   而非不可救的本質漂移。smoke 階段的保真度 gate 意外暴露此機制（見 §3.2）。
2. **L3 頻率不可外推的第二例**：日線 rank-vs-zscore 聯合 AUC 排序在 1min 反轉；長窗
   zscore 在 NaN-riddled 特徵上退化（恆 0 或 KL 爆炸）。與 L-FF01「L2 不跨頻率」合併成
   一般教訓：**分佈穩定性的所有層（L2/L3）都必須在部署頻率上原生診斷**。
3. **替代性定理（經驗）**：修 fill 順序與砍漂移特徵移除同一條漂移通道，並用無增量；
   拒絕清單在 pipeline 修復後變為非必需（部署簡化路徑）。
4. **per-session 標籤協定**：h≥60 的 1min 監督 probe 應排除跨 session 的 forward
   return（44% 稀釋、MI +70~78%）；h≤5 不必。四種 MI 讀出（bar_all / bar_within /
   sess_pure / cross_only）的分解設計可重用。

---

## 2. 相關工作（saga 脈絡）

- **tw_1min_featfilter**（直接前作）：漂移歸因到 MS_BodyRatio_1/5、穩定 101 集凍結驗證、
  RL NoGo（L-FF01）。本文沿用其 40 檔基底、3 時折、frontier 規則與全部方法學紀律。
- **tw_dist_stable §5.3/§5.7**：日線 L3 弱槓桿、rank 引入聯合結構、zscore 勝；frontier
  規則（晚折 MI ≥ full floor 取最低 AUC）。本文證明其 §5.3 排序不跨頻率。
- **tw_universe_gate（L-UG01）**：pool 大小本身移動 pooled AUC——本文時段分層桶
  size-match 直接引用此教訓。

---

## 3. 資料與方法

### 3.1 資料與度量

同前作：40 檔 1min（37 `.TW` + 3 `.TWO`，session-aware 09:00–13:30、back-adjust），
`train_end=2022-01-01`，Train 內 per-symbol 3 等時折；pooled domain-AUC（主）、逐特徵
1-d binned KL（輔）、晚折 MI_LB（fold0+1 擬合、fold2 讀出；per-symbol 三分位標籤僅早折
擬合邊界）、label 完整序列先算再 subsample（L-FF01）；null band + posctrl 每輪校準
（本文 null p95 −0.003~+0.001、posctrl +0.64~+1.10 ≫ null → powered）。
**Test（post-2022）全程未接觸**（見 §5.4）。

### 3.2 單次 raw cache + 事後變換（成本結構）與保真度 gate

v3 normalization 是特徵計算後的純 per-column rolling 變換（skip-prefixes 豁免 RSI_/
BB_Position_/BB_Width_/Regime_），而 ~267s/檔成本幾乎全在特徵計算——故建一次
**NaN-preserving raw cache**（新診斷 flag `data.diag_skip_tail_fill`，預設 False 零行為
變化），每個 L3 變體以事後 rolling 變換復刻 processor 語意（變換→clip→ffill→fillna(0)）。

保真度 gate 的第一次失敗即本文最重要的發現來源：初版 raw cache 沿用 processor 尾端的
raw 尺度 ffill，posthoc zscore100 與 processor 產物差異巨大（AUC 0.90 vs 0.99、body1
KL 0.014 vs 0.222，3 檔 smoke）——差異條目僅 1.25%，全集中在 NaN-heavy 特徵。追查得
`MS_BodyRatio_{p}` 於 (H−L)=0 時 `.replace(0, np.nan)`（`multi_scale_range.py`），
processor 順序「normalize（NaN 經 rolling 傳染 w 窗）→ ffill → fillna(0)」產生 stale-fill
run。修正後（NaN-preserving cache）posthoc zscore100 對 processor 產物的差異降到 0.04%
條目（首 w 列邊界 + HGB 噪音 ~0.001 nats），保真成立；「先補洞再 normalize」則顯式登記
為 pipeline 變體臂 `prefill_zscore100`。

### 3.3 三個 trial

- **T001**：11 臂 × full 111 特徵——cacheref（processor zscore100，錨+floor）、posthoc
  zscore{30,100,270,1350}、rolling rank{270,1350,5000}（非 expanding，避開日線教訓）、
  tanh100、zscore100_soft、prefill_zscore100。
- **T002**：{cacheref, prefill, rank1350} × {full_v3(111), msr_short_no_stat(101),
  drop_body15(109)} 9-cell 交互。
- **T003**：per-session 量測（deployed 觀測）：四種 MI 讀出分解 label 協定效應；
  時段分層（open30/mid/close30，size-matched 74.5k 列/桶）domain-AUC 與 KL。

---

## 4. 結果

### 4.1 T001：L3 原生重掃——fill 順序即漂移載體（H1、H2 雙否證）

| variant | AUC | body1_kl | MI mean（h1/5/60）|
|---|--:|--:|--:|
| cacheref（deployed）| 0.9172 | 0.372 | +0.0446（floor；精確重現 ff_002）|
| zscore30 | 0.8716 | 0.346 | +0.0407（<floor）|
| zscore270 / zscore1350 | 0.892 / 0.904 | **nan（恆0退化）**；body5 爆 0.53/0.42 | +0.053 / +0.058 |
| rank270 / rank1350 / rank5000 | 0.788 / 0.788 / 0.885 | 0.080 / 0.031 / 0.055 | +0.051 / +0.053 / +0.059 |
| tanh100 / zscore100_soft | 0.912 / 0.915 | 0.368 | +0.045 / +0.044 |
| **prefill_zscore100** | **0.7464** | **0.0053** | **+0.0469** |

- **H1（zscore100 仍是贏家）否證**；且日線排序反轉：1min rank 聯合 AUC 遠低於 zscore
  （日線相反）。
- **H2（rank 救不回）部分否證、機制改寫**：rank 部分救回（其中含 `min_periods=max(50,
  w//50)` 對 NaN 窗的容忍成分——zscore 臂 min_periods=window 則 NaN 不耐）；prefill
  完全救回且殘餘 top-drift（Shadow/Body ~0.06）與 ff 砍特徵後的殘餘同構。
- 長窗臂（zscore1350/rank5000）MI 增益大（h5 +0.112/+0.116）但 mean_kl 同步升——
  日線「變換注入可判別聯合結構」教訓的 MI 面鏡像，依預登記規則（聯合 AUC 為主）不採。

### 4.2 T002：L2×L3 交互——替代品，不疊加（H3 證實）

| variant \ set | full (111) | msr101 | drop_body15 (109) |
|---|---|---|---|
| cacheref | 0.9172 / +0.0446 | 0.7385 / +0.0468 | 0.7513 / +0.0467 |
| prefill | 0.7464 / +0.0464 | **0.7339 / +0.0472** | 0.7463 / +0.0468 |
| rank1350 | 0.7880 / +0.0528 | 0.7679 / +0.0516 | 0.7763 / +0.0518 |

給定 prefill，drop_body15 完全多餘（ΔAUC 0.0001）；給定 msr101，prefill 僅 −0.0046。
9 cells MI 全 ≥ floor。**部署含義**：processor 若修 fill 順序，拒絕清單非必需（prefill×full
零特徵犧牲 ≈ 砍特徵路線）；stat 家族移除是唯一殘存 L2 增量（−0.012）。殘餘 ~0.734–0.75
floor 對並用免疫，與日線 0.807 殘餘同類（vol-regime 擴散、無單點可砍）。

### 4.3 T003：per-session 效應——h60 標籤協定重要、session-reset 不立案（H4 半證實）

| set | h | 跨界佔比 | bar_all | bar_within | sess_pure | cross_only |
|---|--:|--:|--:|--:|--:|--:|
| msr101 | 1 | 0.9% | +0.0375 | +0.0381 | +0.0378 | +0.0151 |
| msr101 | 5 | 4.5% | +0.0882 | +0.0905 | +0.0863 | +0.0177 |
| msr101 | 60 | **44.1%** | +0.0132 | +0.0122 | **+0.0225** | +0.0121 |
| full | 60 | 44.1% | +0.0111 | +0.0077 | **+0.0197** | +0.0078 |

h60 跨界 44%（稀疏標的效應：44% ≫ 滿 session 理論值 22%）；sess_pure 使 MI +70~78%，
且 bar_within ≈ bar_all 證明增益來自標籤/邊界協定而非讀出列組成。h1/h5 零效應。
穩定 101 ≥ full 在 sess 協定下第四次複現。時段分層（size-matched）：open30 0.9133 >
close30 0.9073 > mid 0.8970，body1 KL 三桶均勻（~0.34）——漂移於 session 內均勻，
無 session-time 特徵處理立案依據。

---

## 5. 討論

### 5.1 「本質漂移」與「pipeline 產物」的區分是可操作的

前作把 body1/5 漂移歸為不可正規化的本質 tick 粒度；本文證明其主體是 fill 順序 artifact。
方法學上值得記錄的是**發現路徑**：機制不是由假設驅動的實驗找到的，而是保真度 gate 的
「失敗」暴露的——復刻 deployed pipeline 時 1.25% 對不上的條目集中在哪裡，哪裡就是
pipeline 對數據做了語意性動作的地方。**診斷工具對 deployed pipeline 的逐條目保真檢查，
本身就是一個漂移歸因工具。**

### 5.2 頻率外推的失效現在覆蓋 L2 與 L3

L-FF01 證 L2（穩定特徵集）不跨頻率；本文證 L3 排序（rank vs zscore）同樣反轉、且長窗
zscore 在 1min 的 NaN 密度下退化。合併教訓：分佈穩定性診斷的**每一層**都必須在部署頻率
原生執行。日線先驗在 1min 的唯一存活項是「度量打架時以聯合 AUC 為準」的決策規則本身。

### 5.3 統計量級不變式（第五次確認）

三個發現都不觸及經濟量級：最好的 h60 sess-MI +0.0225 nats ≈ 2% H(y)，語意仍是
activity/vol-clustering（sizing 素材）；signflip 全臂 0.00。RL NoGo 維持。rank1350
一致的 h60 MI 增量（+0.007）與 sess 協定增益同屬 sizing 軸素材，留給
exposure/sizing 重開脈絡。

### 5.4 主動放棄凍結測試

預登記條件是「新組合 train-internal 支配現任」才動 test；實際支配是邊際的（−0.0046
AUC / +0.0004 MI），且該 test 期已被前作消耗一次。**證據價值 < test-mining 風險**，
故 T004 不跑——本文所有結論皆為 Train 內部陳述，凍結級的部署證據留給未來真正需要
部署時（屆時為 test 第三次使用，須同 panel 對照並明示）。

### 5.5 限制

- prefill 對 MI floor 的 margin（+0.0023）僅 ~2× 復刻噪音；其資訊資格是「不損」而非「增益」。
- prefill 的 fillna(0) 於 raw 尺度賦值語意（body ratio=0「無實體」）合理，但其他 NaN-heavy
  特徵（若未來加入）需逐一檢視。
- 40 檔基底承襲倖存者快照；fill-order 機制理應池無關，但未在更大池驗證。
- HGB 單 seed；cell 間差異遠大於已知 seed 噪音，但未做 seed 帶。
- feature 層跨隔夜 rolling 的效應未直接測（時段均勻性給出低先驗，非直接否證）。

---

## 6. 結論

在 40 檔台股 1 分 K 上，我們把前作歸因的「tick 粒度漂移」精修為**可修復的 fill 順序
artifact**：先補洞再正規化即令主漂移特徵的 KL 崩塌 70 倍、全特徵集 AUC 落到砍特徵路線
的同一 frontier 點，且兩種干預是替代品不疊加。日線的 L3 排序在 1min 反轉，分佈穩定性
診斷全層不可跨頻率外推。bar-based horizon 在稀疏 1min 資料上 h≥60 應改用 per-session
標籤（44% 稀釋、MI +70~78%）。所有效應絕對量級 ~2% H(y)：**不改成本牆、不投 RL**；
凍結測試依預登記紀律主動放棄。穩定 101 集維持現行預設；若未來 processor 實作
`fill_before_normalize`，拒絕清單可退役。

**未來工作**：(1) h60 activity 成分（sess-MI +0.0225 與 rank h60 增量）接 sizing/
vol-targeting 軸；(2) `fill_before_normalize` 的 processor 級 flag-gated 實作（僅在
1min 工作重啟時）；(3) 殘餘 ~0.74 Shadow/Body 擴散 floor（對砍特徵+修 fill 並用免疫，
疑似 1min 不可達 floor）。

---

## 附錄

### A. 工具
- `tools/feature_diagnostics/dist_stable/l3_session_sweep.py`：
  `--stage l3`（NaN-preserving raw cache → 事後 L3 變換（精確復刻 `_normalize_one`/
  `_apply_clip`/skip-prefixes/normalize→fill 順序）→ variant×set 網格 + frontier 決策 +
  保真度檢查）；`--stage session`（四種 MI 讀出 + size-matched 時段分層）。
- flag：`data.diag_skip_tail_fill`（診斷專用，預設 False 零行為變化）。
- raw cache：`.diag_cache/tw1min_featfilter/*_v3_rawnf_hm.npz`（40 檔，~267s/檔可重建）。

### B. 關鍵設定
- 切分/標籤/MI/null 同前作附錄 B；MI h∈{1,5,60}；null 8 offsets（Train 內部校準）。
- L3 變體：zscore{30,100,270,1350}、rank{270,1350,5000}（rolling，min_periods=
  max(50,w//50)）、tanh100、zscore100_soft、prefill_zscore100；skip-prefixes 豁免不變。
- 決策：晚折 MI ≥ cacheref×full floor（+0.0446）中取最低 domain-AUC，ties → 少特徵。

### C. 可複現
三個 trial 的完整 JSON（`l3s_001_l3sweep.json`、`l3s_002_interaction.json`、
`l3s_003_session.json`）、報告（`reports/l3s_00{1..3}.md`）位於
`autoresearch/feature_diag/tw_1min_l3session/`；決策骨架見 `research_tree.md`，
終態見 `closure.md`（baseline.md §C-5 L-L3S01）。
