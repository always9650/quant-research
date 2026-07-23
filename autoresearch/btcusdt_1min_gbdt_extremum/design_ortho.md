# design_ortho.md — R-XT01 × R-TH01 正交化輪(2026-07-23,用戶指示執行選項 a)

**狀態:FROZEN(commit 即凍結;讀數 R1–R5 與 null 構造預註冊,
不可事後增刪)**

> 目的:裁決 R-XT01 是「新訊號」還是「R-TH01 的更好包裝」。
> **inner-val 面限定,test 零接觸**;本輪產出為**決策資訊**
> (正交/重疊的量化),不產生新的部署宣稱(任何部署升級需新鮮
> test,本輪不花)。零新選點自由度:兩組選擇皆用已凍結 literal
> (τ*_XT = results_s1_tau.tsv;τ*_TH = [0.700, 0.480, 0.620,
> 0.600]),子集合由兩者確定性導出。

## 1. 載體(全凍結)

- XT 側:R-XT01 三 cells(DEF2×240 主 / DEF2×30 / DEF1×240),
  s = p(min)−p(max),inner-train 重生 fit(12 fits,IC 錨 5e-5
  沿 s1t 協定);無 τ* 折排除並記錄。s_iv 流本輪落
  `preds/xt_*.npz`(不入 git,供未來零 fit 復用)。
- TH 側:第十一輪 npz `p_iv` 流,p_side ≥ τ*_TH_f、sgn ≠ 0,
  凍結工具鏈 coord 語意(x10.coord_streams)。
- 會計:叢集去重(連續選中 bar 段取首 bar)、h60 Close 出場、
  mk2 主 / tk10 雙報;per-fold med(輔 Q1/mean)→ 跨折 med
  (有資料折 <3 記錄不判);MIN_CLU=50 以下 NaN。
- null:vol-matched off-subset(容量/多空比/RV 十分位 matched,
  200 draws/折,seed 20260724 家族,附池退化警示)。

## 2. 讀數(預註冊)

- **R1 bar 重合**:|XT|、|TH|、Jaccard、P(XT|TH)、P(TH|XT)。
- **R2 叢集重合與方向一致**:XT 叢集含 ≥1 TH bar 之比例(反向
  亦報);交集 bar 上 sign(s)==sgn_dir 比例。
- **R3 子集合經濟**:{XT, TH, XT∩TH, XT\TH, TH\XT, XT∪TH} 各自
  重新叢集化後之 med net@mk2 h60 + vol-matched null;side 來源:
  XT 系子集 = sign(s)、TH\XT = sgn_dir、UNION = XT 選中處用
  sign(s) 否則 sgn_dir。**主判讀:XT\TH 的 med 是否 >0 且
  > 其 null p95**(=方向叢集外仍有可收割殘餘)。
- **R4 rank 正交化**:resid = rank_z(s) − β·rank_z(dir_score)
  (per fold OLS on ranks);取 |resid| top-n(n = XT 選中 bar 數,
  容量凍結、零調參),side = sign(resid),叢集化 → 同會計 + null。
  =「s 的非方向成分單獨是否有 edge」。
- **R5 容量對照**:p_side top-n(n 同上)叢集化 → 同會計
  (=等容量下 TH 純方向的 edge,供 R3/R4 比較基準)。

## 3. 紀律

零 test 接觸;fits 僅 12 重生(錨定);seed 凍結;TSV =
results_ortho_overlap.tsv / results_ortho_econ.tsv;工具 =
gbdt_extremum_probe.py --stage ortho;/worktree;commit 分層
design/code/results/docs。判讀寫入 reports/ortho 節與 closure
增補;不改 R-XT01 地位(記錄件不加冕不降級,除非 R3/R4 顯示
完全被 TH 吸收——屆時 closure 明文降級為「R-TH01 重包裝」)。
