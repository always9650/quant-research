# closure.md — btcusdt_1min_portfolio_div(組合層跨叢集分散量測,2026-07-24 結案)

**判定:GREY(預註冊 verdict 樹三分支之三)+ L-PD01 = 組合層
分散軸關閉。** design FROZEN f8b1f50;inner-val 主裁決 + test 單次
記名重加權(錨 12/12 全過);零 fit(iv)+ 4 fits(test XT 重生)。

## 1. 一句話

三載體(R-TH01 / R-XT01=DEF2×240 / R-DC01)既不是「同一訊號三份
拷貝」(ρ̄_comb +0.456、λ1 0.618,未達 0.7/0.8 拷貝線),也不是
可用的分散來源:等預算組合對成員平均的尾部增益 4/4 折正但**薄**
(dCVaR05_avg iv +0.09~+0.34、test +0.11~+0.58 bps/日),對**最佳
單載體**多數折為負;左尾跨載體共現 **3–5× 獨立期望、3/3 pairs 超
circular-shift null p95**——結構 = 「一個方向因子 + 各自 timing
殘差」,肥左尾是共同方向成分的系統性事件,**組合層分散不出去**
(ortho「edge 全由方向中介」+ L-TM01「尾=方向錯誤固有」的組合層
閉環)。

## 2. 讀數(inner-val 面;test 面括號雙報)

- **Q1 重合與相關**:bar Jaccard XT-DC 0.04–0.18/XT-TH 0.03–0.19
  /DC-TH 0.13–0.48(同 p_side 流巢套,單向 P=1.0 構造成立,smoke
  assert);持倉窗(±60bar)重合遠高於 bar 重合:TH 叢集 0.55–1.00
  落在 XT 叢集窗內;交集方向一致 0.84–1.00。日淨值 Pearson:
  DC-TH med +0.730、XT-DC +0.364、XT-TH +0.275;λ1/3 share
  0.592–0.770(med 0.618)= 單因子主導、未達拷貝線。週聚合同向
  (描述性,n≈11 週)。
- **Q2 等預算組合**:3-carrier dCVaR05_avg per-fold
  [+0.09,+0.09,+0.19,+0.34](test [+0.24,+0.14,+0.58,+0.11],comb
  +0.19)= 4/4 折正、量級 ~0.1–0.6 bps/日 vs 單載體 CVaR05
  −0.32~−3.20;**dCVaR05_best 多數折負**(iv 3-carrier
  [−0.30,+0.05,−0.33,+0.27];test comb −0.26)——組合尾部從未穩定
  優於最佳單載體。K_eff 僅 1.1–2.0(理想獨立=K);XT+DC 為最佳
  2-combo(iv dcvar_best [+0.02,+0.09,−0.07,+0.38];test comb
  −0.03 貼平)。med/mean 皆為成員插值,無自由午餐。
- **Q3 共尾**:worst-decile 日共現 obs/E_indep 全 12 (pair×fold)
  中 11 個 ≥2.5(med 3.2–4.4;XT-TH f2 為 0 唯一例外);
  7/12 超各自 null p95;pair 層(≥2 折 exceed)3/3 全 EXCEED。
  事件層 worst-5% 事件落對方 tail 日比率 0.10–0.67(DC-TH 最高)。

## 3. L-PD01(lesson)

1. **組合層分散軸關閉(此三載體)**:redundancy 結構=「方向單因子
   + timing 殘差」;分散增益存在但上限薄(≤~0.6bps/日 vs 平均,
   對最佳單載體無增益)——**跨載體分散不是肥左尾的解**;
2. **左尾共現是系統性的**:任何「多載體分散降尾」宣稱必先過
   共尾檢定(circular-shift null = 保留邊際與自相關、只破壞跨
   依賴的獨立假設標準 null);
3. **組合比較必雙基準**:vs 成員平均(拷貝情形期望)與 vs 最佳
   單載體(部署機會成本)——只報 vs 平均會把插值誤讀為增益;
4. 部署含義(記錄不立案):單載體部署單位維持 R-L201 優先序
   (R-DC01 > R-TH01 點);若要組合,XT+DC 是唯一尾部貼平最佳
   單載體的組合;TH 點與 DC 高冗餘(巢套)不宜並列部署。

## 4. 誠實邊界與事故記錄

- **test 消耗**:單次記名 = 已發表 entries 的組合重加權 + per-載體
  深化(C1 前例);錨 12/12(TH mean=net_clu literal、DC n/med=
  supp literal、XT IC 5e-5 + s1t n/med);Q1/Q3 未讀 test 面。
- **事故①(攔截,test 零消耗)**:test 首跑 DC 錨 assert 失敗——
  工具誤用 supp TSV 3 位小數 τ literal 而非全精度 `_tau_at_capacity`
  重導出值(差 7 叢集);中止於任何資料列寫入前(TSV 僅 header,
  已刪除記名);修正後並把 test 寫入改為「錨全過才建檔」。
- **事故②(smoke 攔截)**:wquant sanity 預期值誤設(cumsum 內插
  慣例中位=2.5 非 3.0),修正 assert,量測數學不受影響。
- 判準門檻(0.7/0.4/0.8/≥3 折/≤1 pair)為 design 預註冊值;
  GREY 是三分支之一,非事後改判。n≈80 日/折,co-tail 顆粒 8 tail
  日/載體;週聚合樣本過小僅描述。日聚合以進場日記帳(h60 跨日
  ~4% 事件,未分攤)。
- 圓移 null 破壞跨載體同日依賴,也破壞「同一 regime 事件」的
  經濟因果——它回答「共現是否超出獨立」,不回答「共現由誰驅動」
  (歸因屬方向因子,由 ortho/L-TM01 先驗支持)。

## 5. 檔案

design.md(f8b1f50)/ results_iv_{overlap,daily,port,cotail}.tsv /
results_test_port.tsv / closure.md;工具
`tools/feature_diagnostics/gbdt_portfolio_div_probe.py`
(smoke/iv/test;smoke 含 ortho literal 位元錨 + DC-TH 巢套封閉解
assert;test 單次性 + 錨前置)。commit 分層 design/code/results/docs。
