# design.md — BTCUSDT 1MIN HGB 超參數 × v5 特徵集交互軸(gbdt 監督 probe 系列第八輪)

**狀態:FROZEN(2026-07-18,用戶確認;搜索空間、S31–S36 清單、選擇協定、
gate、判定樹、換錨規則不可事後修改)**

> 本輪唯一修改軸 = 在 v5-139 載體上重做 HGB 超參數選擇,以 2×2 交互形態消費:
> {v3-94, v5-139} × {凍結點 C00, per-pv tuned winner}。標籤、fold 幾何、
> 其餘全部凍結沿用。定位 = **交互項保險絲**:檢驗 L-3C03(v5 不破 v3,
> 單一超參數點判定)對超參數的穩健性。

## 0. 目的與先驗預測

前七輪已各自關閉兩軸:L-HP01(容量軸,第七輪:v3 上凍結點位於平坦高原頂部、
容量方向單調有害、winner H22 inner Δ+0.0063 → test 翻負)與 L-3C03
(表徵軸,第三輪:v5-139 per-fold Δ 全負或劣於 45 維 junk 臂)。本輪唯一
未測 cell = 兩軸交互:**v5 的失敗是否部分因為凍結點(為 94 欄調的隱性
工作點)對 139 欄欠正則/欠容量配置?**

**先驗(強烈偏悲觀,要被證偽的)**:交互項紀錄全滅——L-3C05(class_weight
× 特徵集 null 到負)、L-3C03 本身(v5 交互 null 四次)、L-KEMB-03(高維
假象);v3 上高原+懸崖幾何沒有理由在 +45 欄後翻轉;若 v5 需更強正則抵抗
稀釋,合理預期也只是把 v5 拉回 v3 水位而非超越。預測:v5 winner inner 贏、
test 對 v3 C00 的配對 Δ 仍 ≤ 0 或落 junk-tuned / Δ-null 帶內。

兩種結局都有資訊價值:GO → L-3C03 重標定(v5 軸帶條件重開,範圍見 §6);
NoGo → L-3C03 獲「超參數不變性」背書,v5 表徵軸雙重終局,交互軸家族再添
一例(L-HP02)。

## 1. 載體與不變項(凍結)

- **主載體 = 3C 進場標籤**:y ∈ {−1,0,+1}、c=10bps、W0 自然分佈、
  h ∈ {30,60}、調參目標 h60 / h30 transfer 檢查。標籤定義、c-mask、
  score = Σp_k·m_k、score_ic 逐字沿用 gbdt_3class_probe 凍結件。
- **三個特徵臂**(v3 側零 fit,全引 TSV):
  - `v3-94`:C00 與 tuned(= 第七輪 winner H22)test 數字直接引用
    `../btcusdt_1min_gbdt_hgbparam/results_test.tsv`(0 fits)。
  - `v5-139`:`Datas/BTCUSDT_1min_v5.npy`(2026-07-15 vintage,**勿重建**),
    `g3.load_dev("v5")` 含日曆 assert。
  - `junk-139`:v3 94 真欄 + 45 roll/shuffle 假欄(`default_rng(42)`,
    `g3.load_dev("junk")` 逐位可重現)。
- fold 幾何逐字沿用:v3 HEAD_DROP=5000 / DEV_END=2292228;v5/junk 幾何
  = v5 HEAD_DROP=3660 / DEV_END=2290888 / row offset 1340 + 載入日曆
  assert(junk 建於 v3 cache 上,幾何同 v3);TRAIN=460000 / PURGE=1440 /
  TEST=115000 / STRIDE=570262 / 4 折;frozen test 2022+ 零接觸。
- **qdiag 翼(記錄件載體)**:tte_reg τ₊/W60 quantile 對(q25/q75)
  標籤與 c-過濾遮罩聯動逐字沿用 gbdt_tte_reg_probe 凍結件,**首次跑在
  v5 X 上**(全 saga 未測 cell);不對 τ 通道獨立調參,v5-winner kwargs
  移植。

## 2. 搜索空間(凍結)

**同清單 + 特化補充臂(用戶裁決 2026-07-18)**:

- **H01–H30**:第七輪凍結清單**原文沿用**(literal 與採樣器復現 assert
  引用 `../btcusdt_1min_gbdt_hgbparam/design.md` §2;seed 42,不重抽)。
  per-config 交互配對(描述性散點)限定在此 30 點共享子集。
- **S31–S36(v5 特化補充臂)**:高 l2 × 低葉數 × 高 min_leaf 象限加密
  (「v5 需更強正則抵抗維度稀釋」假說的目標區),l2 上界延伸至 200
  (主清單上界 50 之外)。採樣器:`np.random.RandomState(43)`,抽樣順序
  鏡像第七輪 `sample_configs()`;軸分佈:`max_depth` ∈ {3,4} 均勻;
  `max_leaf_nodes` = round(2^U(3, log2 24))(8–24);`max_iter` =
  round(2^U(log2 100, log2 1600));`lr` = 2^U(log2 0.01, log2 0.3);
  `l2` = 2^U(log2 20, log2 200);`min_samples_leaf` =
  round(2^U(log2 100, log2 800));cost guard 8× reject-resample 同式。
  smoke 必含 seed 43 復現 assert(→ 下表 bit-identical;fits 一律讀
  literal,全精度存於 probe)。

**凍結清單 S31–S36(顯示 4 位小數,probe literal 全精度)**:

| id | depth | leaf_nodes | max_iter | lr | l2 | min_leaf | cost_mult |
|----|-------|-----------|----------|----|----|----------|-----------|
| S31 | 3 | 14 | 133 | 0.0166 | 29.728 | 540 | 0.17 |
| S32 | 3 | 17 | 448 | 0.0110 | 108.337 | 227 | 0.56 |
| S33 | 4 | 8 | 366 | 0.2572 | 71.913 | 386 | 0.46 |
| S34 | 3 | 11 | 124 | 0.1760 | 141.244 | 754 | 0.15 |
| S35 | 3 | 21 | 466 | 0.0430 | 27.588 | 161 | 0.58 |
| S36 | 3 | 11 | 207 | 0.0102 | 69.861 | 269 | 0.26 |

- 固定非軸:`max_bins=255`、`early_stopping=False`、`random_state=42`。
- C00 = 凍結 HGB_KW 原文(sklearn `max_leaf_nodes` 預設 31、depth=4 實綁
  16 葉,陷阱已知),不佔額。
- 多重比較面註記:Stage A 從 37 config(C00+30+6)選 top-8,選擇 curse
  略大於第七輪的 31——test 側仍單一預登記 winner + 配對 Δ-null,協定
  已覆蓋;補充臂使 v5/junk 與 v3 側(30 點)搜索面不對稱,故 **GT-V1
  交互項與 per-config 配對散點以 H01–H30 子集為準**,S 臂僅參與 v5/junk
  的 winner 選擇與描述性讀數。

## 3. 選擇協定(凍結;第七輪模板,對 v5 與 junk 兩臂各跑一次、完全對稱)

**嚴格 train 側 inner-validation 選擇;test 側只驗預登記比較。**

- inner 切割(每折 TRAIN 460000 內):inner-train 343,560 / PURGE 1440 /
  inner-val 115,000(尾段;v5 row offset 1340 下折邊界日曆自動對齊,
  smoke 加雙 pv inner-val 起點日曆 assert)。
- 兩段式(對 {v5, junk} 各自獨立執行):
  - Stage A:C00 + H01–H30 + S31–S36(37 config)fit fold 0 inner,
    rank by inner-val score_ic(h60)→ top-8 晉級(C00 自動全折)。
  - Stage B:top-8 fit fold 1–3 inner → **per-pv 全域 winner = argmax
    median(4 折 inner score_ic)**。
- **junk 臂走完整對稱協定的理由(預登記)**:本輪被檢驗對象是選擇過程
  本身——139 維下 inner-val 選擇有更多自由度收割噪音;junk-tuned 增益
  = 選擇協定在零資訊 +45 維下能製造的表面增益,是 GO 第四條件的直接
  經驗 null。只跑 v5-winner kwargs 測不到選擇端 curse 的維度放大。
- null-of-max 不適用論證、退化情形(top-8 無 inner Δmed>0 → 該臂 K-R
  已在 train 側成立,inner 第一名仍上 test 留記錄)、inner→test 收縮量
  入報表:逐字沿用第七輪 §3。
- **fold 0 MTF 死區 caveat(承第三輪 §3,預登記)**:v5 的 MTF 1D 欄在
  fold 0 train 前 ~1/3 為填充零 → Stage A(fold 0)排序系統性低估吃
  MTF 的 config。幾何不動(選擇折與第七輪 v3 側對稱優先);Stage B 報表
  記錄 top-8 的 fold 0 vs fold 1–3 排序穩定性;若 winner 更替僅由
  fold 0 驅動,報告須標註並以 fold 1–3 一致性為主要敘事。

## 4. 讀數、null、posctrl 與自檢(凍結)

- **配對 Δ-null(gate null,對齊 GT-V2 的實際比較對象)**:label-roll
  × 20(offset 集與遮罩聯動慣例沿用),fold 0,樣本 cap 120k,h60;
  每 offset 兩 fit:**(v5 X, v5-winner kwargs)** 與 **(v3 X, C00 kwargs)**
  (跨特徵集配對),Δ = 前 − 後,帶 = Δ 分佈 p95(p5 同報)。cap 120k
  null 方差偏寬 → 保守方向,接受。
- **bit-identical 自檢(三錨,L-3C05 模式)**:
  1. v5 C00 test(c10 h{30,60} × 4 折,8 fits,兼作 GT-V1/junk 條件的
     v5_C00 數字)對第三輪 `../btcusdt_1min_gbdt_3class_v5/results.tsv`
     V5 行逐位重合(h30: 0.13400/0.14358/0.12233/0.04723;
     h60: 0.12425/0.12589/0.10010/0.03982);
  2. junk 重生成 fold 0 test h{30,60} 2 fits 對同 TSV JUNK 行重合
     (h30 f0: 0.14117;h60 f0: 0.14488);junk C00 其餘折引 TSV(0 fit,
     h60: 0.13406/0.08812/0.04528;h30: 0.14179/0.11139/0.05556);
  3. v3 側引用數字對第七輪 results_test.tsv literal 核對(純讀檔 assert,
     0 fit):C00 h60 0.14627/0.13528/0.08888/0.04598、h30 0.14321/
     0.14452/0.10930/0.05592;H22 h60 0.14197/0.13525/0.09194/0.04159、
     h30 0.13626/0.13478/0.11099/0.05471。
- **posctrl**:strict 模板(隨機特徵 + 洩漏列;tied-column retry 已內建)
  以 v5 臂 top-8 中最重 config 的 kwargs 跑一次(v5 X, fold 0)。
- qdiag 翼:v5-winner kwargs × τ₊/W60 q{25,75} × fold{0,1}(4 fits)
  + C00(v5 X)fold 0 q 對(2 fits,同載體參照);跨載體參照引第六/七輪
  v3 錨 0.9528(讀數,非 assert)。
- E2 不進 gate;test 階段持久化 winner/C00 pred 流,GO-major 觸發時
  numpy 後處理補跑(零額外 fit)。

## 5. 預登記 gate(凍結)

- **GT-V2(主 gate,冠軍對冠軍 = L-3C03 重標定的必要條件;四條件全過
  才 GO)**。v3 冠軍取 C00(第七輪已證 v3_tuned ≈ C00 且 test 翻負):
  1. h60:配對 Δmed(v5_tuned − v3_C00,同折 4 test 折)> Δ-null p95
     且 > 0
  2. h60:per-fold Δ 的 Q1 > 0(跨折一致)
  3. h30:Δmed ≥ 0(transfer 一致性)
  4. **選擇端 artifact 排除(K1 承繼)**:h60 test
     [v5_tuned − v5_C00] med > [junk_tuned − junk_C00] med
- **GT-V1(交互項,預登記機制記錄件,非 gate)**:per-fold
  I_k = [sic(v5, winner_v5) − sic(v5, C00)] − [sic(v3, H22) − sic(v3, C00)],
  h60 median(v3 側括號 = 第七輪 test literal:med −0.00217)。
  GT-V1 > 0 而 GT-V2 fail = 「工作點錯配存在但天花板仍在 v3 之下」——
  機制註腳,不重開任何軸。NoGo 時 GT-V1 ≤ 0 即工作點錯配假說的直接否證。
- **GT-Q(qdiag 記錄件,沿 GT-H2 閾值)**:v5-winner 於 v5 X 的 τ₊/W60
  fold 0 IQR ratio p50 < 0.90 且 fold 1 < 0.95 → 「tte 復活條件觸碰」
  記錄件(L-TT03 第四次檢驗),不自動重開 tte(經濟條件 <1bp/RT 仍在)。

## 6. 判定樹與 L 系列語意(凍結)

| 結果 | 判定 | 語意 |
|---|---|---|
| GT-V2 任一條件 fail | **NoGo** | L-HP02:v5 表徵軸雙重終局(L-3C03 獲超參數不變性背書);交互軸家族(L-3C05/L-KEMB-03 系)第三例 null;排序基準維持 v3-94 + C00;錨不換 |
| GT-V2 fail 但 GT-V1 > 0(超出 fold IQR) | **NoGo + 註記** | 同上 + closure 明文「v5 C00 校準次優但天花板不變」;不改變任何軸狀態 |
| GT-V2 pass 且兩 h 相對增益 < +20%(Δmed/v3_C00_med;h30 0.1263 / h60 0.1121) | **GO-minor** | v5 軸帶條件重開(窄):baseline.md 加註;監督端排序基準**不換**;新錨具名 `HGB_KW_V5` 入 closure,下一 campaign 過渡期雙跑(§7) |
| GT-V2 pass 且兩 h 相對增益 ≥ +20% | **GO-major** | L-3C03 明文重標定;排序基準換 v5-139 + `HGB_KW_V5`;補跑 E2(numpy 後處理);第三輪 K1 判定標註「工作點條件下推翻」 |
| GT-Q 單獨過 | 記錄件 | 復活條件觸碰;重開另案、仍需經濟條件 |

- **經濟層預登記算術翻譯(GO 分支專用,逐字沿第七輪 §6)**:投影 gross
  ≈ 1bp × (IC_winner/IC_v3C00);< 10bps 成本 → 前輪經濟 NoGo 明文
  「免疫於本輪」;≥ 10bps(需 IC ~10×,先驗極低)才觸發經濟結論重審。
- 明文:任何分支下「單源 OHLCV 各已關軸」判定不因本輪自動重開;GO 只
  重標定統計層數字與監督端工具鏈,重開 RL/其他軸需獨立立案。
- NoGo 時 closure 須引:v5/junk 兩臂各自的 inner→test 收縮量 + GT-V1
  數字,作為「交互 null」的機制證據。

## 7. 換錨規則(凍結,預先寫死)

- **GO(minor/major)**:新錨 `HGB_KW_V5`(winner kwargs 原文入 closure);
  minor 只登記不切換(排序基準維持 v3),major 切換排序基準並於下一
  campaign 過渡期雙跑(v3+C00 與 v5+HGB_KW_V5),之後舊錨退役;歷史 TSV
  一律不重跑,baseline.md 歷史數字加「舊錨」註記。
- **NoGo → 錨不變**,L-3C03 獲「超參數不變性」明文背書(L-HP02),
  後續引用 v5 對比結論時可註「已通過交互軸檢驗」。

## 8. 預算(凍結;基準 = 第七輪實測:C00 inner 24s / test 31s @ 94 欄,
輕配置 7–9s;v5/junk ≈ 1.5×)

| 項 | fits | 投影 |
|---|---|---|
| v5 Stage A:37 × fold 0 inner | 37 inner | ~0.5h |
| v5 Stage B:top-8 + C00 × fold 1–3 inner | 27 inner | ~0.4h |
| v5 test:winner × 4 折 × h{30,60} + C00 × 8(兼錨 1) | 16 full | ~0.25h |
| junk Stage A + Stage B | 64 inner | ~0.9h |
| junk test:winner × 8 + 錨 2(C00 f0 h{30,60}) | 10 full | ~0.2h |
| 配對 Δ-null:20 × 2(cap 120k) | 40 capped | ~0.5h |
| qdiag 翼:winner 4 + C00(v5)2 | 6 full | ~0.2h |
| posctrl(v5 最重晉級 config,strict) | 2 | 即時 |

**全程投影 ~3–3.5h**;50k dry-run 校準(最重 S/H config @ v5 X)照舊,
投影偏差 >2× 即回報重估;單程序 sequential。

## 9. 執行紀律、smoke 與輸出(凍結)

- **smoke 先行(全過才放行主程)**:(1) 採樣器雙復現 assert(seed 42 →
  H01–H30 對第七輪 literal;seed 43 → S31–S36 對 §2 表);(2) v5 載入
  日曆 assert(第三輪凍結件)+ 雙 pv inner 邊界日曆 assert;(3) v5 C00
  fold 0 test 對第三輪 TSV 逐位重合;(4) junk 重生成 fold 0 對 TSV 逐位
  重合;(5) v3 側引用數字讀檔 assert(§4 錨 3);(6) 50k dry-run 成本
  校準;(7) posctrl 雙讀數自檢。
- 工具:**新檔** `tools/feature_diagnostics/gbdt_hgbparam_v5_probe.py` +
  `gbdt_hgbparam_v5_gate.py`(import 復用 gbdt_hgbparam_probe 凍結件:
  inner 切割 / cost model / 選擇邏輯 / CONFIGS literal;gbdt_3class_probe
  凍結件:load_dev v5/junk / fold 幾何 / 3C 標籤 / score_ic / null /
  posctrl / E2 引擎;gbdt_tte_reg_probe:τ 標籤 / qdiag;**舊工具零改動**;
  tools/ 在 gitignore 須 `git add -f`)。
- 執行順序:design FROZEN commit → /worktree 實作 + smoke → merge →
  v5 Stage A/B → junk Stage A/B → 雙臂 test + Δ-null + qdiag 翼 → gate →
  report → closure(L-HP02)→ baseline.md / research_tree / memory 同步。
- npy 不走 SQL;引用數字先查 TSV;commit 分層 design / code / results /
  report。
- 輸出:`autoresearch/btcusdt_1min_gbdt_hgbparam_v5/{design.md,
  results_inner.tsv, results_test.tsv, results_null.tsv,
  results_qdiag.tsv, reports/, closure.md}`(inner/test TSV 加 `pv` 欄
  區分 v5/junk)。
