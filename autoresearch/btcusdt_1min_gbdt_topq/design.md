# design.md — BTCUSDT 1MIN top-q 經濟尾部軸(gbdt 監督 probe 系列第九輪)

**狀態:FROZEN(2026-07-20,用戶確認;q 網格、會計定義、GT-E/GT-T
條件式、選擇判準、換錨規則不可事後修改)**

> 本輪不動載體、不動標籤、不動 score_ic 的統計基礎。兩件事:
> **Phase 1** = 深尾 top-q battery 降層為選後常備讀數 + 預登記經濟 gate
> GT-E(maker 執行域)+ 錨點 proba 持久化;**Phase 2** = 首測「經濟判準
> 選擇」軸(inner net(top-5%@maker2) 取代 score_ic 做超參數選擇),junk
> 對稱協定為紅線。定位 = 經濟層讀數升級 + 選擇判準軸首測。

## 0. 目的與先驗預測

前情(2026-07-20 逐筆分解 session,第八輪 preds bit-identical 重生):
「統計活經濟死」細化為「**排序活、尾巴死**」——

- C00 h60 方向命中(有動時)54.6%,但贏均 +47.8 / 輸均 −52.8 bps
  (肥尾負偏)→ 每筆期望 +1.6bps ≪ 10bps taker 成本;
- top-|score| 閘門單調:pooled top1% hit 69.2% / gross +8.45 /
  net@taker10 −1.55;
- **逐折 top1%**:f0 +6.41 / **f1 −16.73(hit 72.2% 但瀑布肥尾)**/
  f2 +7.15 / f3 +2.01(net@taker10);
- >100bps 瀑布段模型反向 47.1%(gross −14.7);
- top1% 容量:~400 叢集/折(80 天)≈ 每天 5 次、中位長 2 分鐘;
- 既有 `econ_topq`(gbdt_3class_probe 凍結件)是同額度讀數
  (n_top = 自然 move 數 ≈ 80% bar),深尾 q ∈ {1,5}% battery 是新的。

**Phase 1 先驗**:中性偏悲觀。top1% 在 maker2 下 pooled 轉正(+8.45−2
= +6.45 gross−cost)但 f1 型肥尾折存在 → GT-E 條件①(per-fold Q1>0)
先驗大概率 fail;條件②(top5% med)勝率略高。兩種結局都有價值:
過 = maker 執行域可行性首次立案(僅立案不加冕);不過 = 「尾巴死」
獲逐折穩健性層面的正式量測,經濟 NoGo 敘事從「均值 ≪ 成本」升級為
「深尾 + maker 假設下仍不穩」。

**Phase 2 先驗**:低(交互軸家族三例 null:L-3C05 / L-KEMB-03 /
L-HP02;L-HP01 容量高原)。價值 = (1) 經濟判準能否看到 score_ic 盲區
的參數區域(首測);(2) tail-selection curse 的首刻度——L-HP02 的
junk curse 帶(inner +0.0045 / test +0.0020)只對 score_ic 校準,tail
統計量折間方差大、選擇噪音帶必然更寬,junk 帶本身就是本輪主要產出之一。
NoGo 亦是產出。

## 1. 載體與不變項(凍結沿用,零改動)

- **標籤**:3C y ∈ {−1,0,+1}、c=10bps、W0 自然分佈、h ∈ {30,60}
  (主 h60 / h30 transfer);score = p₊₁ − p₋₁;score_ic 逐字沿用
  gbdt_3class_probe 凍結件。統計主判準仍是 score_ic(Phase 2 只改
  「選擇」判準,不改統計 gate 家族的定義)。
- **fold 幾何**:v3 HEAD_DROP=5000 / DEV_END=2292228;v5 HEAD_DROP=3660
  / DEV_END=2290888 / row offset 1340 + 載入日曆 assert;TRAIN=460000 /
  PURGE=1440 / TEST=115000 / STRIDE=570262 / 4 折;inner 切割
  343,560 / 1440 / 115,000(尾段);frozen test 2022+ 零接觸。
- **C00** = 凍結 HGB_KW(depth4 / iter400 / lr0.03 / l2=5 / min_leaf40;
  sklearn `max_leaf_nodes` 預設 31、depth=4 實綁 16 葉,陷阱已知)。
- **載體**:v3-94(`Datas/BTCUSDT_1min_v3.npy`)、v5-139
  (`Datas/BTCUSDT_1min_v5.npy`,2026-07-15 vintage,勿重建)、junk-139
  (`g3.load_dev("junk")` 逐位可重現)。
- **工具紀律**:新檔 `tools/feature_diagnostics/gbdt_topq_probe.py` +
  `gbdt_topq_gate.py`;import 復用三凍結工具(gbdt_3class_probe /
  gbdt_hgbparam_probe / gbdt_hgbparam_v5_probe)**零改動**。
  「flag-gated `--topq-metrics`」語意 = 新 probe 預設路徑(不帶 flag)
  只做重生 + bit-identical assert,輸出與第七/八輪 TSV 逐位重合;帶
  flag 才附加 battery 欄位。tools/ 在 gitignore 須 `git add -f`。

## 2. top-q battery 會計定義(凍結;Phase 1/2 共用)

**【裁決點 A】q 網格 = {1%, 5%, 20%},預登記不再掃描。**

**【裁決點 B】門檻來源(部署誠實形)**:τ_q = |score| 的 (1−q) 分位數,
取自**該折 full-TRAIN 模型對自身 TRAIN 視窗尾段 115,000 bar**(=inner-val
同一段)的 score 流。禁用 test 分位數。理由:部署時可得(trailing
window),不含任何 test 資訊;該段屬訓練樣本 → in-sample 偏置只影響
門檻鬆緊、不注入標籤資訊,方向為保守(in-sample |score| 偏大 → 門檻
偏高 → 入選數 ≤ 名目 q)。smoke 對 C00 h60 f0 量測 train-分位 vs
test-分位兩版差異(門檻值、n 入選、net),作為校準讀數入報告。

**per-fold battery 讀數(每 (pv, config, h, fold, q) 一列)**:

- 選集 S_q = {test bar t : |score_t| ≥ τ_q};n = |S_q|;
- `hit` = mean(sign(score_t) = sign(r_t)),限 sign(r_t) ≠ 0 的 bar
  (move-only);輔助欄 `hit_c` 同式但限 |r_t| ≥ c=10bps;
- `gross` = mean(sign(score_t) · r_t) × 1e4(bps/筆,fixed-h 出場,
  與 econ_argmax 同式);
- `net@taker10` = gross − 10;`net@maker2` = gross − 2(RT 成本,
  見裁決點 C);
- `clusters` / `clu_med_len`:S_q 內連續 test bar 的最大 run 為一叢集,
  記叢集數與中位長(分鐘);
- `net_clu@maker2`(E2 式叢集去重會計):每叢集只取**首 bar** 一筆
  交易(sign(score) 方向、r_h 出場、maker2 成本),net = mean − 2;
  n_clu < 50 → NaN(MIN_TRADES 慣例沿用)。

**【裁決點 C】maker 成本 = 2bps round-trip(預設)**。對應 Binance
USDT-M maker ~1bps/側(VIP/BNB 折扣位階);標準 VIP0 maker 2bps/側
→ 4bps RT 作為敏感度欄同報(`net@maker4`,僅記錄不進 gate)。可覆寫。

## 3. Phase 1:判準不動,top-q battery 降層(先做,獨立成立)

### 3.1 fits 面(最小化)

| 件 | fits | 說明 |
|---|---|---|
| v5 側 16 cells 重生 | 16 full | C00 + S36 × 4 折 × h{30,60},對第八輪 `results_test.tsv` 逐位 assert(§7 錨) |
| v3 側 C00 重生 | 8 full | 4 折 × h{30,60},對第七輪 `results_test.tsv` 逐位 assert |
| 配對 null 翼 | 40 capped | label-roll 20 offsets × {v3_C00, v5_C00},fold 0,cap 120k(§3.3) |

重生 fit 同時輸出 proba 流與 TRAIN 尾段 score 流(門檻用),battery
本身是零 fit 的 numpy 後處理。S36 cells 只出 battery 讀數(記錄件,
session 已知逐筆比 C00 更差),不進 GT-E。

### 3.2 proba 持久化(NoGo 慣例修訂)

test stage 對**錨點 config** 每 cell 存 npz 入 repo:
`preds/{pv}_{config}_h{h}_f{k}.npz`,內含 `p`(n_test × 3, float32,
class 順序 [−1,0,+1])、`r`(r_h, float32)、`tau`(q 網格門檻值)、
`meta`(fold 幾何 + config literal)。~1.4MB/cell。

**錨點限定 = {v3_C00, v5_C00} × h{30,60} × 4 折(16 npz)**;S36 與
Phase 2 winner 非錨不入(GO 時 winner 升格為錨隨 closure 補入)。
慣例修訂明文:自本輪起 NoGo closure 亦保留錨點 proba,解掉「改會計
要重跑」。第八輪 `preds/score_*.npy` 保留不動(score-only 舊格式)。

### 3.3 GT-E 預登記 gate(maker 執行域可行性;評估 cell = v3_C00 與
v5_C00,h60,c=10;逐載體判定)

1. **top-1%@maker2**:per-fold net 的 Q1 > 0(4 折 25 分位,f1 型
   肥尾折直接壓在這條上);
2. **top-5%@maker2**:4 折 median > 0;
3. **配對 label-roll null**:20 offsets(offset 集與遮罩聯動慣例沿用)
   × 該載體 C00 kwargs,fold 0,cap 120k;統計量 = fold-0
   top-5%@maker2 net;real(fold-0,full-TRAIN)> null p95。tail 統計
   量帶較寬 + cap 120k 加寬 = 雙重保守,接受;
4. **E2 式叢集去重會計**:top-1% `net_clu@maker2` 4 折 median > 0。

**四條全過(任一載體)= 「maker 執行域可行性」立案——僅立案,不
加冕、不觸發 RL/sizing 重開;哪個載體過記錄之。任一條不過 = 記錄件,
「尾巴死」升級為逐折穩健性量測。** f1 為指定觀察 cell:報告須單列
f1 的 battery 全欄與其瀑布段(>100bps)分解,無論 gate 結果。

### 3.4 Phase 1 完成即 commit(results + report),Phase 2 開跑不回改
Phase 1 數字。

## 4. Phase 2:top-n% 經濟性當選擇判準重做探索

### 4.1 紅線(先行,非可選)

**junk-139 完整對稱選擇協定在新判準下重跑**(Stage A 37 configs +
Stage B top-8,與 v5 臂完全對稱)。junk tuned-gain(inner 與 test 的
[junk_tuned − junk_C00] tail 讀數)= 零資訊 +45 維下新判準能製造的
表面增益 = GO 的直接經驗 null;同時產出 tail-selection curse 首刻度
(對照 L-HP02 score_ic 帶 inner +0.0045 / test +0.0020)。

### 4.2 選擇判準(預登記 literal)

- **選擇統計量 = inner net(top-5%@maker2) 的 4 折 median**(門檻取
  inner-train 尾段 115k 的 |score| 分位數,幾何鏡像 §2 裁決點 B——
  inner 模型的「TRAIN 視窗」= inner-train 343,560,門檻段 = 其尾段
  115,000;smoke 加 assert)。
- **top-1% 禁用於選擇**(f1 級折間方差,只當讀數);tie-break(净值
  完全同值)→ inner score_ic 高者。
- 兩段式沿用第七/八輪模板:Stage A = C00 + H01–H30 + S31–S36(37
  configs)fit fold-0 inner,rank by inner net(top-5%@maker2) → top-8
  晉級;Stage B = top-8 fit fold 1–3 inner → **winner = argmax
  median(4 折 inner net(top-5%@maker2))**。
- 退化情形:top-8 無一 inner Δmed > 0(對 C00)→ 該臂 K-R 在 train
  側成立;inner 第一名仍上 test 留記錄。
- fold-0 MTF 死區 caveat 沿用第八輪 §3(Stage B 報表記 fold-0 vs
  fold 1–3 排序穩定性;winner 更替僅由 fold-0 驅動須標註)。

### 4.3 搜索面(0 新採樣)

- **H01–H30**(seed 42)+ **S31–S36**(seed 43)同清單**原文沿用**;
  literal 與採樣器復現 assert 引用第七輪 design §2 與第八輪 design
  §2 表(S31–S36 全精度 literal 存於 gbdt_hgbparam_v5_probe,import
  引用)。與七/八輪逐 config 可比(同 config 的 score_ic 排序 vs
  tail 排序的 Spearman 入報告 = 「經濟判準看到 score_ic 盲區」的
  直接讀數)。
- **載體 = v5-139**(Stage A/B/test 全在 v5 上;junk 臂同幾何)。
  v3 側 0 新 fits:v3_C00 tail 讀數由 Phase 1 §3.1 已重生的 8 cells
  直接引用比較。
- posctrl:strict 模板(tied-column retry 內建)以 v5 臂晉級 top-8
  中最重 config kwargs 跑一次(fold 0)。

### 4.4 GT-T 預登記 gate(四條件全過才 GO;鏡像 GT-V2)

主讀數 = h60 test top-5%@maker2 net(門檻部署誠實形):

1. **winner test net(top5%@maker2) 4 折 med > v5_C00 同讀數**,且
   tuned-gain([v5_tuned − v5_C00] med)> junk 對稱協定同讀數帶
   ([junk_tuned − junk_C00] med);
2. **per-fold Δ(winner − v5_C00)的 Q1 > 0**(跨折一致);
3. **taker10 情境同號**:條件 1 的 Δmed 在 net@taker10 會計下同號
   (> 0)——不得只在 maker 假設下成立;
4. **h30 transfer 不反向**:h30 Δmed(net top5%@maker2)≥ 0。

### 4.5 判定樹

| 結果 | 判定 | 語意 |
|---|---|---|
| GT-E fail + GT-T fail | **NoGo(L-TQ01)** | 「排序活尾巴死」獲 maker 假設 + 逐折穩健性量測背書;經濟判準選擇軸首測 null;tail-selection curse 帶(junk)入 baseline 為未來預設門檻;錨不換,監督端排序基準維持 v3-94 + C00 + score_ic |
| GT-E pass + GT-T fail | **記錄件 + NoGo(選擇軸)** | maker 執行域可行性立案(C00 錨已足夠、調參不加值);後續容量/滑價/佇列風險為獨立立案前提,不自動投 RL/sizing |
| GT-E fail + GT-T pass | **GO-minor(帶條件)** | 經濟判準找到 score_ic 盲區參數區域,但錨點本身 maker 域不成立 → 僅登記 winner kwargs 為 `HGB_KW_TQ`(不切換錨);下一步為 winner cell 的 GT-E 複測(另案) |
| GT-E pass + GT-T pass | **GO** | maker 執行域 + 選擇判準雙立案;新錨具名 `HGB_KW_TQ` 入 closure;仍不加冕不投 RL——容量(每天 ~5 叢集 × 2min)與滑價/佇列為明文未解前提 |

- **明文**:任何分支不自動重開 RL / sizing / 已關 11 軸;GT-E pass
  只是「maker 假設下深尾統計不死」,距可交易還隔容量、滑價、maker
  成交率三層,均不在本輪範圍。
- closure 必含:tail-selection curse 帶數字(junk inner/test)對
  L-HP02 score_ic 帶的並列表 + score_ic 排序 vs tail 排序 Spearman。

## 5. null、自檢與 bit-identical 錨(凍結)

- **bit-identical 錨(L-3C05 模式,四組)**:
  1. v5 C00 test 16 cells 對第八輪 TSV(h30: 0.13400/0.14358/0.12233/
     0.04723;h60: 0.12425/0.12589/0.10010/0.03982)+ S36(h30:
     0.12918/0.12404/0.11222/0.04507;h60: 0.13479/0.13441/0.09097/
     0.02068)逐位重合;
  2. v3 C00 test 8 cells 對第七輪 TSV(h60: 0.14627/0.13528/0.08888/
     0.04598;h30: 0.14321/0.14452/0.10930/0.05592)逐位重合;
  3. junk 重生成 fold 0 對第三輪 TSV(h30 f0: 0.14117;h60 f0:
     0.14488)逐位重合;
  4. 採樣器雙復現 assert(seed 42 → H01–H30;seed 43 → S31–S36,
     import 第八輪 literal)。
- **smoke 清單(全過才放行主程)**:(1) 上列四錨;(2) v5 載入日曆
  assert + 雙 pv inner 邊界日曆 assert;(3) 裁決點 B 校準讀數
  (train-分位 vs test-分位,C00 h60 f0);(4) 新 probe 預設路徑
  (無 `--topq-metrics`)輸出與凍結 TSV 逐位重合;(5) 50k dry-run
  成本校準(投影偏差 >2× 回報重估);(6) posctrl 雙讀數自檢;
  (7) battery 純函式單元自檢(手造 score/r 玩具例,hit/gross/叢集
  數逐位核對)。
- **null 遮罩聯動**:label-roll 時 c-mask 與 W0 抽樣隨 label 同 roll
  (慣例沿用);Phase 2 絕對量宣稱引 Phase 1 null 帶,選擇增益宣稱
  引 junk 帶,不另跑 Δ-null(預登記)。

## 6. 預算(基準 = 第七輪實測 C00 test 31s @94 欄,v5 ≈ 1.5×;
battery/後處理為零 fit numpy)

| 項 | fits | 投影 |
|---|---|---|
| Phase 1:v5 重生 16 + v3 重生 8 | 24 full | ~18min |
| Phase 1:null 翼 20 × 2(cap 120k) | 40 capped | ~30min |
| Phase 2:v5 Stage A 37 + Stage B 27 | 64 inner | ~40min |
| Phase 2:junk Stage A + B | 64 inner | ~40min |
| Phase 2:v5 winner test 8 + junk winner test 8 + junk C00 錨 | ~17 full | ~15min |
| posctrl | 2 | 即時 |

**全程投影 ~2.5h**(Phase 1 獨立 ~50min);單程序 sequential;
npy 不走 SQL。

## 7. 執行紀律與輸出

- 執行順序:design FROZEN commit → /worktree 實作 + smoke → merge →
  Phase 1(重生 + battery + null + GT-E 裁決 + commit)→ Phase 2
  (junk 紅線 → v5 Stage A/B → 雙臂 test → GT-T)→ gate → report →
  closure → baseline.md §C/§D / research_tree / memory 同步。
- commit 分層:design / code / results(Phase 1 與 Phase 2 各自)/
  report / docs。
- 輸出:`autoresearch/btcusdt_1min_gbdt_topq/{design.md,
  results_topq.tsv, results_p2_inner.tsv, results_p2_test.tsv,
  results_null.tsv, preds/(16 npz,錨點限定), reports/, closure.md,
  research_tree.md}`。TSV 欄位:battery 讀數以 (pv, config, horizon,
  fold, q) 為鍵,附 §2 全欄。

## 8. 裁決點彙總(待用戶確認,預設可覆寫)

| # | 裁決點 | 預設 |
|---|---|---|
| A | q 網格 | {1%, 5%, 20%} 預登記,不掃描 |
| B | 門檻來源 | full-TRAIN 模型對 TRAIN 尾段 115k 的 \|score\| 分位(部署誠實形);smoke 量兩版差異 |
| C | maker 成本 | 2bps RT 進 gate;4bps RT 敏感度欄同報不進 gate |
| D | GT-E 條件式 | §3.3 四條(①top1% Q1>0 ②top5% med>0 ③fold-0 tail null p95 ④叢集去重 med>0) |
| E | Phase 2 選擇判準 | inner net(top-5%@maker2) 4 折 median;top-1% 禁用於選擇 |
| F | GT-T 條件式 | §4.4 四條(含 taker10 同號、junk 帶) |
| G | proba 錨點 | {v3_C00, v5_C00} × h{30,60} × 4 折 = 16 npz 入 repo;非錨不入 |
| H | hit 定義 | move-only = sign(r_h)≠0;\|r\|≥c 版為輔助欄 |
| I | 叢集/去重 | 連續 bar 最大 run;去重 = 每叢集首 bar 單筆 |
