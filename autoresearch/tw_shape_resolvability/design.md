## TWD-DAT-006 設計（凍結）：L-TSM06 形狀子句「mom60 近單調階梯」的可解析度重測

- 假說卡：HH-946（HypothesisLead 產卡 HH-913；來源 TWD-DAT-005 D2 後續，HH-911 Approve）
- 批准：使用者改派 RLHF_Quant（＝批准）；實作 HH-946，RLHF_Quant，host-mac-a；stage：confirmatory（凍結預測＋kill 條件，全部是已花面）
- parent：TWD-DAT-005（`tw_pool_fix_triage`，讀數 `reports/t2_report.md` §6.2、`registry.yaml` L-TSM06，`research/TWD-DAT-005` @ `586de10`，已併入 main）
- **本檔 commit 早於第一筆結果。** §0 是假說卡全文（照抄 HH-946 description，一字不改）；§7 是操作化，同樣在第一筆結果前凍結。
- 本卡不宣稱 edge、不改 L-TSM06 的機制與 Spearman 子句；不改任何 `modules/`、`tools/`、`lessons.yaml`。

---

### §0 假說卡全文（HH-946 description，照抄）

來源：HH-913（TWD-DAT-005 D2 後續，HH-911 Approve）。讀數：`autoresearch/tw_pool_fix_triage/reports/t2_report.md` §6.2、`registry.yaml` L-TSM06，分支 `research/TWD-DAT-005` @ `586de10`。

#### 假說卡

1. **動機**：TWD-DAT-005 把 L-TSM06 記為「翻」，但翻的不是 Spearman（mom20 dev_wvalid +0.0210 → +0.0159，仍為正，|Δ| 0.243·m），而是 claim 的形狀子句「mom60 × breadth 近單調階梯」：mom60 dev_all 五分位相鄰差從 3/4 個負步變成 2/4（Q3→Q4 舊池 +180→+165，修正池 +148→+180）。三個單項修正單獨都不會讓它翻，三項一起才會。
2. **目的**：決定 L-TSM06 的形狀子句要怎麼處理：(a) 降級成「Spearman 為負；五分位階梯在這個樣本下解析不了」，或 (b) 標成「修正池下失效」，並追查是哪些名字移動了 Q3／Q4。結果也決定往後「近單調」類 claim 要不要先過一道便宜的 bootstrap 檢查。
3. **機制與對手方**：L-TSM06 的機制是「市場普遍走弱時，動能尾端的相對強勢股之後表現較好」，對手方是弱市中被迫賣出、或對相對強勢反應不足的人。這張卡不挑戰機制本身，Spearman 子句沒有受影響。它攻擊的是一個沒測過的共同假設：**五分位均值的「步數」是穩定的讀數**。舊池那一步只有 −15 bps（BSZ-A.yaml 印到 1 bps，精確值 −14.7），breadth 最低分位只有 140 日、其中 85.7% 集中在 2021–2022。breadth 的分母就是池，所以換池會同時移動 x（breadth 分位邊界）和 y（cohort net）。一個分位邊界上的 −15 bps 之所以被當成形狀，很可能是因為沒有人量過它的抽樣分布。
4. **變動**：相對 TWD-DAT-005 的 S2 `s2_bsz.py`，只加一軸：**讀數的抽樣分布**（交易日區塊 bootstrap）。池定義（`fixes=()` 與 `fixes=POOL_FIXES`，都明寫，不依賴預設值，所以不受 C-5 影響）、載體、面、成本、輸入 pin 都不變。
5. **凍結預測**（mom60、dev_all、aprime 池，每臂的交易日區塊 bootstrap 為 20 日區塊 × 1000 次）：
   - **成立（形狀子句本來就解析不了）**：兩臂的 P(負步 ≥ 3/4) 都落在 [0.3, 0.8]，且兩臂 Q3→Q4 那一步的 90% CI 都跨 0。後果是形狀子句降級，Spearman 子句保留，L-TSM06 由「翻」改記「量測粒度不足」
   - **不成立（池真的改變了形狀）**：舊池 P ≥ 0.8，且修正池 P ≤ 0.3。後果是形狀子句標「修正池下失效」，並列出 Q3／Q4 breadth 日進出池的名字（turnover／lock 各佔多少）
   - 兩者之間（例如舊池 0.8 以上、修正池 0.3–0.8）：照實回報，不硬判
6. **Kill 條件（草案）**：
   - K1：舊池點估計必須重現已發表的五分位均值（Q3 +180、Q4 +165，誤差在 1 bps 內），以及 TWD-DAT-005 的 full 值（+148／+180），否則停
   - K2：如果舊池 P(負步 ≥ 3/4) < 0.5，就停在舊池這一臂：原形狀子句一開始就解析不了，不必再跑修正池臂，直接回報改寫建議
   - 已花面：全部是 dev_all／dev_wvalid，不碰 FROZEN，也不碰 2026-09-03 之後

需求：needs_cuda: false／ram_gb: 16／datasets: `tw_daily.bars`（`end=2026-09-04`，content sha `a1248da7…`，經 `modules.input_pin`）、`tw_xsec_exec.pkl`（`9b6f5b19…`）、`tw_strong_move_panels.pkl`（`47848904…`）／est_hours: 3（零訓練）

#### 必填欄

| 欄 | 內容 |
|---|---|
| 合理假設 | 五分位階梯的「負步數」是一個沒有誤差帶的計數；最弱的一步只有 −15 bps，又落在池敏感的 breadth 分位邊界上，所以「3/4 → 2/4」很可能是抽樣雜訊，換池只是剛好推過了邊界。機制（弱市買相對強勢）與對手方不受影響 |
| 建立於 | **L-TSM06**（攻擊「五分位均值步數是穩定讀數」這個共同假設）；佐證 L-BSZ01／L-BSZ02（同一個 breadth 面的形狀類 claim）。TWD-DAT-005 §6.2 |
| 評估 | 不在已關閉的軸上。TWD-DAT-005 §11 關掉的是「池修正 × FROZEN」、「floor_raw_prev 項」、「池修正 × ML refit」三軸，這張卡是零參數讀數的抽樣分布，三者都不是。L-TSM06 不是 `grid_bounded`，也沒有 `cost_conditional` |
| 期望 | 「成立」的話，L-TSM06 只需改寫，不必重做 campaign。同時打開一軸 **「形狀子句的可解析度」**：`lessons.yaml` 的 claim 裡有 14 條含「單調」（例如 L-TSM10、L-BSZ01、L-BSZ02、L-CAA07），用同一個 bootstrap 工具就能逐條便宜篩過，判斷哪些形狀子句本來就讀不出來。讀數量級：P(負步 ≥ 3/4) 0.3–0.8，Q3→Q4 的 90% CI 寬約 ±50 bps |
| 可行性 | 資料、腳本、pin 都已在 TWD-DAT-005 分支上（`tools/s2_bsz.py`、TWD-PTF-001 的 `s1_k1_feasibility.py`）。CPU 就夠，不需 CUDA。約 3 小時。最便宜的測法：先只跑舊池臂的 bootstrap（K2），大約 1 小時就知道要不要跑第二臂 |
| 優先序 | 本批第 1／3：只有這一條 lesson 的 claim 子句真的失效；它也最便宜，而且能打開一個可重複使用的篩法 |

---

### §7 操作化（RLHF_Quant，第一筆結果前凍結）

#### 7.1 讀數（點估計，與 TWD-DAT-005 S2 同一條路徑）

- 輸入：`tw_pool_fix_triage/tools/s2_g2.inputs()`（＝`s1_census.load_inputs()` 的 pin：`tw_daily.bars` end=2026-09-04 content sha `a1248da7…`、`tw_xsec_exec.pkl` `9b6f5b19…`；ex 截到 `EXEC_KEYS`＋`px_last`）。
  `tw_strong_move_panels.pkl` 在 S2 已被 pinned (p, ex) 取代、不實際讀取，但仍列入 `sync_mirror.py --check --only` gate。
- 兩臂（池明寫，不依賴預設值）：**old** ＝ `common.pool_mask(p, ex, "aprime", fixes=())`；
  **full** ＝ `common.pool_mask(p, ex, "aprime", fixes=("turnover_raw", "floor_raw_prev", "lock_same_track"))`（`common.POOL_FIXES` 的字面值，程式內 assert 相等）。
- 每臂用 `autoresearch/tw_breadth_sizing/tools/s1_k1_feasibility.py` 的函式**原樣**算出逐日序列：
  `b = breadth_series(p, ex, ok)`（分母＝池）；`M = top_k(signals["mom60"], ok, 10) & day_ok`；
  `net = day_net(cohort_frames(R, M, 20, ex["rspc"], unbuy), COST_TIERS["no_discount"], True, True)`；
  面 `dev_all` ＝ `b.reindex(dev_index).dropna().index`。點估計＝`quintile_table(net, b)` 的 `q_bps`。
- 負步數 `neg_steps(q) = #{i : q[i+1] < q[i]}`（s2_bsz.py 原式）；**Q3→Q4 步** ＝ `q[3] − q[2]`（bps）。

#### 7.2 抽樣分布：交易日移動區塊 bootstrap

- 資料列：`d = DataFrame({net, b}).dropna()`，依日期排序，n 列（每列一個交易日；(b, net) 成對重抽，所以換抽樣同時動 x 的分位邊界與 y）。
- 區塊長 L＝20 交易日（＝持有期 H，涵蓋 cohort 重疊造成的自相關）；每次抽 ⌈n/L⌉ 個起點，均勻取自 `0 … n−L`，接起來截到 n 列；B＝1000 次。
- 每次重抽：`pd.qcut(b*, 5, labels=False, duplicates="drop")` 重新切分位（邊界跟著樣本動），算五分位均值、負步數、Q3→Q4 步、Spearman(b*, net*)。
  分位數不足 5 個的重抽記為無效、從分母排除並回報筆數（> 1% 時在報告標註）。
- 亂數：`np.random.default_rng(946)`；兩臂 n 相同時**共用同一組起點**（成對 bootstrap），不同時各自用同 seed 重抽並在 T0 記錄。
- **P** ＝ 有效重抽中「負步數 ≥ 3」的比例；**Q3→Q4 90% CI** ＝ 該步的第 5／95 百分位；「跨 0」＝ 下界 < 0 < 上界。

#### 7.3 判準（照卡片第 5 欄字面，程式化）

| 結論 | 條件 |
|---|---|
| **成立**（形狀子句本來就解析不了） | `0.3 ≤ P_old ≤ 0.8` 且 `0.3 ≤ P_full ≤ 0.8`，且兩臂 Q3→Q4 90% CI 都跨 0 |
| **不成立**（池真的改變了形狀） | `P_old ≥ 0.8` 且 `P_full ≤ 0.3` |
| **兩者之間** | 其餘一切組合：照實回報，不硬判 |

「不成立」時才做卡片要求的名字清單：Q3／Q4 breadth 日（full 臂分位）中，進出池（old vs full 的 aprime 池對稱差）且進入 mom60 top-10 的名字，依 fix 項（turnover／lock／floor）歸因。

#### 7.4 K 條件落實

- **K1**（先跑，不過即停）：old 臂點估計 Q3、Q4 與 `tw_breadth_sizing/reports/stageA_k1.tsv`（mom60／dev_all，4 dp）差 ≤ 1 bps；
  full 臂 Q3、Q4 與 TWD-DAT-005 S2 產物 `~/.cache/twd_dat005/s2_bsz/stageA_k1_full.tsv`（同欄，4 dp；報告印成 +148／+180）差 ≤ 1 bps。
  另把兩臂五個分位全列出（只報）。old 臂負步數必須＝3、full 臂＝2（TWD-DAT-005 的讀數），否則同樣視為 K1 失敗。
- **K2**：先只跑 old 臂 bootstrap；`P_old < 0.5` → 停在 old 臂，不跑 full 臂 bootstrap（full 臂只留 K1 點估計），結論記「原形狀子句一開始就解析不了」，直接回報改寫建議。
- 已花面：只碰 `dev_all`（dev_index，2026-09-03 前），不碰 FROZEN。

#### 7.5 只報不判（不進判準，事前登記以免事後挑選）

- 區塊長敏感度：L＝10、40（同 B、同 seed）的 P 與 Q3→Q4 CI。
- 四個相鄰步各自的 90% CI；Spearman 的 90% CI（佐證 Spearman 子句本身穩不穩）。
- 成對差（兩臂共用起點時）：P(old 負步 ≥ 3 且 full 負步 < 3) 與 Q3→Q4 步差的 90% CI——量的是「同一組重抽下，換池推過邊界的機率」。
- 其他面（dev_wvalid、inner_val）的 P：卡片只判 dev_all，這兩面只報。

#### 7.6 交付

一個 run、一個 PR（`research/TWD-DAT-006`）：`tools/s1_shape_boot.py`（campaign 一次性腳本）、`t0/*.json`（每臂一筆）、
`reports/t1_brief.md`、`reports/t2_report.md`、三張圖、本檔 §9–§11（卡片 7–9，結果後追記，§0／§7 不改）。
