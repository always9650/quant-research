# design.md — BTCUSDT 組合層跨叢集分散量測(portfolio_div,2026-07-24)

**狀態:FROZEN(commit 即凍結;讀數 Q1/Q2/Q3、組合構造、判準
J1–J3 與 verdict 樹預註冊,不可事後增刪;工具實作走 /worktree)**

> 定位:R-L201/L-TM01 結案後唯一未開的研究軸——三個載體
> (R-TH01 點 / R-XT01=DEF2×240 / R-DC01)與叢集間的**相關性結構
> 從未量測**。本輪為**量測案**(描述性 + 預註冊相對判準),不產生
> 新部署宣稱、不開新訊號軸;RL 三度 NoGo 閉環(L-XO01)不觸碰。
>
> **已知先驗(判準設計依據)**:ortho 輪已證三載體 edge 全由方向
> 成分中介(RESID 全死、TH_capmatch ≥ XT);DC 與 TH 為同一
> p_side 流上不同 τ 的**嚴格巢套選擇**(每折 τ 大小決定包含方向:
> f0 τ_DC 0.618 < τ_TH 0.700 → TH⊂DC;f1–f3 反向 → DC⊂TH),
> 其 bar-level Jaccard 有封閉解 min(N)/max(N)。redundancy 預期高
> ——判準必須能區分「分散有效」vs「同一訊號三份拷貝」,且
> REDUNDANT 是被允許的誠實結案(屆時組合層軸關閉,記 lesson)。

## 1. 載體(全凍結 literal,零新選擇)

| 載體 | 流 | 選擇規則(凍結) | inner-val 錨 |
|---|---|---|---|
| TH | x10 npz `p_iv`/`p` | p_side ≥ τ*_TH=[0.700,0.480,0.620,0.600],sgn≠0 | ortho overlap n_bar_th literal |
| XT | preds/xt_DEF2_240_f{k}.npz `s_iv`(test 面 4 refits) | \|s\| ≥ τ*_XT=[0.02,0.01,0.18,0.10](results_s1_tau.tsv) | n_bar_xt=[7957,11405,445,1372] |
| DC | x10 npz `p_iv`/`p` | p_side ≥ τ_dir^cap=[0.618,0.534,0.646,0.627](results_supp_dc.tsv literal;工具內以 `_tau_at_capacity` 重導出並 assert 相等) | 同左 |

- 會計(凍結,三載體同幣別):叢集去重取首 bar、h60 Close 出場、
  **mk2 主報**(tk10 不報——本輪問題與成本軸正交,成本對三載體
  等量平移);net = side·gross60 − 2bps。
- fold 幾何沿 R-TH01 三面同框:inner-val = train[343,560+1,440:]
  (115,000 bars ≈ 80 日);test = 各折 115,000 bars。
- 有效性 floor:per(載體×折)n_clu < 50 → NaN;讀數有效折 < 3
  → 記錄不判(ortho MIN_CLU=50 沿用)。

## 2. 面紀律【裁決點 B】

- **inner-val 面 = 主面**:Q1/Q2/Q3 全部讀數與 J1–J3 判準皆在此
  裁決;全零 fit(npz 消費);無 A/B 分割——本輪無任何選點/調參
  自由度(組合權重與判準門檻全部預註冊),A/B 硬化無對象。
- **test 面 = 單次記名消耗(gate 禁用,純確認性)**:僅允許
  「已發表 entries 的組合重加權」——per-載體分佈深化(C1 前例)
  + 等預算組合 {med,mean,Q1,Q05,daily CVaR05}。**禁止**:任何新
  門檻/子集/相關結構讀數(Q1/Q3 類 test 面不讀)。
- test 面錨(硬性,pre-flight 於 TSV 建立前):
  (i) XT 4 refits:inner-val IC 對 results_s1_stat.tsv < 5e-5,
  test n_clu 與 med@mk2 對 results_s1t.tsv 逐位(容差 0.006,
  supp C1 同規);(ii) TH:叢集 mean net@mk2 逐位重合 R-TH01
  net_clu literal [+24.72,−1.45,−1.97,+3.04](l2_exec E1 同錨);
  (iii) DC:n_clu 與 med 對 results_supp_dc.tsv literal
  [1753,3477,115,446]/[+17.28,+8.98,+5.90,+4.55] 逐位。
  任一錨破 → abort,test 零消耗。
- 單次性強制:`results_test_port.tsv` 存在即拒跑。

## 3. Q1:時間重合與相關(inner-val 面)【裁決點 C】

- **R1 bar 重合**(3 pairs):|A|、|B|、Jaccard、P(A|B)、P(B|A);
  錨:XT–TH pair 必逐位重現 results_ortho_overlap.tsv DEF2×240
  列(n_bar/jaccard);DC–TH 對照巢套封閉解。
- **R2 持倉窗重合**:A 叢集頭 [t, t+60] 窗與 B 任一叢集窗相交之
  比例(雙向);交集事件的方向一致率。
- **R3 PnL 時間序列相關(主讀數)**:事件淨值(mk2)按進場 bar
  之 UTC 日(epoch//86400)聚合為日淨值序列(無事件日 = 0);
  per pair 報 (i) 全日曆 Pearson (ii) union-active 日(任一載體
  當日有事件)Pearson + Spearman;3×3 corr 矩陣最大特徵值份額
  λ1/3;週聚合(epoch//604800)僅描述性雙報(n≈11 週,不入判準)。
  雙載體 union-active 日 < 20 → 該 pair 該折 NaN。
- **R4 左尾日曆聚集**:per 載體 worst-decile 活躍日(依日淨值)
  之日期集合;pairwise 交集計數(供 Q3 正式檢定)。

## 4. Q2:等預算組合 vs 單一載體(inner-val 主/test 確認)【裁決點 D】

- **組合構造(凍結)**:總預算 1;載體 c 配 budget_c = 1/K
  (K = 組合成員數);事件 stake = budget_c / N_c^fold(fold 內
  等權);同 bar 多載體選中 → stake 相加(不去重,如實疊倉)。
  組合集:{XT+DC, XT+TH, DC+TH, XT+DC+TH} 四種 + 三個單載體
  基準(budget=1,stake=1/N_c)。
- **讀數**:(i) 事件層 stake 加權 med/mean/Q1/Q05(wquant);
  (ii) 日序列層(主):日淨值 = Σ stake·net;報 mean、std、
  worst-day、**CVaR05**(worst-5% 日均值)、mean/std(描述性);
  (iii) 有效樣本:Kish ESS = (Σw)²/Σw²;有效載體數
  K_eff = K/(1+(K−1)·ρ̄)(ρ̄ = 該組合成員 pairwise 日淨值
  Pearson 均值,union-active)。
- **分散增益讀數**:ΔCVaR05_avg = CVaR05_port − mean_c(CVaR05_c)
  (>0 = 組合尾部優於成員平均 = 分散真增益;成員平均 = 「三份
  拷貝」情形的期望值);ΔCVaR05_best = CVaR05_port −
  max_c(CVaR05_c) 雙報。Δmed/Δmean 同構雙報。

## 5. Q3:共尾檢定(inner-val 面)【裁決點 E】

- per pair:tail 日 = 各載體 union-active 日中日淨值最差十分位;
  obs = 共同 tail 日數;indep 期望 = n_tailA·n_tailB/n_days;
  **null = circular shift**(B 序列對 A 以日粒度環移,shift ∈
  [7, n_days−7] 均勻抽,200 draws,seed **20260729** 家族
  [20260729, fold, pair_idx];保留各自邊際與自相關、破壞跨依賴
  = 獨立假設 null);報 obs、E_indep、obs/E、null p50/p95/p99。
- 事件層雙報:A 之 worst-5% 事件中,進場日同為 B tail 日之比例
  (描述性,不入判準)。
- 判讀:obs > null p95 → 該 pair 共尾超出獨立假設(左尾同時
  發生非巧合)。

## 6. 判準與 verdict 樹【裁決點 F】(inner-val 面裁決;預註冊數值)

- **J1 冗餘刻度**:ρ̄_comb = 3 pairs union-active Pearson 之
  跨折 median 的均值;λ1_comb = λ1/3 跨折 median。
- **J2 分散增益**:ΔCVaR05_avg(3-carrier 組合)> 0 之有效折數。
- **J3 共尾**:comb 層(跨折 median obs/E 及逐折 p95 判定)
  超出 null p95 之 pair 數(0–3)。
- **verdict(擇一,pairwise 明細必附)**:
  1. **REDUNDANT(同一訊號三份拷貝)**:ρ̄_comb ≥ 0.7 或
     λ1_comb ≥ 0.8 → 組合層分散軸關閉,記 lesson;
  2. **DIVERSIFIED(分散有效)**:ρ̄_comb ≤ 0.4 且 J2 ≥ 3 折
     且 J3 ≤ 1 pair → 記錄件候選(是否立案另議,test 面確認
     讀數僅作敘述支持,不單獨立案);
  3. **GREY**:其餘 → 記名灰帶,逐 pair / 逐讀數敘述結案
     (預期情形:DC–TH 巢套 pair 高冗餘 + XT pairs 中低相關)。
- 左尾裁決語意:J3 全 3 pairs 超 null p95 → 「肥左尾跨載體同時
  發生」成立 → 組合層不解尾部(與 L-TM01 並讀:尾 = 方向錯誤
  固有,分散不出去);J3 = 0 → 尾部至少部分 idiosyncratic,
  組合層有降尾空間(仍不自動立部署案)。

## 7. 紀律與輸出【裁決點 G/H/I/J】

- 工具 `tools/feature_diagnostics/gbdt_portfolio_div_probe.py`
  (--stage smoke / iv / test;smoke 零寫入:npz 幾何、τ 重導出
  相等、ortho overlap 錨、DC–TH 巢套封閉解自檢;iv 產
  results_iv_{overlap,daily,port,cotail}.tsv;test 產
  results_test_port.tsv,單次性 + pre-flight);
- 零 fit(smoke/iv)+ **4 fits**(test XT DEF2×240 重生,唯一
  fit 消耗);sequential;npy 不走 SQL;/worktree;tools/ 需
  `git add -f`;
- null seed 20260729 家族凍結;bit-identical 重現要求;
- 輸出 `autoresearch/btcusdt_1min_portfolio_div/{design.md,
  results_iv_*.tsv, results_test_port.tsv, closure.md}`;commit
  分層 design/code/results/docs;baseline §C/§D 一行索引;
  memory 同步。

## 8. 裁決點彙總

| # | 裁決點 | 預設 |
|---|---|---|
| A | 載體/會計 | 三載體 literal 凍結;叢集去重 h60 Close mk2;floor 50 |
| B | 面紀律 | inner-val 主裁決;test 單次記名 = 組合重加權 + per-載體深化,三組錨硬性,Q1/Q3 不讀 test |
| C | Q1 | R1 bar/R2 持倉窗/R3 日 PnL corr(主)+λ1/R4 尾日集合;ortho 錨 |
| D | Q2 | 等預算 stake=1/(K·N_c);四組合+三基準;CVaR05 日序列主讀數;ΔCVaR05_avg 主增益刻度 |
| E | Q3 | worst-decile 日共現 vs circular-shift null(200 draws,seed 20260729) |
| F | 判準 | J1 ρ̄/λ1(0.7/0.8)、J2 ≥3 折、J3 pair 數;verdict REDUNDANT/DIVERSIFIED/GREY |
| G | 有效性 | n_clu<50 NaN;有效折<3 記錄不判;pair 日數<20 NaN |
| H | 單次性 | results_test_port.tsv 存在拒跑;pre-flight 先於 TSV 建立 |
| I | 預算 | 0 fit(iv)+ 4 fits(test);sequential |
| J | seed | 20260729 家族;bit-identical |
