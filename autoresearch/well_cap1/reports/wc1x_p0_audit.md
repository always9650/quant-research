# wc1x P0 — Track I 標籤對帳 gate ＋構造 assert（＋Track R 確認）

> spec `autoresearch/well_cap1/PROMPT_well_cap1.md` I0-b。**硬性 gate：任一 FAIL → 停工修復，不得訓練。** 零訓練、零 frozen 讀取（F3 valid 止於 2021-07-01）。

## A — s5_labels_ext vs 凍結 s5_labels（逐 bit）

8 個 (fold, split)、每個 18 個重疊欄（{ft,mfe,he} × W{60,300} × n{2,3,5}）；ts 全對齊 = True、不符欄位數合計 = 0 → **PASS**

## B — s6b_labels_ext vs 凍結 s6b_labels（逐 bit）

8 個 (fold, split)、每個 72 個重疊臂欄（4 src × 2 exit × n{2,3,5} × κ{30,40,50}）；ts 全對齊 = True、不符欄位數合計 = 0 → **PASS**

## C — stage6b_label_stats_ext vs 凍結 TSV（d1 重疊列，逐 bit）

凍結 TSV d1 列數 576、成功配對 576 列（4 src × 2 exit × n{2,3,5} × κ{30,40,50} × 4 folds × 2 splits）；五個計數欄不符 {'n_trig': 0, 'n_good': 0, 'n_bad_cost': 0, 'n_bad_mae': 0, 'n_bad_short': 0} → **PASS**

## D — 新臂 `demo_he_n8_c40` 構造 assert（§2 凍結，逐段）

| fold | split | n_good | viol_R | viol_MAE | viol_len | R_min | B | mae_minus_kR_max | len_min |
|---|---|---|---|---|---|---|---|---|---|
| F1 | train | 4671 | 0 | 0 | 0 | 0.011200 | 0.011200 | -0.000005 | 60 |
| F1 | valid | 699 | 0 | 0 | 0 | 0.011200 | 0.011200 | -0.000006 | 60 |
| F2 | train | 5370 | 0 | 0 | 0 | 0.011200 | 0.011200 | -0.000005 | 60 |
| F2 | valid | 603 | 0 | 0 | 0 | 0.011201 | 0.011200 | -0.000065 | 60 |
| F3 | train | 5973 | 0 | 0 | 0 | 0.011200 | 0.011200 | -0.000005 | 60 |
| F3 | valid | 1604 | 0 | 0 | 0 | 0.011201 | 0.011200 | -0.000001 | 60 |
| F4 | train | 7578 | 0 | 0 | 0 | 0.011200 | 0.011200 | -0.000001 | 60 |
| F4 | valid | 854 | 0 | 0 | 0 | 0.011206 | 0.011200 | -0.000050 | 60 |

B = 0.011200（n=8 × 14 bp RT）；三條件違反段數合計 = 0 → **PASS**

## E — 密度讀數複現（6b §3 定義）

`demo_he_n8_c40` pooled valid ±1 教材段數的 4-fold 平均 = **940.0**，ws1 P2 讀數 = 940.0 → **PASS**（落入 [510, 1200] 帶 = True）

## F — Track R 三處文字確認（已於 cc61fac 完成，本輪只確認不重做）

| place | has_token | has_decision | says_not_entering |
|---|---|---|---|
| baseline.md §C L-WS1-01 | True | True | True |
| well_session1/closure.md P5 | True | True | True |
| MEMORY project_well_session1 | True | True | True |

→ **PASS**

## P0 判定

A=PASS / B=PASS / C=PASS / D=PASS / E=PASS / F=PASS

→ **GATE PASS — Track I 可進訓練**
