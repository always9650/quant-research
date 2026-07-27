# btcusdt_1min_calib_tape — research tree

監督 probe saga 收尾件:calib_pi0.5107 部署會計 tape 單讀(E3)。
開題依據 = tau_calib closure 誠實邊界第三條(clu tk10 med₄ −1.48 距 0
~1.5bps;maker-chain 實測成本 2/6bps < 8bps → tape 面另計)。
design.md FROZEN 2026-07-27(813b32f)。

```
btcusdt_1min_calib_tape
├── 開題核對(2026-07-27)
│   ├── 具名點:calib_pi0.5107 τ(π̄)=[0.605,0.475,0.645,0.645](L-TC01 定案)
│   ├── test 錨:n_clu [2401,7024,117,298];net_clu@mk2
│   │   [+7.48,−1.79,+17.40,+5.57] med₄ +6.53 — results_test.tsv 核對 OK
│   ├── tape harness:l2_exec_pilot.stage_metrics2(design_r2 51db7ee)
│   │   承載 maker-chain 會計;E2 基準 chain_med [+15.246,+8.773,+6.189,+4.770]
│   │   med₄ +7.481 / chain_mean med₄ +2.651 — results_summary_r2.tsv 核對 OK
│   └── 資料:aggTrades 快取 266 日檔 / npz preds 入 git — OK
├── design.md FROZEN(E3 單一具名點單讀;G1 部署經濟/G2 奪冠判準;
│   判定樹 NoGo(L-CT01)/GREY(R-CT01 記錄件)/R-CT01 立案)
├── [x] T1 test 面 smoke 錨:4/4 bit-identical(n_clu + net_clu@mk2 literal)
├── [x] fetch:E3 264 全事件日,37 缺檔補齊(本機 DNS 黑洞以 --resolve 繞過)
├── [x] T2 tape smoke 錨:r2 summary + m1m4 全 byte-identical
│   (E1 +4.22 / E2 chain_med [+15.25,+8.77,+6.19,+4.77] 重現;零事故)
├── [x] E3 單讀(worktree d2f8722):9,840 叢集 → 剔 442 → 9,398 ev
│   ├── chain_med [+14.37,+3.81,+6.67,+9.98] 4/4 正,med₄ +8.324
│   ├── chain_mean [+6.24,−2.11,+18.14,+4.53] med₄ +5.385(f1 負,3/4 正)
│   ├── chain_q1 −14~−45(肥左尾原樣);n_ev 4/4 ≥ 100;排除率 3.5–12.2%
│   └── fill:ent_def60 0.88–0.97 / exit_def300 0.94–0.97(R-L201 同構)
├── [x] 判定樹:G1 ①✓②✓③✓ + G2 ① +8.324>+7.481 ✓ ② +5.385>+2.651 ✓
│   → **R-CT01 立案:部署首選換為 calib_pi0.5107**
│   (誠實註記:§7 完整版 ③ mean 4/4 正 E3 不過;R-DC01 保留唯一雙正)
└── [x] closure.md + baseline R-CT01 行 + 時間線 #40 + saga 總表 memory
```
