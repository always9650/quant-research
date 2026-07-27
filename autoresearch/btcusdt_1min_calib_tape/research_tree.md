# btcusdt_1min_calib_tape — research tree

監督 probe saga 收尾件:calib_pi0.5107 部署會計 tape 單讀(E3)。
開題依據 = tau_calib closure 誠實邊界第三條(clu tk10 med₄ −1.48 距 0
~1.5bps;maker-chain 實測成本 2/6bps < 8bps → tape 面另計)。
design.md FROZEN 2026-07-27。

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
├── [ ] T1 test 面 smoke 錨(叢集重導出 bit-identical)
├── [ ] T2 tape smoke 錨(r2 summary byte-identical 重現)
├── [ ] E3 單讀(全事件日 maker-chain 會計)
├── [ ] 判定樹 G1/G2
└── [ ] closure + baseline 行 + 時間線 #40 + saga 總表 memory
```
