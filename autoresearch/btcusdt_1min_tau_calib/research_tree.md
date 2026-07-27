# btcusdt_1min_tau_calib — research tree

監督 probe saga 收尾件:isotonic 校準 τ 選點三面驗證(選點層,不違反 L-LR01)。
開題依據 = label_redesign closure 誠實邊界第三條。design.md FROZEN 2026-07-27。

```
btcusdt_1min_tau_calib
├── 開題核對(2026-07-27)
│   ├── Phase 0 錨:π*=[0.5902,0.5253,0.4942,0.4962] π̄=0.5107
│   │   τ(π̄)=[0.605,0.475,0.645,0.645] heldout net@mk2 [+5.59,+11.38,+19.42,+32.73]
│   │   n_live [10403,28246,454,866] — results_phase0_calib.tsv 核對 OK
│   ├── R-TH01 test 基準:bar [+30.62,−1.29,+14.39,+6.47] med +10.43 Q1 +4.53
│   │   clu [+24.72,−1.45,−1.97,+3.04] med +0.795;n [342,29871,523,2510] — OK
│   └── R-DC01 tape 基準:chain_med med₄ +7.481 / chain_mean +2.651 — OK
├── design.md FROZEN(π̄ 零自由度;冠軍 calib_pi0.5107;δ_π=0.005;
│   R1-a 四條 + R1-a′ 對照優勢 + R1-b tape;判定樹 NoGo(L-TC01)/GREY/R-TC01)
├── [ ] smoke 錨 S1–S5(bit-identical,失敗即停)
├── [ ] test 單讀(冠軍 battery + π̄±δ 鄰點)+ insample 臂
├── [ ] 判定樹
└── [ ] closure + baseline #39 + saga 總表 memory
```
