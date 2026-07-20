# research_tree — btcusdt_1min_gbdt_topq(第九輪,2026-07-20)

```
源起:2026-07-20 逐筆分解 session(第八輪 preds bit-identical 重生)
「統計活經濟死」→「排序活、尾巴死」(v5 C00 h60:每筆 +1.6bps、
top1% 閘門單調、f1 −16.73 刀鋒、>100bps 段反向 47.1%)
│
├─ Phase 1:判準不動,top-q battery 降層(design §3)
│   ├─ smoke ALL PASS(battery 玩具例/雙採樣器/32 引用 cell/
│   │   v5+junk C00 bit-identical/posctrl ln3)
│   │   └─ 校準讀數:train-分位門檻 v5 側比 test-分位「鬆」
│   │       (n 2603 vs 1150)→ design §2B 保守先驗否證(記錄)
│   ├─ regen 24 cells(v5 C00+S36 16、v3 C00 8)全 bit-identical
│   │   + battery 72 列 + 錨點 npz 16 件(28MB 入 repo)
│   ├─ null 翼 40 capped(20 offsets × 兩載體;帶 v3 [−7.71,+3.09]
│   │   / v5 [−5.30,+1.96])
│   └─ GT-E 裁決:
│       ├─ v3_C00 4/4 PASS → 「maker 執行域可行性」立案(R-TQ01,
│       │   saga 首次經濟 gate 過;top1% Q1 +10.37、去重 med +8.05、
│       │   taker10 med +6.23、h30 4/4、maker4 不敏感)
│       ├─ v5_C00 3/4 FAIL(E1 f1 −8.85 = session 肥尾複現)
│       └─ S36 記錄件:v5 深尾四折全正含 f1 +17.54(score_ic 排序
│           與尾部經濟脫鉤 → Phase 2 檢定對象)
│
└─ Phase 2:經濟判準選擇軸首測(design §4)
    ├─ 紅線:junk-139 完整對稱協定(Stage A 37 + B 27)
    │   └─ winner H15:inner Δ+3.86 → test Δ+1.36 bps
    │       = tail-selection curse 帶(vs L-HP02 score_ic 帶
    │       +0.0045/+0.0020,相對尺度寬一個量級)
    │   └─ 盲區讀數:junk 兩判準 rank ρ +0.003(零資訊=純抽籤)
    ├─ v5 臂:winner H02(d8/108 葉/lr0.29,sic 後段班)
    │   inner Δ+6.80;f0-vs-f123 排序穩定性 −0.120(MTF 死區
    │   最重體現,S36 f0 未晉級);兩判準 rank ρ +0.457(盲區真實)
    ├─ 雙臂 test 24 fits(junk C00 8 cells bit-identical)
    └─ GT-T 0/4 FAIL:
        T1 +1.64<+3.02 且 Δ−1.38<junk +1.36(雙重)
        T2 Q1 −3.55|T3 taker10 −1.37|T4 h30 −2.23
        機制:H02 門檻 τ₅%≈0.86(in-sample 過信→極端門檻→
        inner 賭中窄尾;test 入選僅名目 21–46%)
        │
        └─ 判定樹:GT-E pass + GT-T fail
            → **Record + NoGo(選擇軸)**:R-TQ01 立案維持 C00、
              L-TQ01 選擇判準軸關閉(監督端第 13 軸);
              排序基準 v3-94 + C00 + score_ic 不變;
              執行域驗證(成交率/滑價/容量)須獨立立案
```

產出:results_topq.tsv(72)/results_null.tsv(40)/
results_p2_inner.tsv(128)/results_p2_test.tsv(24)/preds/(16 npz)
/reports/round9_phase{1,2}_report.md/closure.md。
fits 全程:48 full + 128 inner + 40 capped ≈ 2.2h。
