# research_tree — btcusdt_1min_gbdt_execdom(第十輪,2026-07-21)

```
源起:R-TQ01(第九輪 maker 執行域立案,「立案≠可交易」三未測層:
成交率/逆選擇/滑價)+ 2026-07-21 zero-fit 快掃(p_side 0.65 四折
全正 post-hoc 先驗,gate 禁用)
│
├─ design FROZEN(070a4c4,裁決點 A–K 全預設;訊號層凍結,
│   唯一 fits = v3 C00 8 重生)
│
├─ smoke 6/6 PASS(battery_from_mask ≡ t9.battery 全欄位/
│   p_side 玩具/fill proxy 手算/τ* 規則/raw↔v3 Δ=100 對齊/
│   npz r<1e-6)→ merge 492bfea
│
├─ Phase 1:operating point 絕對座標化(design §3)
│   ├─ regen 8 fits 三層 bit-identical 全過(score_ic 第七輪
│   │   literal + battery 12 欄第九輪 literal + npz 鍵逐位)
│   │   + p_tr/r_tr/pos_tr 補入 8 npz(saga 第七度零事故)
│   ├─ frontier:158 τ × 2 座標 × 2 splits × 8 cells
│   │   → results_frontier.tsv(2,528 列記錄件)
│   ├─ 部署誠實選點:τ*(p_side h60)=[0.455/0.340/0.440/0.340]
│   │   → f1/f3 塌網格底(train-tail in-sample 過鬆偏置;
│   │   test 側同規則 0.59–0.64,f1 無解,錯位 +0.15~0.30)
│   └─ GT-F 1/4 FAIL(L-XD01):
│       F1 Q1 −1.58 ✗|F2 tk10 med −8.43 ✗|F3 n PASS|
│       F4 f0 +1.08 < null p95 +3.09 ✗
│       ├─ |score| 對照臂同型 1/4(Q1 −1.17)= 座標無關
│       ├─ post-hoc 0.650 複核四折全正(+20.84/+17.75/+29.30/
│       │   +19.29)但 test 分位洩漏形,gate 永久禁用
│       └─ 與 L-TQ01 合併:in-sample 選點偏置雙向
│           (過信→過緊/過鬆→塌底),選點軸 train-tail 面關閉
│
└─ Phase 2:OHLC 執行 bracket(design §4;fallback = 第九輪
    q=1% 錨,叢集去重首 bar n=420/283/503/368;net_all med
    +8.05 = R-TQ01 去重 literal 零 fit 復現)
    ├─ fill proxy:fill rate 89.5–96.5%(穿價)/93.3–98.9%(touch)
    │   → maker 未成交風險非瓶頸
    ├─ 逆選擇直測:med −0.48bps(最重 f0 −2.31)→ L-CA03 刀鋒
    │   未實現;filled-only(悲觀+Close 出場)四折全正 med +8.59
    ├─ taker stress:next-open 退化 −0.13(≈零)/worst-bar −8.34
    ├─ worst-exit:[+11.85/+3.64/−2.66/−1.09] Q1 −1.48 ✗
    │   → 出場腿 bar 內計價(振幅 6–9bps ≈ edge 尺度)= 全部
    │   剩餘不確定性
    └─ bracket 判定:UNDECIDED(分支②,R-XD01)
        → L2 需求規格書(優先序:出場時刻 L1 bid/ask >
        aggTrades 佇列/mid 漂移;aggTrades 免費可先行)
        → R-TQ01 維持立案,邊界精修(執行風險定位出場腿)
```

## 判定

| Gate | 結果 | 產出 |
|---|---|---|
| GT-F | 1/4 FAIL | L-XD01:in-sample 選點偏置雙向,選點軸(train-tail 面)關閉 |
| bracket | UNDECIDED | R-XD01:進場端良性實測 + L2 規格書;R-TQ01 邊界精修 |

不觸發:RL/sizing/已關 13 軸不重開;不加冕;錨與主判準不換。
詳見 [closure.md](closure.md) 與 [reports/round10_report.md](reports/round10_report.md)。
