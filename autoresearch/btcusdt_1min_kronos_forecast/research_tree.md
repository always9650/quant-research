# Research Tree — btcusdt_1min_kronos_forecast

Campaign：用 Kronos foundation model 的 **forecast-as-feature**（路徑 A）+ 離線 cache
取代 `realtime_dataprocessor_v2.py`。本 campaign 為 **RL 前的 Layer-1 gate**：
先量測 Kronos 預測衍生特徵對未來 return 的 IC / oracle-MI，**過 gate 才投 RL**。

繼承背景：
- [MCTS Oracle 結案](../btcusdt_1min_mcts_oracle/)：root cause = observation 缺訊號（oracle-MI << 0.3）；
  GBM null 已給 +1.43pp → 任何新表徵必須先過離線 MI gate（P-RL-02 / P-RL-10）。
- 對齊原則：P-RL-02（observation 必須含可學習 edge）、P-RL-10（先論證 edge 存在再投 RL）。

Gate 判準（test split 為主）：
- `ic_edge = ic_kronos − ic_momentum > 0` 且 `ic_kronos` 顯著 > 0（|IC|>0.02 = strong，<0.005 = no_power）
- `mi_edge = mi_kronos − mi_momentum > 0`（減 momentum-null 抵銷有限樣本偏差）
- 三模型趨勢：MI 是否隨模型容量（mini→small→base）單調上升？

```
T001 root：Kronos forecast-as-feature IC/MI gate（mini/small/base × test, ctx=512, 1500 anchors, pred_len=240）
└─ ✗ T001 | base(102M) n=1500 Keep → n=5000 複驗 GateFail（h=5 IC -0.004，h=240 MI_edge=-0.009；全 horizon MI<0）；IC_edge 強（0.07~0.11）但 MI gate 失敗 | Keep(invalidated) → [report](reports/kronos_001.md)
   └─ ✗ T001v-base | n=5000 bins=20 複驗：全 5 horizon MI_edge<0；h=5 IC_edge=+0.068 強、h=60 IC_edge=+0.111（最高），但 MI 確認 Kronos-base 無非線性 edge 超越 momentum | GateFail
   └─ ✓ T001-mini2k | mini ctx=2048 h=5 mi_edge=+0.003 < base ctx=512 mi_edge=+0.010；IC edge(2k) 雖高但 ic_kronos<0.02；容量 > context 長度 | Refine → [report](reports/kronos_001.md) §6

T002 root：kline_freq 影響實驗（15min / 1hour × mini / small / base）
├─ ✗ T002-15min | 15min 全頻段 GateFail/Refine；h=240（=60hr）momentum IC+0.038 超越所有 Kronos 模型；base@h=5 達 IC 門檻但 mi_edge=-0.029 | GateFail → [report](reports/kronos_002.md)
└─ ✓ T002-1hour | mini@1hour h=5 ic=0.050/mi_edge=+0.002、h=240 ic=0.059/mi_edge=+0.007（雙視野 Keep）；容量 scaling 反轉：mini > small > base；base@h=240 邊緣通過 | Keep → [report](reports/kronos_002.md)
   └─ ⚠ T002v-mini-n5k | n=5000+bins=20 複驗：h=5 IC 0.050→0.008、MI_edge+0.002→-0.011（**假陽性**）；h=240 IC 0.059→0.045、MI_edge+0.007→+0.003（**Keep 確認 margin**）；n=1500 MI 估計在邊緣值不可信 | h=5 Refine, h=240 Keep(margin)

T003 root：Phase B RL 訓練（mini@1hour h=240 → 1min 對齊，v2+kronos cache 75 features）
└─ ✗ T003-phaseB-s42 | seed=42 500k probe：CAGR=-1.0，total_assets~$1800，dir_acc h5=0.499（random level）；軌跡與 baseline direction-prediction collapse 完全一致；Kronos_h240 特徵已正確載入（pipeline 驗證通過），但無法改善 Win Rate < 0.50 根因 | GateFail-PhaseB(500k) → [report](reports/kronos_003.md)
```
