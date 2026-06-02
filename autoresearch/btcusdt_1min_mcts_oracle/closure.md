# Closure — mcts_oracle 子專案（含 HTF Pivot Campaign）

> **Status: CLOSED — 結構性 NoGo**（2026-06-02）。合併留存於 `autoresearch_mcts_oracle`（原實驗分支 `exp/btc-htf-pivot`）。
> 涵蓋 Phase 1（離線 DP 求 V*）→ Phase 2'(a/b/c)（訊號層）→ Phase 2（aux head）→ Phase 3 路徑 B（高 TF pivot）。

## 終態結論

**Oracle V* 存在（Sharpe 16–24）但 observation 無法重建它**——兩個獨立量測一致確認瓶頸在「特徵缺訊號」，非 reward/RL：

1. **oracle features-MI**：1MIN 0.0135 / 4H 0.0249 / 1D 0.0466，**全 << 重建門檻 0.3**（L-MO01/07 + G0）。
2. **監督上限**：phase2b joint GBM（V3+MTF 全特徵）= 52.68% vs majority 51.25% = **+1.43pp**——連純監督方向分類器都幾乎打不贏隨機（L-MO09）。

reward/EV 工程**全部證偽為表象**：
- reward shaping 5 軸窮盡（L-NC09）；aux head 3M always-hold collapse（L-MO11）。
- **4H 完整複製 1MIN dichotomy**（L-MO13）：sortino→always-hold（L-V01 artifact）；combined_v2 冠軍權重**打破 always-hold 但一交易就賠到近破產**（CAGR -0.5/-1.0）→ 反證**負 EV 為真**。
- **-0.5 CAGR ceiling = L-D10 50× 清算 trap，跨 TF 不變**；4H 的 MI 1.84× + 較輕清算尾部仍不足。leverage 紅線不可調。

→ **任何 reward 都無法萃取不存在的訊號**；繼續在 reward/TF/sizing 軸打轉只會產出同質 NoGo（_common.md §10）。

## 冠軍參數 / 飽和軸

- **無冠軍**（全 NoGo）。standing baseline 仍為 fix_data Trial 002（btcusdt_1min.yaml）。
- 飽和軸（新增）：取樣頻率 TF（1MIN/4H/1D oracle-MI 皆 << 0.3）；reward 形式（sortino/raw_pnl/combined_v2 皆 hold-or-lose）。

## 結案後 Roadmap（按攻擊根因 A「observation 缺訊號」排序）

| Tier | 方向 | 硬 gate / 備註 |
|---|---|---|
| **1（建議主投）** | 新資料模態：order book L2 imbalance / on-chain（netflow, whale）/ cross-asset（BTC.D, DXY）| **先離線算 oracle-MI（重用 Phase1/G0 機制），過 ~0.1 才進 RL**。避開 funding（L-MO10 冗餘）與 OHLC 變體（任何 TF 窮盡）|
| **2** | 換賽局：Spot（無清算）隔離 root cause A vs B；或 pivot `tw_stock`（系統原生場景）| 便宜 config 變更 |
| **3（低 EV）** | `position_ratio` 0.85→0.2 in-system probe | 完成 sizing 軸窮盡；MI 極低預期幫助有限 |

## Open Threads

- OQ-26：Binance Vision OI 5min hist 的 oracle-MI 是否獨立於 V3+MTF？（Tier 1 首選驗證）
- OQ-30：position sizing 能否單獨救清算 trap？（Tier 3）
- OQ-34（新）：spot（無清算）下弱 edge 是否獲利？= root cause A vs B 的決定性實驗（Tier 2）

## 可重用資產

oracle DP（`tools/mcts_oracle/dp_solver.py` + `run_full_scale.py` + `oracle_analyzer_{1d,4h}.py`）、
aux head（`modules/{aux_value_head,maskable_ppo_with_aux,buffers}.py`，flag-gated）、
HTF cache pipeline（`tools/make_htf_cache.py` + `4HOUR` kline_freq）。任何 Tier 1/2 方向可直接接。

## 新增 Lesson（baseline.md diff）

§C-5：L-MO12（HTF pivot 結構性 NoGo）、L-MO13（4H 複製 1MIN dichotomy）。§D #10 狀態 → CLOSED。
