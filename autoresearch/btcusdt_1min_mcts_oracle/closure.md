# Closure — mcts_oracle 子專案（含 Path B 高 TF Campaign：4H + 6H/12H/1D）

> **Status: CLOSED — 結構性 NoGo**（2026-06-02）。合併留存於 `autoresearch_mcts_oracle`。
> 整合兩條平行 Path B 研究：local（`exp/btc-htf-pivot`，4H）+ origin（V4 頻域特徵 / 完整 cross-TF MI / 6H/12H/1D B1 sweep）。
> 涵蓋 Phase 1（離線 DP 求 V*）→ Phase 2'(a/b/c)（訊號層）→ Phase 2（aux head）→ Phase 3 路徑 B（高 TF pivot，全 TF sweep）。

## 終態結論

**Oracle V* 存在（Sharpe 16–24）但 RL 在 leverage-50 約束下跨所有 TF / reward / feature 版本皆不可達。** 兩個 root cause 並存：

- **A — observation 缺訊號**：oracle features-MI 完整跨 TF 曲線（L-MO13）**1MIN 0.0135 → 4h 0.024 → 6h 0.039 → 12h 0.055 → 1D 0.059**，單調上升但**絕對值全遠 << 重建門檻 0.3**（12h 才首次過 0.05 Go 門檻，但 n_valid 957 樣本不足）。監督上限佐證：phase2b joint GBM（V3+MTF 全特徵）= 52.68% vs majority 51.25% = **僅 +1.43pp**（L-MO16），連純監督方向分類器都幾乎打不贏隨機。
- **B — leverage-50 清算尾部 × 弱 edge = 負 EV**：origin Path B B1（L-MO14）**證偽 phase3「高 TF 繞過清算尾部」假設**——清算尾部是 **leverage 驅動非 TF 驅動**（50× → exposure 42.5× → 單 bar ~2.35% 逆行即清算；BTC 6H/12H/1D 單 bar 振幅常 > 2%）。

> **A vs B 已 disambiguate（2026-06-02，OQ-34 spot 決定性實驗）→ 根因 A 確認、根因 B 非 binding**：
> spot leverage=1（無清算、曝險 0.85×）跑滿 3M，移除清算尾部後 CAGR 仍 −1.0、DA h30 ≈ 0.50（隨機硬幣），
> 後期 always-hold 退化為純 BTC beta（$39940）。降曝險全曲線終點一致（42.5×→25×→spot 0.85× 皆 CAGR≤0）。
> → 詳見 [`../btcusdt_1min_spot_oq34/reports/spot_001.md`](../btcusdt_1min_spot_oq34/reports/spot_001.md)（L-SPOT01）。

reward/EV/feature/TF 工程**全部證偽為表象**：
- reward shaping 5 軸窮盡（L-NC09）；aux head 1MIN 3M always-hold collapse（L-MO11）。
- **全 TF RL sweep 皆 always-hold**：4H（L-MO15）sortino→always-hold（L-V01 artifact）、combined_v2 冠軍權重**打破 always-hold 但一交易就賠到近破產**（CAGR -0.5/-1.0）→ 反證負 EV 為真；6H/12H/1D（L-MO14）3-seed × 500K **全 eval 點 deterministic Trades=0**。
- **V4 頻域/小波特徵 1MIN 全 NoGo**（L-MO12，升級 L-MO04：頻域無狀態變換在 1MIN 取樣下同樣觸頂）；但**在高 TF「復活」**——1D 最強 oracle-MI 特徵為 `Wavelet_D2`(0.059)，印證「頻域受取樣率天花板限制，非本質無訊號」。
- **-0.5 CAGR ceiling = L-D10 50× 清算 trap，跨 TF（1MIN/4H/6H/12H/1D）不變**。

→ **任何 reward / feature / TF 都無法萃取不存在的訊號、也無法移除 leverage 驅動的清算尾部**；繼續在這三軸打轉只會產出同質 NoGo（_common.md §10）。唯一未動的槓桿 = position sizing（leverage 紅線）。

## 冠軍參數 / 飽和軸

- **無冠軍**（全 NoGo）。standing baseline 仍為 fix_data Trial 002（btcusdt_1min.yaml）。
- 飽和軸：取樣頻率 TF（1MIN/4H/6H/12H/1D oracle-MI 皆 << 0.3，RL 皆 always-hold）；reward 形式（sortino/raw_pnl/combined_v2 皆 hold-or-lose）；特徵變換（OHLC 無狀態 + 頻域/小波皆觸 1MIN ceiling，L-MO04/12）。

## 結案後 Roadmap（按攻擊根因排序）

| Tier | 方向 | 硬 gate / 備註 |
|---|---|---|
| **1（建議主投）** | 新資料模態：order book L2 imbalance / on-chain（netflow, whale）/ cross-asset（BTC.D, DXY）| **先離線算 oracle-MI（重用 Phase1/G0/oracle_mi_tf 機制），過 ~0.1 才進 RL**。避開 funding（L-MO10 冗餘）與 OHLC/頻域變體（任何 TF 窮盡，L-MO04/12）|
| **2** | ~~Spot（無清算）隔離 A vs B~~ **✅ 已執行（OQ-34/L-SPOT01）→ 根因 A 確認，spot 不獲利**；剩餘選項 = pivot `tw_stock`（系統原生場景）| 便宜 config 變更 |
| **3（需鬆動紅線）** | 解除 leverage 紅線（leverage ∈ {1,2,5}，唯一能移除清算尾部者）或 `position_ratio` 0.85→0.2 sizing probe | leverage 解除需用戶定奪；sizing MI 極低預期幫助有限 |

## Open Threads

- OQ-26：Binance Vision OI 5min hist 的 oracle-MI 是否獨立於 V3+MTF？（Tier 1 首選驗證）
- OQ-31：多標的（BTC+ETH+…）1D/12H 合併能否在高 MI 下補足樣本量？（origin L-MO13 建議）
- ~~OQ-34：spot（無清算）下弱 edge 是否獲利？= root cause A vs B 的決定性實驗（Tier 2）~~ **✅ 已解（2026-06-02）：根因 A 確認、根因 B 非 binding；spot 仍 CAGR −1.0/DA 0.50。見 `btcusdt_1min_spot_oq34/`（L-SPOT01）。降曝險/sizing/leverage 軸永久封死。**
- 全局決策（origin L-MO14 §5）：解除 leverage 紅線 / 換低波動標的 / 接受負結果結案——三者皆涉及鬆動既有紅線或換標的，待用戶定奪。

## 可重用資產

oracle DP（`tools/mcts_oracle/dp_solver.py` + `run_full_scale.py` + `oracle_analyzer_{1d,4h}.py` + `oracle_mi_tf.py` 泛化 TF 探針）、
aux head（`modules/{aux_value_head,maskable_ppo_with_aux,buffers}.py`，flag-gated）、
HTF cache pipeline（`tools/make_htf_cache.py` + `4HOUR`/`6HOUR`/`12HOUR` kline_freq）、
V4 processor（`realtime_dataprocessor_v4.py` + signed/Ehlers/Spectral/Wavelet 家族，flag-gated）。任何 Tier 1/2 方向可直接接。

## 新增 Lesson（baseline.md diff）

§C-5：origin L-MO12（V4 頻域特徵 1MIN NoGo）、L-MO13（完整 cross-TF oracle-MI 曲線）、L-MO14（Path B 6H/12H/1D B1 NoGo）；local 順延 L-MO15（4H dichotomy）、L-MO16（子專案結案 capstone）。§D #10 狀態 → CLOSED（Phase 2 + Path B 皆 NoGo）。
