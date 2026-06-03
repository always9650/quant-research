# Closure — mcts_oracle 子專案（含 Path B 高 TF Campaign：4H + 6H/12H/1D）

> **Status: CLOSED — 結構性 NoGo**（2026-06-02）。合併留存於 `autoresearch_mcts_oracle`。
> 整合兩條平行 Path B 研究：local（`exp/btc-htf-pivot`，4H）+ origin（V4 頻域特徵 / 完整 cross-TF MI / 6H/12H/1D B1 sweep）。
> 涵蓋 Phase 1（離線 DP 求 V*）→ Phase 2'(a/b/c)（訊號層）→ Phase 2（aux head）→ Phase 3 路徑 B（高 TF pivot，全 TF sweep）。

## 終態結論

**Oracle V* 存在（Sharpe 16–24）但 RL 在 leverage-50 約束下跨所有 TF / reward / feature 版本皆不可達。** 兩個 root cause 並存：

- **A — observation 缺訊號**：oracle features-MI 完整跨 TF 曲線（L-MO13）**1MIN 0.0135 → 4h 0.024 → 6h 0.039 → 12h 0.055 → 1D 0.059**，單調上升但**絕對值全遠 << 重建門檻 0.3**（12h 才首次過 0.05 Go 門檻，但 n_valid 957 樣本不足）。監督上限佐證：phase2b joint GBM（V3+MTF 全特徵）= 52.68% vs majority 51.25% = **僅 +1.43pp**（L-MO16），連純監督方向分類器都幾乎打不贏隨機。
- **B — leverage-50 清算尾部 × 弱 edge = 負 EV**：origin Path B B1（L-MO14）**證偽 phase3「高 TF 繞過清算尾部」假設**——清算尾部是 **leverage 驅動非 TF 驅動**（50× → exposure 42.5× → 單 bar ~2.35% 逆行即清算；BTC 6H/12H/1D 單 bar 振幅常 > 2%）。

> **A vs B 尚未 disambiguate**：OQ-34 spot（無清算）實驗為決定性實驗，尚未執行。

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
| **1（建議主投）** | 新資料模態。**免費 Binance 路徑已窮盡（L-MO19，見下補充）**——basis + taker order-flow 皆未過 gate；OI/真L2 免費不可得。剩餘 = **付費歷史檔**（L2: Tardis/Kaiko/CoinAPI；OI/on-chain: Glassnode/CryptoQuant/Coinglass）；或 cross-asset（BTC.D, DXY，未測）| 取得後重用 `{basis,taker_flow}_oracle_gate.py` 換 parquet 即測，過 ~0.1 才進 RL |
| **2** | 換賽局：Spot（無清算）隔離 root cause A vs B（= OQ-34 決定性實驗）；或 pivot `tw_stock`（系統原生場景）| 便宜 config 變更 |
| **3（需鬆動紅線）** | 解除 leverage 紅線（leverage ∈ {1,2,5}，唯一能移除清算尾部者）或 `position_ratio` 0.85→0.2 sizing probe | leverage 解除需用戶定奪；sizing MI 極低預期幫助有限 |

## Open Threads

- ~~OQ-26：Binance Vision OI 5min hist oracle-MI~~ **【RESOLVED 2026-06-03，L-MO19】OI 歷史免費不可得**（REST 30 天 retention + `data.binance.vision` 沙箱封鎖 + API key 不解鎖端點層級限制）。需付費檔（Glassnode/CryptoQuant/Coinglass）。
- OQ-31：多標的（BTC+ETH+…）1D/12H 合併能否在高 MI 下補足樣本量？（origin L-MO13 建議）
- OQ-34：spot（無清算）下弱 edge 是否獲利？= root cause A vs B 的決定性實驗（Tier 2）
- 全局決策（origin L-MO14 §5）：解除 leverage 紅線 / 換低波動標的 / 接受負結果結案——三者皆涉及鬆動既有紅線或換標的，待用戶定奪。

## 結案後補充（2026-06-03，使用者提問驅動 follow-up，皆 Layer-1，未進 RL）

1. **頻域視窗/尺度三路全 NoGo（L-MO17）**：rFFT W 256→2048、wavelet J 4→8、多尺度週期 daily/weekly + cycle-drift 皆 marginal/無向/MI≈0，皆 < 1MIN ceiling 0.0577，敗給 signed ATRNormReturn(0.038)。「拉長視窗間接代替 kline_freq」假設否證——換 W 不換 target，拿不到 resample 紅利。
2. **版本 × resample TF 矩陣（L-MO18）**：1MIN 四版本 v2=v3=v3_mtf=v4 全 0.0577——**broadcast/v4 不抬升部署 TF 方向 ceiling**；max|IC| 由 TF 軸決定非版本軸。
3. **Tier-1 外部模態 gate（L-MO19）**：basis（oracle-MI 0.0004）、taker order-flow（0.0020，「L2 imbalance」免費最佳替代）皆未過 gate。**免費 Binance 模態窮盡** → Tier-1 改 roadmap（見上）。
   報告：`feature_diag/btcusdt_1min/window_and_version_tf_ic_mi.md`、`reports/tier1_external_modality_gate.md`。

## 可重用資產

oracle DP（`tools/mcts_oracle/dp_solver.py` + `run_full_scale.py` + `oracle_analyzer_{1d,4h}.py` + `oracle_mi_tf.py` 泛化 TF 探針）、
aux head（`modules/{aux_value_head,maskable_ppo_with_aux,buffers}.py`，flag-gated）、
HTF cache pipeline（`tools/make_htf_cache.py` + `4HOUR`/`6HOUR`/`12HOUR` kline_freq）、
V4 processor（`realtime_dataprocessor_v4.py` + signed/Ehlers/Spectral/Wavelet 家族，flag-gated）。任何 Tier 1/2 方向可直接接。

## 新增 Lesson（baseline.md diff）

§C-5：origin L-MO12（V4 頻域特徵 1MIN NoGo）、L-MO13（完整 cross-TF oracle-MI 曲線）、L-MO14（Path B 6H/12H/1D B1 NoGo）；local 順延 L-MO15（4H dichotomy）、L-MO16（子專案結案 capstone）。§D #10 狀態 → CLOSED（Phase 2 + Path B 皆 NoGo）。
結案後 follow-up（2026-06-03）：L-MO17（頻域視窗/尺度 NoGo）、L-MO18（版本×TF 矩陣：訊號住 TF 軸）、L-MO19（Tier-1 免費模態 basis+order-flow NoGo，免費路徑窮盡）。
