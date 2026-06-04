# Closure — obs_edge 子專案（BTC 1MIN observation 方向 edge 追查）

> **Status: CLOSED — NoGo（2026-06-03）。** 留存於 `autoresearch_mcts_oracle` 分支。
> 起源：`mcts_oracle` 結案（L-MO16）確立 root cause A = observation 缺方向 edge（features-MI << 0.3 重建門檻）。
> 本子專案（使用者提問驅動）窮盡兩條補 edge 路徑——**換特徵表徵**（頻域/視窗/版本）與**換資料模態**（外部 Binance）——**全 Layer-1，未進 RL**。

## 終態結論

**無任何特徵表徵或免費外部模態能把 1MIN observation 的方向訊號推過 gate。** 三條線一致 NoGo：

- **A 頻域視窗/尺度（L-MO17）**：拉長 rFFT W（256→2048，0.0050→0.0121）、加深 wavelet J（4→8，最淺 D1 0.0269 反最強）、多尺度週期 daily/weekly + cycle-drift（最強 0.0162）皆 marginal/無向/MI≈0，**皆 < 1MIN ceiling 0.0577**，敗給 signed `ATRNormReturn`(0.038)。**「拉長視窗間接代替 kline_freq」假設否證**：換 W 不換 target，拿不到 resample 紅利；根因=缺方向非缺頻率解析度。
- **B 版本 × resample TF（L-MO18）**：1MIN 四版本 v2=v3=v3_mtf=v4 全 0.0577——**broadcast/v4 不抬升部署 TF 的方向 ceiling**；max|IC| **由 TF 軸決定，非版本軸**；版本增量僅在高 TF 的 MI/n_strong 顯現。
- **C Tier-1 外部模態（L-MO19）**：此環境可免費全歷史取得者僅 basis 與 taker order-flow——**basis** oracle-MI 0.0004（funding 冗餘 L-MO10 一致）、**taker order-flow**（「L2 imbalance」免費最佳替代）oracle-MI 0.0020，fwd-IC 皆 < 0.0577，**雙雙 NoGo**。能帶更多訊號的真 L2 / OI **免費不可得**（端點 30 天 retention + `data.binance.vision` 沙箱封鎖 + API key 不解鎖歷史）。

→ 與 mcts_oracle L-MO16 **完全收斂**：訊號住「取樣 TF 軸」，不住「特徵變換軸 / 免費模態軸」。

## 飽和軸

- 頻域視窗長度（W 256–2048）、wavelet 尺度（J 4–8）、多尺度週期 window（daily/weekly）+ cycle-drift。
- Processor 版本（v2/v3/v3_mtf/v4 在固定 TF 等價）。
- 免費外部模態（basis / order-flow / funding 皆冗餘或弱）。

## 結案後 Roadmap（承接 mcts_oracle Tier 1）

| 方向 | 硬 gate / 備註 |
|---|---|
| **付費歷史檔（唯一未排除）** | L2/order-book: Tardis.dev / Kaiko / CoinAPI；OI/on-chain: Glassnode / CryptoQuant / Coinglass。取得後丟進現成 gate 範本（換 parquet 即測），**過 oracle-MI ~0.1 才進 RL** |
| cross-asset（未測） | BTC.D / DXY / ETH 相關性，免費可得，可先補測 |
| 換賽局 / 鬆紅線 | **OQ-34 spot ✅ 已執行（L-SPOT01）→ 根因 A 確認、降曝險/sizing/leverage 軸永久封死**；剩餘 = pivot `tw_stock` 或解除 leverage 紅線——待使用者定奪 |

## Open Threads

- 付費 L2/OI 資料源採購決策（使用者）——免費路徑已窮盡。
- cross-asset modality（BTC.D/DXY/ETH）免費可得但尚未過 gate（低成本，可續）。
- ~~OQ-34 spot 無清算實驗（cross-ref mcts_oracle closure，root cause A vs B）。~~ **✅ 已執行（2026-06-02，L-SPOT01）：根因 A 確認、根因 B 非 binding；spot 仍 CAGR −1.0/DA 0.50。見 `../btcusdt_1min_spot_oq34/`。**

## 可重用資產

- `tools/external_data/binance_capability_probe.py`：模態取得能力 + 歷史深度盤點（dotenv 載 key，值不外洩）。
- `tools/external_data/binance_collector.py`：`fetch_premium_index`（basis）+ `fetch_spot_klines_taker`（order-flow）全歷史分頁 fetcher。
- `tools/feature_diagnostics/{basis,taker_flow}_oracle_gate.py`：**oracle-MI gate 範本**，換 parquet 即可測任何新模態。
- `tools/mcts_oracle/multi_tf_processor_version_ic.py`：版本 × TF IC/MI 矩陣。
- `tools/feature_diagnostics/multi_scale_cycle_probe.py` + `spectral_features.py` flag-gated cycle-drift（預設關）。
- 數據：`feature_diag/btcusdt_1min/{window_and_version_tf_ic_mi.md, version_x_tf_ic_mi.tsv, v4_window_sweep_ic.tsv, multi_scale_cycle_ic_mi.tsv, basis_oracle_gate.tsv, taker_flow_oracle_gate.tsv}`。

## 新增 Lesson（baseline.md diff）

§C-5：L-MO17（頻域視窗/尺度三路 NoGo）、L-MO18（版本×TF 矩陣：訊號住 TF 軸）、L-MO19（Tier-1 免費模態 basis+order-flow NoGo，免費路徑窮盡）。
