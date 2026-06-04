# spot_001 — OQ-34 Spot 決定性實驗結果

> Status: **PASS gate（決定性）— 根因 A 確認**（2026-06-02）
> Config: `configs/btcusdt_1min_spot.yaml` · PID 17931 · 進度 ~1M/3M 步時定論（6 eval 點磐石穩定）
> 對照組：standing baseline fix_data Trial 002（perp 50×，$1990 終態 CAGR≤0）
> 設計與判準見 [gate.md](../gate.md)。

## 1. 結論一句話

**移除 leverage 清算尾部（spot, leverage=1）後，BTC 1MIN 策略仍全損（CAGR=−1.0）。**
失敗模式從 perp 的「清算懸崖」變為 spot 的「無 edge 過度交易放血至破產門檻」，但終態 CAGR 相同。
→ **根因 B（leverage 清算尾部）不是 binding constraint；根因 A（observation 缺方向 edge）才是。**

## 2. 數據（eval_on_valid_set，6 個 eval 點 / 步 163,840–983,040）

| 指標 | 全程範圍 | 判讀 |
|---|---|---|
| **CAGR** | −1.0（6/6 點全等） | 全損，零變異 |
| **Directional Accuracy h30** | 0.497–0.503 | **= 隨機硬幣，跨 1M 步零趨勢零變異 → 結構性無方向 edge** |
| **Win Rate** | 0.501–0.519 | 僅略高於隨機，不足以蓋過交易成本 |
| **Total Trades** | 1914–1974 | **非 always-hold**（大量交易；§5 L-V01 防呆不適用） |
| **total_assets** | $1998–2000 | 跌至 bankruptcy_threshold $2000（−80%） |
| **Max Drawdown** | 0.80 | — |
| **Sortino/Sharpe** | −53 ~ −141 | 深度負 |

訓練端對照：`rollout/ep_rew_mean` 由 +3.6 一路爬到 +288（sortino 整形獎勵），但同期 eval CAGR
**恆為 −1.0** → **reward 與真實 EV 完全解耦**：越優化 sortino 獎勵，policy 越過度交易，eval 仍 −1.0。
（critic 健康：EV 0.42、value_loss 0.045、熵未崩——證明失敗不在 RL 訓練層，而在訊號層。）

## 3. Gate.md §4 判定

| 防呆/分支 | 結果 |
|---|---|
| §5 always-hold（L-V01）？ | **否**（Trades≈1942，TotAssets 未鎖 $10000）→ 乾淨交易結果，非 sortino artifact |
| 清算？ | **否**（leverage=1、margin_ratio=0，P_liq=0） |
| **§4 中間分支：CAGR≤0 + Trades>0 + WR≈0.50** | **命中 → 根因 A（弱 edge）確認** |

## 4. 與既有證據鏈一致性（互相佐證）

| 來源 | 曝險 | DA / 結果 | 一致性 |
|---|---|---|---|
| perp 50× baseline | 42.5× | $1990 清算終態 | — |
| combined_v2 PR=0.5 | 25× | DA 0.732 但 CAGR=0 | 降曝險改善方向清晰度但不救 CAGR |
| nocost cost=0 | 42.5× | 過度交易 2321、CAGR≤0（L-NC01）| cost 是放大器非 root cause |
| **spot（本實驗）** | **0.85×（無清算）** | **DA 0.50、CAGR −1.0** | **端點確認：移除清算仍全損 = 根因 A** |
| mcts_oracle | — | oracle-MI<<0.3、GBM +1.43pp | 監督上限亦證 edge 不在現有 observation |

整條降曝險曲線（42.5×→25×→0.85× spot）終點一致：**曝險不是 edge 來源，observation 缺 edge 才是。**

## 5. 決策與後續

- **降曝險 / position sizing / leverage 軸 → 永久封死**（spot 端點已證；再調 sizing/leverage 只會同質 NoGo）。
- **唯一出路 = 新資料模態**（mcts_oracle closure Tier 1）：先過離線 oracle-MI gate（~0.1）再投 RL。
  當前 Kronos forecast-as-feature campaign 即此方向（IC/MI gate 進行中）。
- 新 Lesson：**L-SPOT01**（已整合進 [baseline.md](../../baseline.md) §C-5 + §B 飽和軸 + §D #13，2026-06-04）。

## 6. 備註

- 結論在 ~1M/3M 步、6 eval 點全等時即穩固（DA 0.50 為硬幣，無 latent edge 待 3M 顯現）。
  訓練續跑至 3M 僅供完整 archive，結論不依賴之。
- 主信號採 `eval_on_valid_set/*`（非 standalone `--mode evaluate` trade_log，memory:
  standalone_eval_homogeneity）；L-D09 風險低（spot 無清算後 Sharpe 不被稀疏報酬污染）。

## 7. 3M 完成確認 + 後期 always-hold collapse / dichotomy

**3M 訓練完成（2026-06-03，18 eval 點）。** 後期出現熵衰減相變，完整重現 mcts_oracle
L-MO15「always-hold ↔ trade-lose dichotomy」——根因 A 不變、反而更完整：

| 階段 | 步數 | 模式 | CAGR | Trades | total_assets | DA h30 | Sortino |
|---|---|---|---|---|---|---|---|
| 前期 13 eval | 163K–2,130K | **trade-lose** | −1.0 | ~1900–2194 | $2000（破產門檻） | 0.50（隨機） | −53 ~ −141 |
| 後期 5 eval | 2,294K–2,949K | **always-hold** | 1.881 | **0** | **$39940**（5 點完全相同） | 1.0（退化） | 2.275 |

- **相變點 ~2.29M 步**：policy 熵衰減崩到完全不交易，並穩定持有至 3M（5 個 eval 點 $39940 逐位相同 = 確定性 buy-and-hold）。
- **$39940 是純 BTC beta，非 alpha**：valid 期 BTC 走多，閉眼持有即得此值（0.85× exposure × BTC 漲幅），**零觀測訊號需求、一塊磚頭也辦得到**。DA=1.0 / Sortino 2.275 皆為「無 sell 決策」的退化 artifact（L-V01）。
- **兩態都不需要 edge**：trade-lose（DA 0.50 無 timing → 成本放血）、always-hold（純 beta）。真 alpha 應以 timing 打贏 buy-hold，但本策略一交易 DA 就回 0.50 → **observation 缺方向 edge（根因 A）再次確認**。
- **L-V01 best_model 陷阱應驗**：存檔 best_model = `BestTraining_1_Sortino_Ratio_2.275_timesteps_2293760` = 退化 0-trade buy-hold（Sortino 2.275 勝過所有 trade-lose 負值）。印證 sortino metric 在無 edge 場景會選中閉眼持有；對齊 memory `sortino_metric_pairing` / L-V01。

> **總結**：3M 完整證據鏈下，spot（無清算）既無法靠交易獲利（trade-lose）、其唯一「獲利」是無技巧的 BTC beta（always-hold）。**根因 A 終局確認；降曝險/sizing/leverage 軸永久封死；唯一出路 = 新資料模態（先過離線 oracle-MI gate）。**
