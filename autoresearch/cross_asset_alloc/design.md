# cross_asset_alloc — Campaign 設計

> 分支 `exp/cross-asset-alloc`（從 autoresearch）。全離線 npy-first，複用 `tools/universal_probe/`。
> 承接 [cross_asset_equity closure](../cross_asset_equity/closure.md)：固定等權 + vol-parity 已近最佳化上界，
> 本 campaign 測「**模型能否打贏啟發式『配置』**」。

## 核心問題

方向維持零參數 TSMOM 規則（saga + cae G2 已證 ML 不勝**方向**）。模型只決定**配置**
（capital allocation across per-asset strategies）：能否學一個
`{趨勢強度, 波動, cross-sectional 排名} → 權重` 函數，打贏啟發式配置？

## 池與載體（承襲 cae 口徑）

- **池 = 34 標的**：25 美股（long_only，依 cae_006）+ 9 crypto（long_short）。保留 cae G1 的 5 檔負 edge 美股
  輸家（HPQ/INTC/TXN/IBM/ADI）破 survivorship 記憶——配置層必須能在含輸家的池裡運作。
- **載體**：零參數 TSMOM，L=120 / H=20（與 cae g3 共同日線載體一致），per-asset net 日報酬。
- **成本** per-side：crypto 2bps（maker）、equity 10bps（cae closure 保守口徑，已證不 binding）。
- **kline_freq = 1day**。

## Stage 0 切分（已固定，frozen test）

joint 期 2018-01-01 →（crypto 有意義介入起點）。兩種切法當 ablation：

| split | train | valid | test（frozen） |
|---|---|---|---|
| **A**（primary） | 2018→2021-12-31 | 2022→2023-12-31（含 2022 熊市） | 2024-01-01→ |
| **B**（ablation） | 2018→2022-12-31 | 2023→2024-06-30 | 2024-07-01→ |

## Benchmark（Stage 0 已量；見 cae_alloc_000）

> **主對手定義（2026-06-16 用戶裁示）**：Stage 0 證 vol-parity 為池中最弱合理 benchmark，
> equal-weight 才是真正難打的啟發式。**後續每個 gate 以 equal-weight 為主 gate**（valid 須顯著 >
> equal-weight 才往下），vol-parity 降為次要參考。

| benchmark | 角色 | 定義 |
|---|---|---|
| equal_weight | **主 gate（裁示）** | w_i = 1/N_avail |
| vol_parity_wf | 次要參考 | w_i ∝ 1/σ_{trailing 60d, shift1}（walk-forward 可實作） |
| random_null | 地板 | Dirichlet 靜態權重 × 2000 → Sharpe 分佈（p5/p50/p95/max） |
| ex_post_optimal | 上界 | 該 split in-sample max-Sharpe simplex 權重（含 look-ahead） |

## Gate 序列

每關 valid 須贏 benchmark 才往下；test 只在最後對贏家評一次。

- **Stage 0** 基準 + 切分（✅ 完成）
- **Stage A1** Path A（序列單倉輪動 k=1，MultiTargetEnv + MaskablePPO）固定方向：supervised ∥ RL → GATE
- **Stage A2** Path A 開放方向（multi_longShort）→ 前置硬 gate：短訓 + trade-log 驗證 conditional mask 正確性
- **Stage B1** Path B（組合權重，新建 allocator）固定方向：supervised ∥ RL
- **Stage B2** Path B 開放方向
- **Final** 凍結 test 只評一次

## 誠實先驗

- 預期多數 cell NoGo；價值 = 用乾淨 test 把「模型配置 vs 啟發式」問清楚 + 補 saga 最大的洞（frozen test）。
- RL reward 需多次迭代調整（用戶提醒）。
- survivorship：池仍為今日存活集合，隨機子集只破「記憶特定贏家」不破「池本身偏誤」。
- 模型 ∥ 對照：supervised（GBDT/XGB 預測下期風險調整報酬 → 配權）∥ RL（PPO），並行對照。
