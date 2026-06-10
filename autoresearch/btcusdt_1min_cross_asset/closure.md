# Closure — btcusdt_1min cross_asset

> **Status: WIP（開 2026-06-09）**。承接 `mcts_v5_bigwindow`：單一標的 OHLCV 方向 NoGo，cross-sectional
> 橫斷面為第一個真實新訊號。本 campaign 把它推過成本牆。詳述全在 `reports/`，本檔只留骨架。

## 硬 gate（P-METHO-01，未過禁進 Phase B）

MI_LB ≥ ~0.1 **或** augmented+gate τ≈0.7 穩健 net>0（cov>10%、跨 fold IQR 不跨 0）。

## Phase A 結果（離線 gate，單變因；reorder：先裁決 alpha vs beta 再擴 universe）

| trial | 變因 | MI_LB lift | net@τ0.7 | cov | decision |
|---|---|---|---|---|---|
| null | time-shuffle（破壞對齊） | −0.0085 歸零 | — | — | Keep（真，非 artifact） |
| A2 | beta-adjusted 殘差 | +0.0208≈raw, IQR↓ | −1.39 | 0.157 | Keep（真 alpha，非 beta） |
| A1 | universe core5→9+live-mask | +0.0192 略降 | −0.77 | 0.123 | Noise（稀釋 alpha） |
| A3 | per-symbol lead-lag | +0.0222≈A2 | −0.87 | 0.173 | Saturate（basket 已捕捉） |
| cost | decoupled maker(2bps) | — | **+0.27**（τ0.6 +1.07） | 0.157 | Keep（conditional GO） |
| A4 | 橫斷面 flow/vol | — | — | — | ⏸（低優先） |

## 終態結論（截至 2026-06-10，cost gate-robustness 確證中）

1. **cross-asset = 真 idiosyncratic alpha**（null 過 lift 需對齊；A2 剔 beta lift 完整存活+更穩）——
   **非巧合、非 market-beta、非模型 artifact**（裁決 reports/cs_null + cs_002）。
2. **特徵工程軸飽和**：universe / beta-adj / lead-lag 三軸收斂於 MI_LB lift ~+0.021、taker net ~−1
   （reports/cs_001 + cs_003）。binding constraint = **cost**。
3. **cost decoupled = conditional GO**：augmented τ0.7 net −1.39(7bps)→−0.51(4bps)→**+0.27(2bps)**，
   breakeven ~3bps；baseline 在 maker 仍負 → 翻正純來自 cross-asset alpha（saga 首次 net>0）。
   **caveat**：IQR 可能跨 0（per-fold 確證中）+ maker 成交理想化（net 為上界）。（reports/cs_cost）

## Open threads

- gate-robustness run（per-fold + exec 0.0002/0.0003）確證 maker net>0 是否 4/4 fold 穩健 → 定 GO/結案。
- 若 robust：Phase B（v5+CS obs / window60 / d128 / maker cost / bounded reward + abstention）。
- 若否：結案 conditional，轉外圈資料（order book L2 / on-chain，Tier 1）。

## baseline.md diff（已寫入 §B/§C，見 L-CA01~03）

## 可重用資產

- `tools/mcts_oracle/{cross_sectional_probe,confidence_gate_xsec}.py` flags：`--universe` / `--cs-live-mask` /
  `--cs-residualize`（beta 殘差）/ `--cs-shuffle-offset`（null）/ `--cs-per-symbol-lag` / `--exec-cost`（成本解耦）/
  `--out-dir` + per-fold net logging。預設皆等價舊行為。

相關：`../btcusdt_1min_mcts_v5_bigwindow/closure.md`。
