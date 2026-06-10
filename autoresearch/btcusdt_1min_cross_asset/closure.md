# Closure — btcusdt_1min cross_asset

> **Status: CLOSED（2026-06-10）— cross-asset = 真 idiosyncratic alpha 但經濟上 sub-economic（effectively NoGo）**。
> 承接 `mcts_v5_bigwindow`：單一標的 OHLCV 方向 NoGo，cross-sectional 橫斷面為第一個真實新訊號。本 campaign
> 確證其為真 alpha（非巧合/beta/artifact），但 net>0 僅存在於 maker≤2.5bps + 零逆選擇的刀鋒，+1bp 即翻負 →
> 不投 Phase B。詳述全在 `reports/`，本檔只留骨架。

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
3. **cost decoupled → effectively NoGo（gate-robustness 確證）**：augmented τ0.6 net −5.55(7bps)→**+1.07(2bps,
   4/4 fold ROBUST, cov 0.48)**，純 maker 費+完美成交下穩健過 gate（saga 首次）。**但 +1bp 逆選擇折讓(3bps)即翻
   2/4 中位數負(−0.27)**。breakeven ~2.5bps、零逆選擇容忍度；1-min 方向限價單必帶逆選擇 → 實務 sub-economic。
   （reports/cs_cost §7）

## 結案 verdict

cross-asset 橫斷面 = **真 idiosyncratic alpha**（null+beta-adj 確證，非巧合/beta/artifact），但**經濟上結構性
sub-economic**：taker net 深負；net>0 僅存於 maker≤2.5bps+零逆選擇刀鋒，+1bp 即翻負。RL 無法改善執行成本、
且 saga 所有 RL 在更寬鬆假設下皆 collapse → **不投 Phase B**。**唯一可能前進方向 = 更強訊號源（外圈資料：
order book L2 / on-chain），把 edge 從刀鋒抬到有逆選擇緩衝的量級；仍先過離線 gate。**

## baseline.md diff（已寫入 §B/§C/§D + 第五次修訂，見 L-CA01~03）

## 可重用資產

- `tools/mcts_oracle/{cross_sectional_probe,confidence_gate_xsec}.py` flags：`--universe` / `--cs-live-mask` /
  `--cs-residualize`（beta 殘差）/ `--cs-shuffle-offset`（null）/ `--cs-per-symbol-lag` / `--exec-cost`（成本解耦）/
  `--out-dir` + per-fold net logging。預設皆等價舊行為。

相關：`../btcusdt_1min_mcts_v5_bigwindow/closure.md`。
