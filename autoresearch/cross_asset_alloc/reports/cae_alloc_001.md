# cae_alloc_001 — Stage A1（supervised 臂）：Path A k=1 單倉輪動

## 1. 觸發 / 假設

Stage A1 supervised：GBDT（HistGradientBoostingRegressor）以 {趨勢強度, 波動, cross-sectional 排名}
預測下期方向化風險調整報酬，做 top-k 單倉輪動，valid 比 **equal-weight（主 gate，用戶裁示）**。

工具：`tools/universal_probe/alloc_a1_supervised.py`。池 34、載體 TSMOM L=120/H=20、union 日曆每 H=20
rebalance、equity long_only / crypto long_short、成本 crypto 2bps / equity 10bps。

> P-RL-10 / P-METHO-01 對齊：本臂即「先論證 selection edge 存在」的 powered 離線 gate——
> 在投入昂貴 RL 前，先用 cheap supervised 量 selection 訊號是否存在。

## 2. 結果（cae_alloc_001_a1_supervised.tsv，valid）

| split | k | model | null p50 | null p95 | model %ile | **equal(主gate)** | perfect(上界) |
|---|---|---|---|---|---|---|---|
| A | 1 | +0.191 | +0.260 | +1.093 | 42% | +0.497 | +3.109 |
| A | 3 | +0.427 | +0.369 | +0.917 | 56% | +0.497 | +3.699 |
| A | 5 | +0.529 | +0.434 | +0.822 | 65% | **+0.497** | +3.121 |
| B | 1 | +0.814 | +0.495 | +1.552 | 71% | +1.000 | +3.405 |
| B | 3 | +1.004 | +0.767 | +1.532 | 71% | **+1.000** | +4.475 |
| B | 5 | +0.867 | +0.820 | +1.448 | 54% | +1.000 | +4.344 |

## 3. 判讀

1. **主 gate（vs equal-weight）= FAIL（兩切法）。**
   - A：最佳 model k=5 +0.529 vs equal +0.497 → Δ+0.032，遠在 seed/抽樣噪音內（null p95 已達 0.82）。
   - B：最佳 model k=3 +1.004 vs equal +1.000 → Δ+0.004，死平。
   - 集中（k=1/3/5）最好也只追平 diversified equal-weight，從未顯著超越。
2. **訊號 gate（vs random null）= 弱且跨切法不一致。**
   - A：model 落 42–65 %ile（k=1 甚至 < null 中位）→ 幾乎無 selection power。
   - B：k=1/3 達 71 %ile（有些 power），但 k=5 掉到 54 %ile。A↔B 不一致 → regime 依賴、不穩健。
3. **perfect-foresight = +3.1~4.5**：同集中度的理論上界巨大，但 model 幾乎沒捕捉到（如 A k=1 model 0.191
   vs perfect 3.109）。**訊號 ex-post 存在、但 {strength,vol,rank} 預測不出來**——saga 反覆出現的同一根因
   （[[project-cross-asset-equity-closure]] G2 NoGo、[[project-ohlcv-composite-ic-ceiling]]）。

## 4. 決策

`GateFail`。supervised 選股配置在兩種 frozen 切法皆**未顯著贏 equal-weight**，對 null 的 selection power
弱且不一致。與整個 saga「ML 不勝啟發式」結論同向。Path A 的「智慧選股」假設在 supervised（powered）層級即被否證。

## 5. 對 RL 臂的意涵（待用戶裁示）

supervised 是 selection 訊號是否存在的**便宜且 powered** 測試。它顯示 model ≈ equal ≈ random。
RL（PPO + MultiTargetEnv multi_long）最佳化的是**同一組** observation→selection 映射，但變異更大、且帶 saga
已記錄的 always-hold collapse 失效模式（[[project-network3-regression]] / L-D12）。先驗：RL 亦難過 equal-weight gate。
**建議**：在投入「34 標的 processed npy 建置 + 多小時 PPO（且用戶預期需多輪調 reward）」前，先確認是否值得；
或直接記 A1 NoGo、跳至 Path B（組合權重，分散保留 → 對 equal-weight 才有結構性勝算）。
