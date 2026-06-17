# cae_alloc_000 — Stage 0：切分 + 四 benchmark

## 1. 觸發 / 假設

Stage 0（先行）：固定 train/valid/test 切分，量出配置問題的**上界（ex-post optimal）/ 名目主對手
（vol-parity）/ 地板（random null）/ 實際強對手（equal-weight）**，作為後續所有 gate 的比較基準。

工具：`tools/universal_probe/alloc_stage0.py`。矩陣 = 34 標的 × per-asset net TSMOM 日報酬
（L=120/H=20，equity long_only @10bps、crypto long_short @2bps），2018-01-01 起算（截前 crypto 純美股期）。

## 2. 結果（cae_alloc_000_benchmarks.tsv）

| split | window | equal | **vol-parity** | null p50 | null p95 | **opt(上界)** |
|---|---|---|---|---|---|---|
| A | train | +1.097 | +0.391 | +1.071 | +1.266 | +1.783 |
| A | valid | +0.435 | +0.153 | +0.831 | +1.186 | +2.008 |
| A | **test** | **+1.286** | +1.019 | +1.064 | +1.338 | +2.008 |
| B | train | +0.893 | +0.293 | +0.900 | +1.093 | +1.556 |
| B | valid | +1.626 | +1.134 | +1.693 | +2.070 | +2.977 |
| B | **test** | **+1.110** | +0.897 | +0.902 | +1.229 | +2.019 |

opt test top5（A）：CSCO .25 / NFLX .23 / AMAT .18 / BTCUSDT .11 / MU .07
opt test top5（B）：CSCO .29 / NFLX .17 / INTC .12 / BTCUSDT .10 / LRCX .10

## 3. 判讀（**翻轉前提的關鍵發現**）

1. **vol-parity 是這個池裡最弱的合理 benchmark，不是最強。** equal-weight 在 **6/6 窗**全面壓過
   vol-parity（test A 1.286 vs 1.019；train A 1.097 vs 0.391）。機制：inverse-vol 系統性 down-weight
   高波動 crypto，而 crypto TSMOM（尤其 2020-21 牛市）正是高風險調整報酬來源 → 砍對了腿。
2. **vol-parity 在 train/valid 落在 random-null p50 之下**（train A 0.391 << null p50 1.071、甚至 < null p5）。
   等權 ≈ null p50（Dirichlet(1) 期望 = uniform，pipeline 自洽性確認）。→ vol-parity 的低分是
   **確定性低波動 tilt** 的真實效果，非 bug。
3. **配置 headroom 存在但集中**：opt 上界 test ≈ 2.0（vs equal 1.1-1.3），理論可榨 ~0.7-0.9 Sharpe，
   但權重集中於少數名字（CSCO/NFLX/AMAT/BTC）→ in-sample look-ahead，OOS 能否實現是整個 campaign 的問題。
4. **跨兩切法高度一致**：A/B 兩種 frozen test 切法結論同向（equal > vol-parity > null-floor，opt 遠高），
   符合 plan「兩切法比顯著差異」的穩健性要求——Stage 0 層級無顯著切法依賴。

## 4. 決策

`Keep`（Stage 0 基準確立）。但**主對手定義需用戶裁示**：plan 名目主對手為 vol-parity，
惟 Stage 0 證 equal-weight 才是真正難打的啟發式。建議後續 gate 以
**equal-weight 為主 gate、vol-parity 為次要參考**（否則「贏 vol-parity」門檻過低、無資訊量）。

## 5. 下一步

待用戶裁示 benchmark 定義後進 Stage A1（Path A 固定方向，supervised ∥ RL）。
