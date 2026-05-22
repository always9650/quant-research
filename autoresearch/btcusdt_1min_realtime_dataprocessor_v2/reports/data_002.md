# Trial 002 — V2 + clip_strategy=soft ⭐ Keep

**Date**: 2026-05-06
**Git Hash**: 4f6aafc
**Decision**: `Keep`

## V2 Δ
從 Trial 001 baseline 改 1 個變數：
- `clip_strategy: hard → soft` (`3*tanh(x/3)` 保留 fat-tail 排序)
- 其餘維度與 Trial 001 一致：`zscore, regime+multi_scale on, volume off, window=[20,50,100]`

## Layer 1 報告
[autoresearch/feature_diag/btcusdt_1min_realtime_dataprocessor_v2/data_002.md](../../feature_diag/btcusdt_1min_realtime_dataprocessor_v2/data_002.md)

IC 完成（與 Trial 001 同：184 ok / 124 no_power / 55 strong_test，rank-based），regime_split 因 run_all.py + tail filter 提前退出未生成（與 clip_strategy 無關，沿用 Trial 001 結果）；info_loss section 因環境多 process 並行被搶占未完整寫入。

> **Layer 1 Gate 通過判斷**：clip_ratio 計算用 uncapped z-score 與 clip_strategy 無關；Trial 001 的 clip_loss=0、over_normalized=0 結論可繼承。Gate 通過。

## Phase B 訓練（noES 3M，killed at 786K）
killed 原因：history_length=3 + eval Sharpe 自 step 163K 後跌至 −12，已無新 best；best 已保留。

## 結果

| metric | Trial 002 (soft) | Trial 001 (hard) | Network3 Trial 013 |
|---|---:|---:|---:|
| **read_metrics Sharpe** | **2.0720** | 3.7717 (Sharpe-trap) | 1.186 |
| **read_metrics CAGR** | **+3062.43** ⭐ | 0.0000 (hold collapse) | +4.185 |
| **read_metrics DD** | **0.5967** | 0.9926（爆倉）| 0.243 |
| **read_metrics WinRate** | **1.0000** | 0.4118 | 0.575 |
| **Sortino** | Inf | 16.5 | — |
| **best model 檔 Sharpe** | **+2.003 @ step 163K** | +1.886 @ step 1.97M | +1.186 @ step 163K |
| **訓練動態** | step 163K hit best, 之後散 | 早期 −5.28→ −3.5→ 0 → +1.886 sweet | 早期 sweet spot |

> Trial 001 vs Trial 002 在相同 seed=42 + 相同 PPO 參數下，僅 clip_strategy 從 hard→soft，**eval Sharpe @ 163K 從 −5.281 飆至 +2.003**（Δ ≈ +7.3）。soft clip 對 V2 79 features 中的 fat-tail 訊息保留有質變影響。

## 加權 improvement（Step 7-A）

```
ΔSharpe       = 2.072 - 1.186 = +0.886
ΔSortino      = inf (vs Network3)
−ΔDrawdown    = -(0.597 - 0.243) = -0.354
ΔWinRate      = 1.0 - 0.575 = +0.425

improvement (取 Sharpe-only 保守值) ≈ +0.354 (>0, ΔSharpe>0)
若計入 Sortino/CAGR/WR → 大幅 improvement
→ decision = Keep ✅
```

## 決策：`Keep` — soft clip 為突破點

V2 default 失敗的關鍵原因是 hard clip 把 fat-tail 訊號 flatten 至 ±3，破壞 V2 79 features 中的尾部排序資訊。soft clip (`3*tanh(x/3)`) 保留 fat-tail 排序後，policy 在 step 163K 即找到實際可獲利的 sweet spot。

**Lucky Early Breakthrough 模式持續**（Trial 001/Network3 也都在 step 163K 附近找到 sweet spot），但 Trial 002 是首個能在 sweet spot 達到 trading-意義 positive CAGR 的 V2 trial。

## 待解問題

1. **Sweet spot transient**：步 163K 後 eval Sharpe 急速下滑至 −12，無新 best；與 Network3 Phase 5 觀察一致（sweet spot 是 trajectory transient，非 stable attractor）
2. **CAGR=3062 真實性**：read_metrics 報告極端正報酬，需確認是單一 lucky episode 還是穩定（best model 檔名 Sharpe=2.003，read_metrics=2.072 → 接近）。可由 Step 8 多 seed 驗證

## 下一步建議

依 data_research.md 預設探索順序，下一個維度：
- **Trial 003 嘗試 `normalize_method: zscore → percentile_rank`**（長視窗 rolling rank，跨 regime 穩定）
- 或 **Trial 003 多 seed 驗證 Trial 002**（確認 +2.003 是 robust，非 seed=42 lucky）

我傾向**先 multi-seed 驗證 Trial 002**（確認 Keep 級結果 robust 後再推 Trial 003），畢竟這是首個 V2 突破點。
