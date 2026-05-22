# Trial 004 — V2 + clip_strategy=winsorize ❌ Saturate

**Date**: 2026-05-07
**Git Hash**: 3dafe3d
**Decision**: `Saturate`（clip 維度三值齊全）

## V2 Δ
從 Trial 002 baseline 改 1 個變數：
- `clip_strategy: soft → winsorize` (clips at ±2.5, 比 hard ±3 更激進)
- normalize_method 回到 zscore（rollback Trial 003 失敗）

**Hypothesis**：±2.5 winsorize 介於 hard ±3 與 soft `3*tanh(x/3)` 之間，可能找到精細的 fat-tail 平衡點。

## 結果

| step | best Sharpe |
|---:|---:|
| 163K | **−6.447** ❌ (最差) |

**早 kill**（step ~180K）— 已可確認 clip 維度三值齊全：

| clip_strategy | step 163K best | trading-real |
|---|---:|---|
| **soft** ⭐ | **+2.003** | ✅ |
| hard | −5.281 | ❌ |
| winsorize | **−6.447** | ❌ |

read_metrics: Sharpe −6.17, CAGR −1.0（爆倉）, DD 0.877

## 分析

winsorize ±2.5 比 hard ±3 切得更狠，正如預期 fat-tail 訊息損失更嚴重。soft `3*tanh(x/3)` 才是唯一保留尾部排序資訊的設計。

**clip 維度飽和判定**：
- 三值都試過，soft 是唯一 trading-real positive 的設定
- `none`（不 clip）理論上保留最多訊息但會放大 outlier 噪音；考慮 V2 79 features 含 fat-tail 統計量（Kurt/Skew），不 clip 風險高，**暫時不測 `none`**
- 飽和標記後移到下一維度

## 下一步

依 data_research.md 預設順序，clip + normalize 兩個維度都試過，下一個未飽和維度：
- **Trial 005 = `enable_data_volume: false → true`**（啟用 Volume + Microstructure features）

baseline = Trial 002 (zscore + soft clip + regime + multi_scale, **volume off**)
Trial 005 = 同上但 **volume on**（自動引入 VolumeFeatures + MicrostructureFeatures，因為 enable_microstructure_features default=true）

預期效果：
- 加入 8 個 volume + 4 個 microstructure features → 觀測空間 79 → ~91 cols
- 1MIN 時序的 Volume burst / OFI proxy / Kyle Lambda 可能提供 alpha
- 但更多 features = 更難訓練；可能再撞 Trial 001 的高維度問題
