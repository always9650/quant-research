# Gate 004 — 殘差能量家族 ablation A/B（with vs without）

> **Decision: No improvement（方向軸）**。加入 ResidualFeatures（17 欄 vol 幅度）對 probe 預測
> dp_solver **方向**最優動作**無有意義增量**——Δ 微小、跨 TF 正負不一致、遠在 fold noise 內、無一格
> 顯著。符合 caveat（殘差=vol 訊號、方向死 IC≈0.01）。**未改變 campaign closure（edge≪成本）。**

## 1. 設計

同一 v5 母體，**build 一次（residual ON, 151 欄）→ without 條件 post-hoc 遮 17 個 Resid_*/Trailing_RV
欄**（加性欄、warmup 1440 不變 → 遮欄＝等價不計算，精確 A/B）。walk-forward 4 folds × {1min,15min,1h}
× D240，GBDT。

## 2. 結果（median across 4 folds，with − without = Δ）

| TF | MI_LB without→with (Δ) | gross Δ | net without→with (Δ) | bal_acc Δ | sig_p with |
|---|---|---|---|---|---|
| 1min | 0.0091→0.0103 (+0.0012) | +0.24 | −102.3→−102.7 (−0.5) | +0.001 | 0.78 |
| 15min | 0.0039→0.0004 (−0.0035) | −0.25 | −16.9→−16.0 (+0.9) | −0.001 | 0.30 |
| 1h | −0.0056→−0.0067 (−0.0010) | +0.26 | −4.5→−4.2 (+0.3) | −0.001 | 0.95 |

完整：[residual_ablation_results.tsv](residual_ablation_results.tsv)

## 3. 判定

- **MI_LB Δ**：+0.0012 / −0.0035 / −0.0010 → **正負不一致**，|Δ| ≪ 既測 fold IQR（0.03–0.05）→ noise。
- **net Sharpe Δ**：−0.5 / +0.9 / +0.3 → 混合，相對 −16~−102 量級與 IQR（1min ~90）**可忽略**。
- **balanced_acc Δ** ≈ ±0.001（flat）；**sig_p** 無一格 < 0.05、無改善。
- 結論：殘差家族對**方向**probe **零增量**（17 個對方向是噪音的欄，僅帶輕微 regularization/稀釋雜訊）。

## 4. 關鍵：這測的是「方向軸」，非殘差家族的用途軸

殘差能量是 **vol 訊號**（offline `residual_vol_ic.py` 已驗 realized-vol IC 0.6–0.8），**方向死**
（IC≈0.01）。本 A/B target = dp_solver 方向最優動作 → 等於在**非其用途軸**上測它，**無提升屬預期、非反證**。

- 對**方向 edge / 成本牆**（gate 001-003 的經濟問題）：殘差**幫不上**——vol 特徵無法補方向 edge 不足。
- 對**vol 預測 / position sizing**（其真正用途）：本探針不量測；offline 已知其 vol IC 真實但
  **≤ 樸素 Trailing_RV**（0.696 < 0.798）→ 即使在 vol 軸，filter 殘差版亦無增量，Trailing_RV 為首選。

## 6. 完整版（tinyTF + GBDT × D-sweep 6 點 × 3 TF × WF，K=3）

應使用者要求補跑完整序列版（[residual_ablation_full_results.tsv](residual_ablation_full_results.tsv)），
關死「殘差可能只助序列模型（per-bar GBDT 看不到的時序結構）」這個縫隙：

| probe | MI_LB Δ 符號（18 格） | mean gross Δ | mean \|MI_LB Δ\| | balanced_acc Δ |
|---|---|---|---|---|
| GBDT | +11 / −7 | +0.12 | 0.0023 | ±0.003 |
| **tinyTF** | **+9 / −9**（完美對半） | **−0.04** | 0.0028 | ±0.005 |

- **tinyTF（序列）同樣零增量**：MI_LB Δ 符號完美對半、gross Δ≈0 → 序列模型**沒有**從殘差的
  window 內時序演化（vol regime）獲益。先前 GBDT-only 篩檢留的縫隙**已關死**。
- net Δ 看似 tinyTF mean +1.58，但為 1min net IQR~90 的單格 artifact（1min D=60 單格 +28）；
  gross Δ（乾淨訊號）≈0 才是真相。
- 全 |Δ| ≪ fold IQR、符號不一致、無一格顯著 → **方向軸零增量，per-bar 與序列皆確認。**

## 5. 對 campaign 的影響

**不改變 closure**。三 gate 的 `edge ≪ 成本` 牆是**方向 edge 不足**問題；殘差是 vol 特徵，
結構上不可能補方向 edge。ResidualFeatures 正確定位為 v5 母體的**完整性 / 未來 vol-aware sizing**
通道（flag-gated，預設可關），**非方向解方**。前進方向仍為 Tier 1 強方向-edge 資料。
