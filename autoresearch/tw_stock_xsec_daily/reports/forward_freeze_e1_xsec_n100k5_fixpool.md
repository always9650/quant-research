# 前向凍結對帳：e1_xsec_n100k5_fixpool（HH-774）

- campaign：`tw_stock_xsec_daily`；指標：`hold_f0_k5_ann_pct_inner_val`；訓練窗 `2022-11-14` → `2024-12-30`；126 棵樹、seed 0
- frozen test `2025-01-02` → `2026-08-27`（autoresearch/tw_stock_xsec_daily/design.md:142）；訓練窗不重疊
- 模型 sha256 `529ea5d43d6d4ae705ea684878dc4be06902a7a7a3730cadba7c520c286f2f6f`；params_sha256 `818d7ed248fb221b4790db6241b8571219138ebcf95224d4704f3f411cccb2be`
- code_hash `263386df4b562d8be8a0e14da7d03b5a76d0a4cc5606787de6f47fa07783a438`；data_manifest_hash `6341bf8aacb46c22331091591314ac61932dd8bf9c2724902a5e5fc5b762abee`
- scikit-learn 1.8.0；platform_version 1.10.0
- 研究端中位／Q1＝config `reconcile.reference`（median +52.5559、q1 +22.8072），不是逐折研究讀數的中位／Q1；逐折研究讀數只用於 `per_fold_abs`
- **判定：可用**

| 折 | 研究讀數 | 重訓讀數 | 差距 |
|---|---:|---:|---:|
| 1 | 89.0672 | 97.9990 | +8.9318 |
| 2 | 15.1901 | 24.7592 | +9.5691 |
| 3 | 28.7552 | 26.8105 | -1.9447 |
| 4 | 84.9889 | 92.6938 | +7.7049 |
| **中位** | 52.5559 | 59.7522 | +7.1963 |
| **Q1** | 22.8072 | 26.2977 | +3.4905 |

| 容差項 | 實測 | 容差 | 過 |
|---|---:|---:|:-:|
| `per_fold_abs` | 9.5691 | 25.0000 | ✓ |
| `median_abs` | 7.1963 | 10.0000 | ✓ |
| `q1_abs` | 3.4905 | 10.0000 | ✓ |
