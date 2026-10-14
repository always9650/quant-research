# 前向凍結對帳：d1_w2_tilt（HH-774）

- campaign：`cross_asset_alloc`；指標：`frozen_test_tilt_sharpe_per_fold`；訓練窗 `2023-10-22` → `2026-05-19`；200 棵樹、seed 0
- frozen test `2024-01-01` → `資料尾`（autoresearch/cross_asset_alloc/design.md:27）；重疊例外：使用者 2026-10-14（HH-774 Q2）
- 模型 sha256 `c117c8f65b5b36c64fbf353bf0195cd143a0651b7df99b6261a7dc362bf03424`；params_sha256 `cf00c5e08abdfc70d234aaf5ea0a2961aceaa7ebae0646eb991e4bfa79671b7e`
- code_hash `2dad5b1550946982a18559e6eb1e69cff26eade973b1814238bcac20e985d8db`；data_manifest_hash `15be9292ad9ef638ee1305bf91e40c68820100ccc59876d0596a274f4c235eff`
- scikit-learn 1.8.0；platform_version 1.10.0
- **判定：可用**

| 折 | 研究讀數 | 重訓讀數 | 差距 |
|---|---:|---:|---:|
| 1 | 1.5106 | 1.5106 | +0.0000 |
| 2 | -0.0720 | -0.0720 | +0.0000 |
| 3 | 3.5257 | 3.5257 | +0.0000 |
| 4 | -0.9549 | -0.9549 | +0.0000 |
| 5 | -0.0413 | -0.0413 | +0.0000 |
| 6 | 0.1510 | 0.1510 | +0.0000 |
| 7 | 1.6230 | 1.6230 | +0.0000 |
| **中位** | 0.1510 | 0.1510 | +0.0000 |
| **Q1** | -0.0567 | -0.0567 | +0.0000 |

| 容差項 | 實測 | 容差 | 過 |
|---|---:|---:|:-:|
| `per_fold_abs` | 0.0000 | 0.3000 | ✓ |
| `median_abs` | 0.0000 | 0.1000 | ✓ |
| `q1_abs` | 0.0000 | 0.1000 | ✓ |

## 手寫補充（HH-786）

- **合計（只列）**：凍結配方七折串接的 tilt Sharpe 是 +0.6453、等權 +0.5165、Δ +0.1288、勝率 71.4%（5/7）。與 `cae_alloc_012_frozen_test_v3.tsv` 逐位元相同。
- **差距為 0 的原因**：研究的 `early_stopping='auto'` 在訓練列數 ≤ 10000 時不會啟動，各折只有 767～870 列，所以研究實際就是 200 棵。凍結配方只是把它寫成顯式 `early_stopping=False`，並固定 4 執行緒。這張表驗的是**配方與輸入**，不是新的讀數。
- **輸入是重建的**：研究讀的 `_a1_samples_v3.pkl` 不在分享上，改由分享上的 `universal.npz` 成員，以研究碼重建成 `xasset_d1_samples_v3.pkl`（`f92479a1…`）。在重建產物上跑當年配方，與 TSV 的差是 0，見 design.md F2。
- **重訓一致性**：同一份快照訓練兩次，2393 列的預測最大差 0.0。`model.skops` 的位元組每次 dump 都不同（README 的坑 6），所以前向載入時驗的是 freeze 紀錄裡那一份的 sha。
- **前向協定**：每 6 個 rebalance（6×H=20 union bar，約 120 曆日）重訓一次，用最近 48 個有 label 的 rebalance。本次凍結的是協定下的第一個模型，訓練窗 2023-10-22 → 2026-05-19。之後每次重訓都是「同配方、新窗」，要各自記 sha。
- **前向的比較基準**：比的是研究讀數本身（+0.645／Δ +0.129），因為凍結沒有改變讀數。但 closure L-CAA08 的邊界仍然成立：這是框架內贏等權，不是贏大盤。2024–26 多頭期間，buy-and-hold 的 Sharpe 是 0.83。

## 手寫補充（HH-914）

- 2026-10-14 在 host-mac-a 以 repo 原本提交的快照（`xasset_d1_samples_v3.pkl` md5 `ec302874…`、sha256 `f92479a1…`；`data_manifest_hash` `15be9292…`）重跑 train＋reconcile，平台 1.10.0（含 HH-872 frozen test 檢查與 HH-774 Q2 例外）。
- host-cuda 重建的那份（md5 `abf8c8c0…`）不用於登記；兩份差在哪記在 HH-914。
