# Stage 0 — parent（TWD-LBL-002 / Study A′）錨點重測

使用者 2026-09-30 `[範圍修訂]` 指定的欄位格式。範圍僅限規則與統計，未跑任何 RL 訓練。

- **原值**出處：`autoresearch/tw_stock_xsec_daily/reports/study_a_prime.md` §1.1–§1.4、closure.md §1
- **重測**：`tools/tw_xsec/g1_baselines.py --pool-def aprime --draws 1000 --sections ABH`，
  repo `1761427`、platform `1.5.0`、`data_manifest_hash f507be23…`，exec cache 2019-01-02..2026-09-29
- **樣本差異**：原 1857 天 2019-01-02..**2026-09-03**；重測 1872 天 2019-01-02..**2026-09-24**（+15 個交易日）

## §1.1 零參數規則載體（net bps/day @58.5 / 47.1 / 38.0）

| 錨點 | 原值 | 重測值 | Δ | 可能原因 |
|---|---|---|---|---|
| turnover×V rank#1 gross | +27.80 | **+28.11** | +0.31 | 資料更新（+15 交易日） |
| turnover×V rank#1 net | −30.70 / −19.30 / −10.18 | **−30.39 / −18.99 / −9.87** | +0.31 | 同上 |
| turnover×V rank1-10 gross | +47.43 | **+47.66** | +0.23 | 同上 |
| turnover×V rank1-10 net | −11.07 / +0.33 / +9.45 | **−10.84 / +0.56 / +9.68** | +0.23 | 同上 |
| turnover×V whole pool gross | +41.10 | **+41.35** | +0.25 | 同上 |
| turnover×V whole pool net | −17.40 / −6.00 / +3.12 | **−17.15 / −5.75 / +3.37** | +0.25 | 同上 |
| 隱含 rank-IC（turnover） | +0.0441（t=+12.55） | **+0.0443（t=+12.59）** | +0.0002 | 同上 |
| IC_need@58.5 k=1 | 0.041 | **0.040** | −0.001 | 列印精度 ＋ 資料更新 |
| rank#1 重複前一日比率 | 72.3% | **72.3%** | 0.0 | 無位移 |
| turnover×U rank#1 net@58.5 | −52.56 | **−52.03** | +0.53 | 資料更新 |
| turnover×U rank1-10 net@58.5 | −63.07 | **−62.71** | +0.36 | 同上 |
| turnover×U whole pool net@58.5 | −67.62 | **−67.63** | −0.01 | 無實質位移 |
| **gainer×V rank#1 net@58.5** | **−2.28** | **−1.37** | **+0.91** | 資料更新；本欄是全表最大 Δ，仍 < 1 bps |
| **gainer×V rank1-10 net@58.5** | **−18.20** | **−17.99** | +0.21 | 資料更新 |
| gainer×V whole pool net@58.5 | −21.54 | **−21.46** | +0.08 | 同上 |
| 隱含 rank-IC（gainer） | +0.0165 | **+0.0168** | +0.0003 | 同上 |

## §1.2 隨機選股 bootstrap null（1000 draws，turnover×V，net@58.5）

| 錨點 | 原值 | 重測值 | Δ | 可能原因 |
|---|---|---|---|---|
| k=1 mean（p5 / p95） | −17.66（−24.78 / −10.73） | **−17.31（−24.41 / −10.29）** | +0.35 | 資料更新 ＋ bootstrap 抽樣 |
| k=3 mean | −17.41 | **−17.18** | +0.23 | 同上 |
| k=5 mean | −17.44 | **−17.13** | +0.31 | 同上 |
| rank1-10 對 k=5 null | 95.4 %ile、z +2.28 | **95.8 %ile、z +2.33** | +0.4 pp | 同上 |
| rank#1 對 k=1 null | 0.0 %ile、z −2.22 | **0.0 %ile、z −2.11** | +0.11 | 同上 |

## §1.4 executability 稽核

| 錨點 | 原值 | 重測值 | Δ | 可能原因 |
|---|---|---|---|---|
| turnover rank#1 unbuyable | 0.33% | **0.33%** | 0.00 pp | 無位移 |
| turnover rank1-10 unbuyable | 0.50% | **0.49%** | −0.01 pp | 資料更新 |
| gainer rank#1 unbuyable | 1.49% | **1.47%** | −0.02 pp | 同上 |
| gainer rank1-10 unbuyable | 1.17% | **1.16%** | −0.01 pp | 同上 |
| turnover rank#1 as-quoted → buyable | −30.70 → −30.97 | **−30.39 → −30.66** | +0.31 | 同上 |
| gainer rank#1 as-quoted → buyable | −2.28 → −2.11 | **−1.37 → −1.21** | +0.91 | 同上 |

## 讀數

**使用者在 `[範圍修訂]` 預留的「資料已有更動、不要求逐位一致」沒有兌現：20 個可逐位對照的錨點全部重現，最大 Δ = 0.91 bps（gainer×V rank#1），其餘 ≤ 0.53 bps。**
沒有任何一條需要歸因於儀器修正或函式庫版本；全部可由 +15 個交易日的樣本延長解釋。

**L-TWX06 的 1.12× 無法重測（阻塞，非位移）**——`xboard100` 讀數在 `g2_aprime_axes.py --sections L`，
該路徑 import `us_probe.fetch_alpaca_daily`，三層依賴全斷：

1. `Datas/us_daily.pkl` 在 share MANIFEST 內，但 **host-mac-a 對 `/mnt/research-datas` 是 Permission denied**（HH-101 §6 第 6 項的同一個未解阻塞）
2. `requests` 不在本 repo 的 uv 環境
3. 本機機密檔沒有 `alpaca_key` / `alpaca_secret`

因此 Stage 0 的 L-TWX06 錨點欄位留空，改以 §F 的 selector-free 讀數替代（見 T2 §4）。
**這條不是本卡的結論，是本卡的 DoD 缺口**，解法寫在 T2 §7。
