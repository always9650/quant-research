# P0 — 路徑 / label PIT 審計（dev，零 fit；`tools/well_gen/wg9_p0_audit.py` → `reports/p0/`）

> **判定：Keep（PASS）**。可進 P1。

## 1. 資料源與對齊
- 路徑用 `Datas/universal/{SYM}_4hour.npy`（ts/O/H/L/C/V），**與 W1 載體的 Close 同一序列** → `seg_fwd` 逐段重算 max|diff| = **0.0**（會計恆等）。原擬用的 `pit_universe/*_4h.parquet`（永續）與此序列 Close 差 1–25%（不同市場 / 對齊），棄用，避免跨源縫隙。
- U9 全在；dev 內缺口 > 8h：BTC/ETH/BNB 各 3（max 32h）、ADA/XRP/TRX 各 2（12h）、其餘 0。H ≥ max(O,C) ≥ min(O,C) ≥ L 全數 1.000。段 ts 100% 對映到 bar。
- label 定義率 ≥ 0.9987（缺者 = ts + h 超過 dev 截止或缺口）；路徑特徵定義率 ≥ 0.9974。

## 2. σ_d 與 label 基率（n = 19,968 段，sig ≠ 0）
| | p05 | p50 | p95 |
|---|---|---|---|
| σ_d（24h） | 1.97% | 4.21% | 9.35% |
| 1.5·σ_d 柵欄距離 | 2.95% | 6.32% | 14.0% |

| label | 基率 | 逐年範圍 | 逐幣範圍 |
|---|---|---|---|
| **sl_hit_1.5_24（主）** | **0.109** | 0.096（2022）–0.158（2017） | 0.103–0.115 |
| sl_hit_1.0_24 | 0.241 | 0.22–0.30 | 0.22–0.26 |
| sl_hit_1.5_72 | 0.310 | 0.29–0.34 | 0.29–0.32 |
| sl_hit_1.0_72 | 0.485 | 0.46–0.51 | 0.46–0.50 |
| mae24（均值，/σ_d） | 0.741 | 0.71–0.78 | 0.72–0.76 |

- 主 label 基率 10.9% 接近無漂移反射原理值 2Φ(−1.5) = 13.4%，略低（4h 離散取樣）。逐年 / 逐幣穩定 → 非 regime 產物。
- 首觸 bar 分佈（1.5σ_d、24h）：bar1 190 / bar2 262 / bar3 343 / bar4 455 / bar5 535 / bar6 395 → 觸柵多在段後半，非開段瞬間。
- High/Low 判柵 0.109 vs Close-only 0.065：**4.5% 段只有影線觸柵**（預登記用 High/Low，較保守）。

## 3. label 的經濟含義（診斷，非 gate）
- 觸柵段 net_mf 均值 **−695 bps** vs 未觸 **+104 bps**；gross < 0 段觸柵率 0.206、gross ≥ 0 段 0.009 → sl_hit ≈「大虧損段」指示器，Spearman(sl_hit, net_mf) = −0.454、(mae24, net_mf) = −0.749。
- 與 vol_size（σ*/σ）相關僅 **+0.024**（label 面與 W1v2 sizing 幾乎正交；P-4 預測的是 *P(sl_hit)* 而非 label，待 P2 驗）。
- 路徑特徵零階相關：hl_ratio +0.137、weekend −0.085、mom_strength +0.083、prev_hit +0.032、mae_p24 +0.009、mae_p72 −0.003。

## 4. 前視守衛
- 回看 mae_p24 對 mae24 Spearman **−0.032**；同一特徵的「下一段拷貝」（= 本段 forward 窗）**+0.999** → 回看特徵確實只含過去；forward 窗未滲入。
- prev_hit 與「前一段自身 sl_hit_1.5_24 label」一致率 **0.996**（n = 16,379；0.4% 差異來自前段 sig 以 bar 重算之邊界）。
- 折：K=3 expanding（cut 2021-01-01 / 2022-04-26 / 2023-08-19），train = ts + 72h ≤ cut − 1d；n_va 4,320 / 4,320 / 4,311，各臂共用同一 valid 列。

## 5. 對 P1/P2 的含義
- 主 label 為稀有類（10.9%）：MI-LB 讀數上限受 H(y) ≈ 0.34 nats 限制；P1 另報 AUC。
- 觸柵段平均 −695 bps → 若 P(sl_hit) 可預測，棄權的經濟效果應直接可見；反之若 P1 過 Go 而 P2 ≤ null，則 = 命中的段不集中於高 P（L-WG8-01 同構）。
