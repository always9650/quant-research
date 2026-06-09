# Gate 005 — Capacity / Regime 假設檢驗

> **Decision: regime 假設否證；capacity 假設邊際成立但經濟無關**。使用者質疑「模型太小 /
> 不同 regime 需不同提取器」。(A) regime 分層：dir_hit 跨所有 regime 均勻 ~54%，無集中→否證。
> (B) capacity sweep：1min sweet-spot 在 d128（d64 確實略小），但增益微小（gross +0.67）、
> 主要在機率校準非方向命中、且 net 仍 −31~−40 → **54% 方向天花板是資訊極限，非容量/regime 限制**。

## (A) Regime 分層 gross-edge（dir_hit = 跨 regime 可比的純技巧）

GBDT（高容量 partitioner）train→valid 按 regime 分層，median across folds：

| TF | POOLED | BULL | BEAR | BullHigh | BullLow | BearHigh | BearLow |
|---|---|---|---|---|---|---|---|
| 1min | 0.541 | 0.541 | 0.541 | 0.544 | 0.537 | 0.541 | 0.538 |
| 15min | 0.544 | 0.548 | 0.540 | 0.541 | 0.552 | 0.542 | 0.540 |
| 1h | 0.545 | 0.547 | 0.540 | 0.543 | 0.550 | 0.542 | 0.545 |

**dir_hit 在每個 regime / TF 都均勻 ~0.54**，無一 regime 跳到 0.60+ 或掉到 0.45。
- 若 edge 是 regime-specific 被 pooled 抵消，應見某 regime 顯著突出——沒有。
- gross_sharpe 在高波動象限較大（BearHigh +19）純為波動年化放大，**dir_hit（技巧）是平的**。
- 高容量 GBDT 已在每 regime 觸頂 54% → **否證「不同 regime 需不同提取器」**。
完整：[regime_stratified_results.tsv](regime_stratified_results.tsv)

## (B) Capacity sweep（tinyTF d64→d128→d256，D=240）

| TF | config | MI_LB | bal_acc | gross | net |
|---|---|---|---|---|---|
| 15min | d64 | +0.0121 | 0.388 | +2.88 | −14.4 |
| 15min | d128 | +0.0115 | 0.391 | +3.73 | −15.1 |
| 15min | d256 | +0.0075 | 0.379 | +2.76 | −13.3 |
| **1min** | d64 | +0.0265 | 0.381 | +1.49 | −40.2 |
| **1min** | **d128** | **+0.0321** | 0.368 | **+2.16** | **−31.4** |
| **1min** | d256 | +0.0277 | 0.368 | +1.33 | −40.1 |

- **15min**：MI_LB 單調降（d256 最差）——但 151k bars 對 d256 偏少，**有資料餓不飽 confound**。
- **1min（2.29M bars，公平測試）**：**倒 U，sweet-spot d128**。d64→d128 MI_LB/gross **上升**
  （d64 確實略小，**使用者部分對了**）；d128→d256 過擬合回落。
- **但增益微小且非方向性**：gross 峰值 +0.67（1.49→2.16）；且 MI_LB 升的同時 **bal_acc 反降**
  （0.381→0.368）→ 增益主要在 **FLAT 機率校準**，非**方向命中率**。net 全 −31~−40。
完整：[capacity_sweep_1min_results.tsv](capacity_sweep_1min_results.tsv) / [..._15min_...](capacity_sweep_15min_results.tsv)

## 綜合判定

| 使用者假設 | 判定 | 證據 |
|---|---|---|
| 不同 regime 需不同提取器 | **否證** | dir_hit 跨 regime 均勻 54%，高容量 GBDT 每 regime 皆觸頂 |
| 模型太小 | **邊際成立、經濟無關** | 1min d128 > d64（MI_LB +0.006/gross +0.67），但即刻飽和（d256 過擬合）、增益在校準非方向、net 仍 −31 |

**最佳容量（1min d128）的方向天花板仍是 ~54% dir_hit / gross 2.16 → net −31。** capacity 是次要旋鈕：
正確 size 是 d128（後續 RL network 可採此），但它**買不到方向 edge、打不破成本牆**。
54% 方向天花板**根本是 OHLCV 觀察的資訊極限**——這正是 closure 的 root cause A。

## 對下一步的意涵

- capacity/regime 皆非 binding → 證據再次指向「需要新資訊源」而非「調模型」。
- RL network 若投入，採 **d128 級**（非更大，d256 過擬合）。
- 接 (a) pooled 多標的 sanity → (b) cross-sectional，找 OHLCV 之外的方向 edge。
