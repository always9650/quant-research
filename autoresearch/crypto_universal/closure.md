# Closure — crypto_universal（Phase A，2026-06-11 結案）

> 狀態：**G1/G2/G3 全 PASS + 最終 OOS 不否證**——saga（6 campaign）首個 OOS 淨正載體。
> 全程離線（無 RL、無 GPU），7 trials 一日完成。Phase B（RL）**不建議啟動**（見下）。

## 冠軍載體（凍結）

**rule TSMOM：4H、sig=sign(r_168h)、rebalance 24h + per-symbol vol-sizing overlay**
（σ*_s = dev 中位 EWMA σ，clip [0.25,1.5]）、等權 universe9、maker 口徑。
dev Sharpe 1.20 / breakeven 52bps；**OOS 18mo：net@maker +12.6%/yr、Sharpe 0.219、breakeven 9.5bps（taker 亦正）**；6/9 標的正；2025 −10.4% / 2026H1 +33.8%。

## Gate 戰績

| Gate | 判定 | 關鍵數字 |
|---|---|---|
| G1 cost-regime | PASS（決定性） | 60/66 combos net@maker>0 ≥3/4 folds；breakeven 中位 60–90bps = 1min 的 25–180×；beta 剔除 residual Sharpe 1.2–1.55 |
| G1-ext（資料增量後） | PASS | 55/66；**衰減有結構：L=72h 死、L≥168h 活**（2026H1 +22~31%） |
| G2 zero-shot | PASS | 8/9 held-out net>0、ratio 1.59；**規則 +44.5bps = 4× GBDT(+11.1，未脫 pooled null)** |
| G3 breadth | PASS | ρ̄=0.321、**B_eff=2.52**；組合/median Sharpe = 1.42× |
| A4 特化 | vol-sizing 勝 | +10.3pp median 8/9；閾值特化=噪音（τ*=0） |
| 最終 OOS | 不否證不加冕 | oos/dev Sharpe ratio 0.18 ≪ 0.7；t≈0.27（18mo 太短） |

## Lessons（已同步 baseline.md §C）

- **L-UNI-01**：頻率/成本 regime 是 saga 第一個被證實的破牆軸——1min 資訊牆/成本牆結論**不外推**到慢頻跨標的設定；TSMOM family 過 null/beta/四檢查。
- **L-UNI-02**：zero-shot universality 的載體是**零參數規則**；GBDT 同特徵同 grid 僅 1/4 edge 且未脫 null——「組合/非線性打不破單因子」在 4H 跨標的複現（呼應 OHLCV composite ceiling）。
- **L-UNI-03**：momentum 衰減有 lookback 結構：快速（L=72h）2025-26 結構性失效、L≥168h 健在——「momentum 衰減」敘事必須按 lookback 分層檢驗。
- **L-UNI-04**：特化只有 vol-targeting sizing 有效（+10.3pp、8/9）；閾值 per-symbol 校準是過擬合彩票。與 L-SPOT01 不衝突（前提=有 edge 的載體）。
- **L-UNI-05**（流程）：`Datas/` 一層子目錄是 npy-first 搜尋根——封存 npy 必須放 `Datas/` 之外，資料重建後必驗 shape/末日 vs 來源 DB。

## Open threads（按先驗排序）

1. **Live/paper 監測**冠軍載體（零成本，每月對帳累積真 OOS）——OOS 不顯著的唯一解法是時間。
2. ~~**擴 universe**~~（wg6 已結案 2026-09-04：PIT 廣度=容量非 Sharpe、封存窗全 ≤ null、U9 帳面含 ~0.35 倖存者 Sharpe→live 期望以 PIT 池為準；PIT_top40×overlay 裁決降為記錄件，L-WG6-01，[wg6 closure](../well_gen6/closure.md)）。
3. **慢速第二載體**（L≥720h 家族 2025-26 最健康）分散 lookback 風險。
4. TRX 三度墊底（G1 per-sym 負 / G2 唯一負 / G3 Sharpe 0.09 / OOS −21.9%）——universe 降權規則待定。
5. 不投 Phase B RL：載體 OOS Sharpe 0.22 不足以承擔 RL 方差 + L-KRONOS-11（feature edge 必要非充分）。

## 工具資產（`tools/universal_probe/`）

`resample_ohlcv.py`（universe9 1min→HTF + QA）/ `tsmom_scan.py`（cost-regime grid + decoupled cost + 四檢查）/ `g1_decompose.py`（beta/腿對抗驗證）/ `loso_probe.py`（LOSO + 24-offset pooled null + 規則對照）/ `g3_breadth.py`（B_eff）/ `a4_specialize.py`（特化四臂）/ `final_oos.py`（凍結一次性 OOS）。
