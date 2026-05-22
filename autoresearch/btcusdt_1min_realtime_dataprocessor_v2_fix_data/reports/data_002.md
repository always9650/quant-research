# Trial 002 — Sortino feedback A/B（fixed split）

**Date**: 2026-05-08
**Git Hash (start)**: bbc7d9a
**Decision**: `Refine`（Sortino marginal 勝出但問題在策略結構非 reward）

## Δ from Trial 001

僅切換 reward / metric：
- `feedback.feedback_type`: `risk_adjusted` → `risk_adjusted_sortino`
- `feedback.risk_sortino_weight=1.0`（鏡射 risk_sharpe_weight）
- `run.metric_for_best_model`: `sharpe_ratio` → `sortino_ratio`

其餘 PPO / Network / V2 cache 完全沿用 Trial 001。

## 結果

| seed | best step | best file Sortino | read_metrics Sharpe | DD | CAGR | WR | Sortino | EarlyKill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42  | 1.97M |  1.533 | 8.076 | 1.004 | **-1.000** | 0.615 | NaN | **無** ✓ 跑滿 3M |
| 123 | 491K  | -2.308 | 2.585 | 1.156 | **-1.000** | 0.533 | 4.048 | 1.90M |
| 0   | 819K  | 29.378 | 4.373 | 0.960 |  0.000 | 0.500 | 58.755 | 2.06M |
| **mean** | — | — | **5.011** | **1.040** | **-0.667** | **0.549** | — | 1/3 跑滿 |

## 對比 Trial 001（Sharpe）

| metric | Trial 001 (Sharpe) | Trial 002 (Sortino) | Δ | 結論 |
|---|---:|---:|---:|---|
| 3-seed mean Sharpe | 4.168 | **5.011** | +0.843 | Sortino +20%（但兩者皆 trap，數字無意義）|
| 3-seed mean DD | 1.033 | 1.040 | +0.007 | 持平（皆 ≥0.96）|
| 3-seed mean CAGR | **-0.667** | **-0.667** | 0.000 | 持平（皆爆倉）|
| 3-seed mean WR | 0.494 | 0.549 | +0.055 | Sortino 略勝 |
| trading-real positive seed | 0/3 | 0/3 | 0 | 持平（無贏家）|
| EarlyKill 觸發 seeds | 3/3 | 2/3 | -1 | **Sortino 訓練穩定度勝出** |
| eval Sharpe 最高（seed=42）| 5.55 @ 1.47M | 8.08 @ 2.74M | +2.5 | Sortino 學習延伸更遠 |

## 核心發現

### F-FD-1. Sortino 修正的是「訓練動態」，不是「策略結構」

Sortino 只懲罰下行波動，移除了上行收益對 Sharpe 分母的壓縮。實際效果：
- seed=42 撐到 3M 完成，eval Sharpe 持續上升至 8.08（Sharpe 版同 seed 早已 EarlyKill）
- entropy 衰減較慢，policy 探索保留更久

但 trading-real outcome（CAGR、DD）完全沒改善。三 seed CAGR=-0.67（兩個爆倉、一個 hold-collapse），與 Trial 001 數字相同。

### F-FD-2. Sharpe-trap 是策略 / 槓桿層級的問題

CAGR=-1 與 DD>=0.96 在兩個 reward 形式下都普遍出現，**reward 變更無法治本**。根因候選：
1. **50× 槓桿風險暴露**：BTCUSDT 1MIN 50× 下單一 episode 大不利波動即可清空帳戶
2. **V2 features fat-tail 助長 over-confident long bets**：訓練收斂方向偏向高 conviction trade，命中時 Sharpe 高、未命中即爆倉
3. **eval 評估時段 (2020-09 ~ 2021-12) 為 BTC 大牛市**：long-bias policy 訓練期通過、test 期 (2022 之後熊市) 直接爆倉

### F-FD-3. Sortino best_model 數值與 Sharpe 數值不可直接比較

seed=0 best_Sortino=29.38，seed=42 best_Sortino=1.53 — Sortino_Ratio 在 downside_std≈0 時會發散至極大值（甚至 NaN）。挑 best 必須與 trading-real metrics 一起看，**單看 Sortino 仍會被「短時間零下行」的 lucky window 騙到**。

## 決策：`Refine`（marginal 換 Sortino，但繼續探索結構）

根據 [data_program.md Step 7] 加權 improvement：
```
ΔSharpe       = +0.843（trap, weight 0）
ΔSortino      = 不可比
−ΔDrawdown    = -0.007
ΔWinRate      = +0.055
ΔCAGR         = 0.000

加權分數 ≈ marginal positive，但 ΔSharpe 在 trap 下不算
→ 形式上 Refine（同維度持續），但本維度（feedback 形式）已飽和
```

**選擇 Sortino 進入後續探索**的依據：
1. 訓練動態勝出（1/3 vs 0/3 跑滿 3M；eval Sharpe 上限更高）→ 後續結構改動更可能在 noES 跑滿觀察完整曲線
2. WR 略勝（0.549 vs 0.494）
3. 與切換動機（避免大 drawdown 造成爆倉）方向一致 — Sortino 信號更貼近用戶想保護的東西

**不選 Sharpe 的理由**：訓練上 Sharpe 提早 EarlyKill 阻礙觀察完整 trajectory；trap 模式同樣存在但訓練更早夭折。

## 下一步建議（Trial 003+）

Reward 形式維度已飽和（兩值齊全皆失敗於 trading-real）。問題在策略結構，下個 Δ 候選：

1. **降槓桿**：`trade.leverage 50 → 20 / 10`，限制單次 over-confident bet 規模 → 直接降低爆倉概率
2. **action_masks 加入「禁止持倉超過 N 分鐘」**：強制換倉避免 over-conviction
3. **early ent_coef schedule**：Trial 002 entropy 在 1M 後仍快速衰減，加 ent_coef warmup 或 anneal floor
4. **per_step_reward 增加 drawdown 懲罰權重**：`risk_drawdown_weight 1.0 → 3.0`

我建議走 (1) — 槓桿是 BTCUSDT 1MIN 50× 子專案的核心高風險變數，先用低槓桿確認 V2 特徵 + Sortino reward 能否在低風險下產生 trading-real positive。

## Layer 1 Gate

不變（feedback 變更不影響特徵診斷）。沿用 Trial 001/Trial 002（舊子專案）報告。
