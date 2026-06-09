# Gate 003 — 信心門檻執行探測（confidence-gated）

> **Decision: GateFail（紅燈，鎖死）**。高把握子集（τ sweep 至 0.9）**無任何 TF/D 出現穩健
> net-正**。net Sharpe 隨 τ 升高只是「交易趨零 → 趨近 0」，從不穩健越過 0。**數 bps 真 edge
> 連峰值信心都扣不掉 7bps/side 成本** → OHLCV 衍生特徵在 1min/15min/1h 經濟線封死。

## 1. 目的

gate 002 收斂出「有微弱真 edge 但 net 深負（leverage-invariant）」。本 gate 測唯一可能翻轉的廉價槓桿：**只在 probe max-proba > τ（高把握）時交易，否則 HOLD**。同時回應使用者 Q1：K=6（細於 gate 002 的 4）。

## 2. 結果（dev walk-forward 6 folds, median）

| TF | D | τ | coverage | net_med | gross_med | trades(6f) |
|---|---|---|---|---|---|---|
| 1min | 240 | 0 | 12.9% | **−84.9** | +12.0 | — |
| 1min | 240 | 0.6 | 28.9% | −8.2 | +2.1 | 1115 |
| 1min | 240 | 0.7 | 7.3% | −1.5 | +1.4 | 65 |
| 15min | 240 | 0 | 39.1% | −16.8 | +5.3 | — |
| 15min | 240 | 0.6 | 6.0% | −5.1 | +4.3 | 2056 |
| 15min | 240 | 0.7 | 0.5% | −0.5 | +2.5 | 189 |
| **1h** | 240 | 0 | 37.9% | −4.1 | +2.3 | — |
| **1h** | **240** | **0.6** | **20.5%** | **−1.27** | **+3.62** | 1542 |
| 1h | 240 | 0.7 | 3.4% | −0.67 | +1.8 | 312 |
| 1h | 240 | 0.8 | 0.2% | +0.41 | +0.9 | 17（噪音, IQR 1.24） |

完整：[confidence_gate_results.tsv](confidence_gate_results.tsv)

## 3. 完整診斷

1. **net 隨 τ 單調趨 0 但不過**：所有 TF/D，提高信心門檻 → net 從深負爬向 0，但**從不穩健 > 0**。少數正格子（1h τ=0.8 +0.41 等）coverage < 0.5%、trades ~3/fold、IQR > median → 純噪音。
2. **gross 高 τ 不飆高**：高把握 gross 仍 ~2-3（非急升）→ probe 信心**無法辨識高 edge bar**，因為沒多少 edge 可辨識。若存在強 pocket，高 τ 的 gross 會 spike——沒有。
3. **1h 最不差但仍負**：唯一 coverage 夠（20.5%）的 1h D240 τ=0.6，gross +3.62 但 net **−1.27**。即「實際可交易頻率」下的最佳格子仍負。
4. **機制定論**：per-bar 方向 edge ~數 bps，**< 7bps/side round-trip 成本**，即使取最高信心子集亦然。root cause A（弱 edge）與成本牆**同時 binding**，leverage-invariant。

## 4. 回應使用者問題

- **Q1（細 fold 提精度？）**：K 4→6，median **穩定**（1h D240 net −4.5→−4.1；15min −16.9→−16.8）→ 印證「細 fold 提高估計精度、不創造訊號」。且高 τ valid 樣本變小 → IQR 暴增（精度-樣本 tradeoff）。
- **Q2（feedback 脫鉤 leverage/成本、學純走勢？）**：技術可行（cost=0 oracle = 純方向）；gross 全正即「純方向 edge」存在。但**部署仍須付成本**，gate 003 證明純方向 edge 連峰值信心都扣不掉成本 → 脫鉤助「學」不助「賺」，被同牆 bound。是合法 curriculum 但非解方。

## 5. 三 gate 綜合結論（campaign 終態）

| gate | 方法 | 結論 |
|---|---|---|
| 001 | 固定分割, D-sweep | per-bar & 序列皆 MI_LB<0（事後證實過度悲觀） |
| 002 | walk-forward × TF | 有微弱真 edge（gross+）但 net 深負, leverage-invariant |
| 003 | 信心門檻 | 高把握子集亦無穩健 net-正 → edge ≪ 成本封死 |

**橫跨 per-bar/序列模型、固定/walk-forward、1min/15min/1h、D=30–300、全 τ：OHLCV 衍生特徵的方向 edge 真實但 ~數 bps，結構性低於交易成本。不建議投入 Phase 2 RL（RL 是此 probe 上界，必撞同牆）。**

## 6. 下一步（唯一有意義方向）

**攻 root cause A 的 edge 強度**——非 OHLCV 變體（v5 已窮盡：頻域/小波/HLC3/microstructure/volume/MTF 全納仍不足）：
- **Tier 1 新資料模態**：order book L2（imbalance/microprice）、on-chain（netflow/whale）、cross-asset（BTC.D/DXY/funding）。先過離線 gate（同本 probe 機制）證明 edge > 成本，再投 RL。
- 目標量化：要把 net 從 −1.3（1h 最佳格）拉正，需 edge 從 ~數 bps 提升到 > 7bps/side——這是新資料要跨的門檻。
