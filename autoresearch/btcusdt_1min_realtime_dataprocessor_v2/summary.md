# V2 DataProcessor Subproject — Summary

> 子專案：`autoresearch/btcusdt_1min_realtime_dataprocessor_v2/`
> 協調器：[autoresearch/data_program.md](../data_program.md)
> Skill：[autoresearch/playbook/data_research.md](../playbook/data_research.md)
> 起跑日：2026-05-05；最後更新：2026-05-07
> Baseline（V1）：Network3 Trial 013 — Sharpe 1.186 / CAGR 4.185 / DD 0.243
> Phase 1 / 2 / 3 門檻：3-seed mean Sharpe ≥ 6.0 / 20.0 / 60.0

---

## 子專案目標

突破 V1 特徵表徵瓶頸：在 BTCUSDT 1MIN × 50× leverage 下，將 3-seed mean Sharpe 推進至 Phase 1 門檻（≥ 6.0）。

V2 processor（`modules/processors/realtime_dataprocessor_v2.py`）相對 V1 新增：
- **Regime features**（4 象限 per window，ATR × MA quadrant tag）
- **Multi-scale returns**（[1,5,30,240,1440] 有號 log return）
- **Microstructure features**（Volume_Burst_Z / OFI_Proxy / Kyle_Lambda / VolMomentum，需 Volume）
- **新 normalize / clip 維度**：`percentile_rank` × `soft|winsorize|none` 之 2×4 組合

V2 探索參數**僅在 Step 3.5（`tools/process2npy.py`）materialize 為 `Datas/BTCUSDT_1MIN_v2.npy`**；Phase B 訓練只透過 `--data.processor_version v2` 引用 cache（Phase A/B 解耦）。

---

## Trial 概覽

| Trial | Δ from baseline | step 163K best | read_metrics Sharpe | CAGR | DD | Decision |
|---|---|---:|---:|---:|---:|---|
| 001 | V2 default（zscore + hard） | −5.281 | 3.77 (trap) | 0.0 (collapse) | 0.99 | **Crash** |
| 002 | hard → **soft** clip | **+2.003** ⭐ | 2.07 (3-seed mean 2.42) | +3062 (seed42) / 3-seed mean +1020 | 0.86 | **Keep** |
| 003 | zscore → percentile_rank（保留 soft） | −3.370 | 3.79 (trap) | −1.0（爆倉）| 0.96 | **Crash** |
| 004 | soft → **winsorize** clip（zscore） | −6.447 | −6.17 | −1.0（爆倉）| 0.88 | **Saturate** |

**目前 baseline（最近一次 Keep）**：Trial 002 — V2 + zscore + soft + regime ✓ + multi_scale ✓ + volume ✗
**進行中**：Trial 005 — `enable_data_volume: false → true`（V2 核心新群組首次啟用，~79 → ~91 cols）

---

## 核心發現

### F1. soft clip 是 V2 的質變突破點（Trial 001 → 002）

同一個 seed=42 + 同一組 PPO/Network/Feedback，**只把 `clip_strategy: hard → soft`**，eval Sharpe @ 163K 從 −5.281 → **+2.003**（Δ ≈ +7.3）。
- Hard clip ±3 把 V2 的 79 features fat-tail 訊號 flatten；
- Soft clip `3*tanh(x/3)` 保留尾部排序資訊；
- V2 含 Skew/Kurt/Hurst/Regime 等 fat-tail 統計量，**clip 設計直接決定特徵是否可用**。

### F2. clip 維度三值齊全 → 飽和

| clip_strategy | step 163K best | trading-real |
|---|---:|---|
| **soft** ⭐ | **+2.003** | ✅（唯一） |
| hard | −5.281 | ❌ |
| winsorize ±2.5 | **−6.447**（最差）| ❌ |

→ winsorize 比 hard 切得更狠，fat-tail 損失更大。`none` 暫不測（V2 含 Kurt/Skew，不 clip 放大 outlier 風險高）。**clip 維度判定飽和：soft 唯一可用**。

### F3. Sweet spot 與 normalize 分布形狀綁定（Trial 003 否決 percentile_rank）

percentile_rank（5000-bar rolling rank）原意是緩解跨 regime distribution shift / seed sensitivity。但 step 163K best=−3.370（vs Trial 002 +2.003）→ **連 sweet spot 都觸發不了**。
- percentile_rank 把特徵壓到 [-1,1] 均勻分布，破壞 V2 79 features 的尾部不對稱性
- PPO 的 Lucky Early Breakthrough 機制依賴 zscore 的 fat-tail 結構（即使再加 soft clip）
- **改 normalize 比改 clip 影響更深**（normalize 改變分布形狀；clip 是 post-normalize，仍保留排序）

### F4. Lucky Early Breakthrough 普遍性 + Seed Sensitivity

Trial 001（best @ 1.97M）/ Trial 002（best @ 163K）/ Network3（早期 sweet spot）皆呈現「**trajectory transient sweet spot**」而非 stable attractor：
- Trial 002 三 seed: seed=42 trading-real positive；seed=123 hold-collapse（CAGR −1）；seed=0 Sharpe-trap（CAGR 0, DD 0.99）
- 3-seed mean Sharpe 2.42 但 1/3 seed 真實獲利（seed=42 主導）→ formal Keep robustness fragile

### F5. Sharpe-trap 反覆出現

Trial 001/003 都展現「形式 Sharpe 漂亮（3.77/3.79）但 CAGR≈0 或 −1（爆倉）/ DD≈0.99」的型態。**read_metrics Sharpe 必須與 CAGR、DD 三件事一起看**才能判斷 trading 意義。

---

## Layer 1（特徵診斷）狀態

`autoresearch/feature_diag/btcusdt_1min_realtime_dataprocessor_v2/data_001.md` / `data_002.md`：

- **IC top（h=30, test）**：RSI_{20,50,100}, Regime_Trend_{20,50,100}, Regime_Quadrant_{20,50,100}, MS_Return_{30,240,1440}, BB_Position_100, Momentum_Bull_Regime, Momentum_x_Hurst — V2 新增的 Regime / MS_Return 進前 20，確認新群組有訊號。
- **Flag summary**：ok 184 / no_power 124 / strong_test 55 / regime_flipped 7
- **drop 候選 (no_power, n=35)**：BB_Width_*, Autocorr_*, MA_Distance_*, Hurst_100, Kurt/Skew_State_*, Return_{1,5,10,20}, Lower/Upper_Shadow, hour/minute/weekday 等
- **regime_unstable**: 26 features（baseline 上限 ≤ 31）
- **clip_loss > 5%**: 0 features（最高 Momentum_Bear_Regime 3.58%）
- **mi_loss over_normalized**: 0
- **Layer 1 Gate**：Trial 001/002 通過；Trial 003/004 沿用 Trial 002（normalize/clip 變動不影響 raw IC 結構）

---

## Decision Tree（簡化版，完整版見 [Research_Tree.md](Research_Tree.md)）

```
[ROOT] V2 子專案啟動 (2026-05-05)
├─ Decision-1: 工具鏈先檢查 → Layer 1 通過（Bug #1/#2/#3 修復）
├─ Trial 001: V2 default → Crash（hard clip 摧毀 fat-tail）
├─ Decision-2: 跳過 V1 reproduce（commit-by-commit 風險近零）
├─ Trial 002: hard → soft clip → ⭐ Keep（首個 V2 突破點）
├─ Decision-3: 先 multi-seed 驗證 Trial 002（Keep robustness）→ seed sensitivity 確認
├─ Decision-4: 進 Trial 003 新維度（系統性推進，非凍結挖 sweet-spot）
├─ Trial 003: zscore → percentile_rank → Crash（normalize 改分布太激進）
├─ Decision-5: 回 clip 維度試 winsorize（sanity，避免再動 normalize）
├─ Trial 004: soft → winsorize → Saturate（clip 三值齊全，soft 唯一可用）
├─ Decision-6: 下個未飽和維度 = enable_data_volume（V2 核心新群組）
└─ Trial 005 (in-flight): enable_data_volume false → true
```

---

## 軸飽和狀態

| 維度 | 已測值 | 狀態 |
|---|---|---|
| `clip_strategy` | hard ❌, **soft** ⭐, winsorize ❌ | **飽和**（soft 唯一） |
| `normalize_method` | zscore ✓, percentile_rank ❌ | zscore 唯一可用 |
| `enable_data_volume` | false ✓, **true (in-flight)** | Trial 005 |
| `enable_microstructure_features` | false (gated by volume) | 待 volume=true 後 |
| `enable_regime_features` | true | 未單獨測 false（ablation 留待後） |
| `enable_multi_scale_returns` | true | 未單獨測 false |
| `multi_scale_return_periods` | [1,5,30,240,1440] | 未細調 |
| `long_window_rank` | 5000 | 待 percentile_rank 鎖定後（已不可用，凍結）|
| `regime_atr_high_quantile` | 0.66 | 未測 |
| `window_sizes` | [20,50,100] | 未變動 |

---

## 已知問題與待辦

1. **Lucky Early Breakthrough**：Trial 001/002 sweet spot 為 trajectory transient（163K / 1.97M），非 stable attractor。延伸自 Network3 Phase 5。
2. **Seed sensitivity 極高**：Trial 002 三 seed CAGR 跨度 −1 ~ +3062；單 seed Keep 不可信。
3. **Sharpe-trap 反覆**：高單 episode Sharpe + CAGR≈0 / DD≈1 → metric 美但 trading 無意義；read_metrics 報表須三項聯讀。
4. **Sweet spot 與 normalize 分布綁定**：改 normalize 比改 clip 風險高，後續優先動其他維度。
5. **MetricSelection issue**：`cagr` 在下游全支援但 `params.py` Literal 沒列入；目前用 sharpe_ratio default 繞過（Trial 001 受影響，記為待辦差異）。
6. **earlystop_warmup_rate 與 total_timesteps 不對齊**：Trial 001 兩次因 step 327K 早殺；目前 V2 trial 一律 noES 跑滿。
7. **Phase A/B 契約紀律**：訓練命令絕不能帶 V2 data 參數，必須只帶 `--data.processor_version v2` 觸發 cache 路徑（已驗證 `_load_from_npy` 透過 `_v2` suffix 解析）。

---

## Phase B 訓練參數（從 summary.md 整合）

來源：`autoresearch/btcusdt_1min_PPO_Network2/summary.md`（Network3 為最新）。Trial 001-004 統一使用：

```
PPO:        lr=3e-4, clip_range=0.10, gae_lambda=0.95, vf_coef=0.3, ent_coef=0.05,
            batch_size=2048, n_steps=16384, n_epochs=6
Feedback:   risk_adjusted, enable_risk_reward_only_on_close=true,
            risk_return_scale=0.05, risk_sharpe_weight=1.0, risk_drawdown_weight=1.0
Network:    Transformer hidden=128, heads=4, layers=2, ff=256, dropout=0.2,
            pooling=mean, norm_first=false
Run:        noES, total_timesteps=3M（Trial 005 起可能調整）
```

---

## 下一步

- **Trial 005（in-flight）**：`enable_data_volume: false → true`
  - 自動引入 VolumeFeatures + MicrostructureFeatures（`enable_microstructure_features` default=true）
  - 觀測空間 79 → ~91 cols；高維度可能再撞 Trial 001 困難
  - baseline = Trial 002（zscore + soft + regime + multi_scale + volume off）
  - 比較指標：step 163K best 對 Trial 002 +2.003
- **若 Trial 005 Keep**：續推 microstructure 細項或 multi_scale_periods 細調
- **若 Trial 005 Crash/Saturate**：回頭做 enable_regime / multi_scale 的 ablation，確認 V2 核心群組真實貢獻
- **3-seed mean Sharpe 距 Phase 1 門檻 6.0 仍遠**（目前 baseline 2.42）；需要多個 Keep 級突破累積。
