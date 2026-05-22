# Research Tree — V2 DataProcessor 探索歷程

> **目的**：以 Decision Graph 形式記錄研究分岔、為何採取／放棄某方案、決策當下的 context。
> 非 BFS/DFS 順序，而是按決策時間 + 依賴關係呈現。每次新 trial 完成或方向改變時更新。

---

## 樹狀歷程

```
[ROOT] V2 DataProcessor 子專案啟動 (2026-05-05)
├─ Goal: 突破 V1 特徵表徵瓶頸；3-seed mean Sharpe ≥ 6.0 (Phase 1)
├─ Baseline: Network3 Trial 013 (V1) — Sharpe 1.186, CAGR 4.185, DD 0.243
└─ Constraint: Phase A/B 解耦；Phase B 不引用 V2 探索參數
   │
   ├─ [Decision-1] 工具鏈先檢查 → Layer 1 diagnostics
   │   Why: data_program.md Step 2 強制 Pre-Training Gate
   │   Evidence needed: IC + regime + info_loss 全綠才能進訓練
   │   │
   │   ├─ Bug #1: tabulate 缺失 (regime_split.py)
   │   │   Decision: Option B 手寫 GFM table（不污染 prod deps）
   │   │   Rationale: ic_analyzer.py 已是 hand-written，統一風格
   │   │
   │   └─ Bug #2: ZeroDivisionError (info_loss.py 經 V1 BB_Position)
   │       Root cause: npy load 為 object dtype，0/0 在 object 上 raise
   │       Decision: tool-only fix（補 OHLCV float coercion）
   │       Rationale: 不動 V1/V2 processor 程式碼
   │
   ├─ [Trial 001] V2 default baseline (zscore + hard clip)
   │   Why: 從 V2 default 起跑，建立純 V1→V2 對照
   │   Layer 1 通過: 0 clip_loss, V2 Regime/MS_Return 進 Top 20
   │   ├─ smoke 500K with earlystop_warmup=0.1: 死於 327K (-3.5)
   │   ├─ Bug #3 cagr Literal 不全 → 採 Option C: sharpe_ratio default
   │   │     Why: 不動程式碼，但記為待辦差異
   │   ├─ 3M with earlystop=on: 同樣死於 327K（warmup 條件不對 total_timesteps）
   │   └─ 3M noES: ⭐ best Sharpe=1.886 @ step 1.97M
   │       Decision: Crash
   │       Rationale: read_metrics Sharpe 3.77 + CAGR=0 + DD=0.99 → Sharpe-trap
   │       Lesson: best-single Sharpe 改善但 trading 意義崩盤
   │
   ├─ [Decision-2] V1 reproduce 是否必要？
   │   Hypothesis A: V2 退步 = 特徵問題（推進 data_research.md）
   │   Hypothesis B: pipeline regression（必先修才能信任 V2 結果）
   │   ├─ commit-by-commit 風險評估:
   │   │   ✓ f9a6d14 (drop Volume) → V1 cache 無 Volume 欄位 → no-op
   │   │   ✓ 0db42f6 (_raw_vol suffix) → V1 default 分支保留 → no-op
   │   │   ✓ 9325167 (monitor flow) → 不影響訓練 pipeline
   │   Decision: 跳過 V1 reproduce
   │   Rationale: regression risk 接近零；5+ 小時投資不值得；
   │              若後續多 trial 集體異常再回頭驗證
   │
   ├─ [Trial 002] clip_strategy: hard → soft (3*tanh(x/3))
   │   Why: Trial 001 失敗推論 — V2 79 features fat-tail 訊息被 hard clip flatten
   │   Δ choice: data_research.md 預設順序 #1（最關鍵維度）
   │   ├─ seed=42: ⭐⭐⭐ best Sharpe=2.003 @ step 163K（vs Trial 001 同期 -5.281）
   │   │   eval Sharpe Δ ≈ +7.3 → soft clip 對 V2 為質變
   │   │   read_metrics: Sharpe 2.07, CAGR +3062, DD 0.60, WR 1.0
   │   │   Decision: Keep
   │   │   Rationale: 首個 V2 真實 positive CAGR；非 Sharpe-trap
   │   │
   │   └─ [Decision-3] Multi-seed verify or new Δ?
   │       選 A: multi-seed 驗證（先鎖定 Keep robustness）
   │       Rationale: 子專案首個突破點；單 seed Keep 是高風險宣告
   │       │
   │       ├─ seed=123: best=-6.044 @ 163K，killed @ 1.5M
   │       │   read_metrics: Sharpe 0, CAGR -1, DD 0.995（爆倉）
   │       │   Pattern: hold-collapse
   │       │
   │       └─ seed=0: best=-0.147 @ 163K，killed @ 475K
   │           read_metrics: Sharpe 5.17, CAGR 0, DD 0.99
   │           Pattern: Sharpe-trap（同 Trial 001）
   │
   │       3-seed mean: Sharpe 2.42, CAGR 1020, DD 0.86
   │       improvement (formal) ≈ +0.367 > 0 + ΔSharpe>0 → Keep
   │       但 1/3 seed 真實獲利（seed=42 lucky breakthrough 主導 mean）
   │       Lesson: Lucky Early Breakthrough 與 Network3 Phase 5 同源；
   │              sweet spot = trajectory transient，非 stable attractor
   │
   ├─ [Decision-4] Trial 002 後續路線
   │   A. 進 Trial 003 新維度（系統性推進，可能緩解 seed sensitivity）
   │   B. 凍結並挖 sweet-spot 機制（深層改 reward / lr decay）
   │   C. 同 baseline 試 robustness 改善（PPO 區段，但 Network3 已飽和）
   │   Decision: A
   │   Rationale: 1) 系統性推進 data 維度，符合 data_research.md 工程原則
   │              2) percentile_rank 設計就是緩解 cross-regime distribution shift
   │              3) 1-2 個 Δ 後若 robust 化未改善，再回頭看 B
   │
   ├─ [Trial 003] normalize_method: zscore → percentile_rank
   │   Why: 跨 regime distribution shift 可能放大 seed sensitivity
   │   Side effect: 保留 Trial 002 的 soft clip（已驗證的 Keep 變數）
   │   Result: ❌ step 163K best=-3.37 (vs Trial 002 +2.0)；killed @ 720K
   │           read_metrics: Sharpe 3.79 (trap), CAGR -1, DD 0.96
   │   Decision: Crash
   │   Rationale: sweet spot 與 zscore 分布形狀綁定；percentile_rank 把
   │              特徵壓到 [-1,1] 均勻分布，破壞 V2 79 features 尾部不對稱
   │   Lesson: 改 normalize 整體分布形狀，比改 clip 影響更大；
   │           cross-regime stability 假設無法驗證（single seed 即 Crash）
   │
   ├─ [Decision-5] Trial 003 後續
   │   候選: A. winsorize clip / B. enable_data_volume / C. 細調 percentile_rank long_window
   │   Decision: A (winsorize)
   │   Rationale: 1) clip 維度才驗證 hard→soft 為質變，第三值值得 sanity check
   │              2) percentile_rank 失敗已警示「動 normalize 太激進」，先回 clip 維度
   │              3) volume 為新特徵組，引入更大不確定性，留待 clip 三值齊齊後
   │
   ├─ [Trial 004] clip_strategy: soft → winsorize
   │   Why: clip 維度第三值；介於 hard ±3 與 soft 3*tanh(x/3) 之間
   │   Hypothesis: ±2.5 winsorize 可能找到更精細的 fat-tail 平衡點
   │   Result: ❌ step 163K best=-6.447（clip 三值最差）；早 kill @ 180K
   │           read_metrics: Sharpe -6.17, CAGR -1（爆倉）, DD 0.877
   │   Decision: Saturate（clip 維度三值齊全：soft 唯一可用）
   │   Rationale: winsorize ±2.5 比 hard ±3 切得更狠，fat-tail 損失更大；
   │              soft `3*tanh(x/3)` 是唯一保留尾部排序的設計
   │   Lesson: clip 飽和；`none`（不 clip）暫不測 — V2 含 Kurt/Skew fat-tail 統計量，
   │           不 clip 會放大 outlier 噪音風險高
   │
   ├─ [Decision-6] Trial 005 維度選擇
   │   候選: A. enable_data_volume true / B. enable_regime_features false /
   │         C. enable_multi_scale_returns false / D. window_sizes 變動
   │   Decision: A (enable_data_volume true)
   │   Rationale: 1) data_research.md 預設順序 #5（已通過 #1 clip, 跳過 #2 normalize 後失敗）
   │              2) Volume + Microstructure 是 V2 設計核心新特徵，未測過
   │              3) 1MIN 時序的 Volume burst / OFI / Kyle Lambda 為 alpha 候選
   │              4) regime/multi_scale 已在 Trial 001-004 default=true 中驗證；
   │                 單獨關掉是 ablation 不是探索新值
   │
   └─ [Trial 005] enable_data_volume: false → true (in-flight)
       Why: 啟用 VolumeFeatures + MicrostructureFeatures（V2 核心新群組）
       Side effect: 觀測空間 79 → ~91 cols；觀測維度顯著增加
       Baseline: Trial 002 (zscore + soft + volume off)
       Pending: step 163K best 對比；warning — 高維度可能再撞 Trial 001 困難
```

---

## 軸飽和狀態總覽（V2 Δ 維度）

| 維度 | 探索值 | 狀態 |
|---|---|---|
| `clip_strategy` | hard(❌), **soft**⭐, winsorize(❌) | **飽和**：soft 唯一 trading-real positive (+2.003)；hard=-5.28, winsorize=-6.45；none 不測 |
| `normalize_method` | zscore, percentile_rank(❌) | percentile_rank Crash → zscore 確認為唯一可用 |
| `enable_regime_features` | true | 未單獨測 false |
| `enable_multi_scale_returns` | true | 未單獨測 false |
| `enable_data_volume` | false, true(in-flight) | Trial 005 探索中 |
| `enable_microstructure_features` | false (gated by volume) | 待 volume=true 後啟用 |
| `multi_scale_return_periods` | [1,5,30,240,1440] | 未細調 |
| `long_window_rank` | 5000 | 待 percentile_rank 鎖定後細調 |
| `regime_atr_high_quantile` | 0.66 | 未測 |

---

## Decision Graph 核心原則（記錄重點）

| 決策節點 | 為何 | 依據 | 已知後悔 |
|---|---|---|---|
| Bug #1 選 Option B | 純 dev tool 不污染 prod deps | 三 diagnostics 風格統一 | — |
| Bug #2 選 tool-only fix | V1 stable baseline 不動 | CLAUDE.md 規範 | — |
| Bug #3 選 Option C | 不動程式碼最快 | 用戶選擇 | Trial 001 與 Network3 多一個變數混淆 |
| 跳過 V1 reproduce | commit-by-commit 風險近零 | 三個關鍵 commit 對 V1 都 no-op | — |
| Trial 001 用 noES 跑滿 | earlystop 327K 太早殺 | warmup 計算 bug | 浪費 1 次重啟（user-A 選擇） |
| Trial 002 後驗證而非推進 | Keep 級結果需 robustness | 防止虛假突破誤導 | — |
| seed=123 早期 kill | 1.49M plateau，非 sweet spot pattern | trajectory 與 seed=42 不同源 | — |
| Trial 003 = percentile_rank | data_research.md 順序 + 跨 regime hypothesis | 系統性推進 | Crash：分布形狀整體改變太激進 |
| Trial 004 = winsorize | clip 維度第三值 sanity；avoid 重 normalize | percentile_rank Crash 警示 | clip 飽和：soft 唯一可用 |
| Trial 005 = enable_data_volume | data_research.md 順序；V2 核心新特徵未測 | clip + normalize 都飽和 | 待驗 |

---

## 關鍵已知問題（持續追蹤）

1. **Lucky Early Breakthrough 普遍存在**：Trial 001 (1.97M)、Trial 002 (163K) 都是 trajectory transient sweet spot
2. **Seed sensitivity 極高**：Trial 002 三 seed 結果跨 −1 ~ +3062
3. **Sharpe-trap 反覆出現**：高單 episode Sharpe + CAGR=0 / DD≈1 → 形式 metric 美但 trading 無意義
4. **MetricSelection issue 待處理**：cagr 在下游全支援但 params.py Literal 沒列入
5. **Sweet spot 與 normalize 分布形狀綁定**：Trial 003 證實 percentile_rank 的均勻分布
   破壞 fat-tail asymmetry，導致 sweet spot 完全消失；改 normalize 比改 clip 影響更深
6. **改 normalize 風險高於改 clip**：clip 是 post-normalize 變換，仍保留排序；
   normalize 直接改變分布形狀，PPO sweet spot 機制可能完全 invalidate

---

## 更新規範

每次新 trial 完成或方向改變時：
1. 在「樹狀歷程」相應位置新增節點（含 Why / Decision / Rationale）
2. 更新「軸飽和狀態」對應維度
3. 「Decision Graph 核心原則」新增決策列
4. 「關鍵已知問題」累加新發現或標記已解
