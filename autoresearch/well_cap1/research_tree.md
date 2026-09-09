# well_cap1 研究樹 — 容量/流動性 sizing 井（Track S）＋ 密度洞補格（Track I）

> 定位（用戶裁決 2026-09-09，三項）：R-WS1-01 標記但不進 live 監測（Track R，已於 cc61fac 完成）；
> 同意重開注入軸補 well_session1 P2 量到的**唯一**密度洞格點（Track I，1 個 3M RL run）；
> 同意開 sizing 井但問的是**容量/成本座標**、非已封死的 alpha sizing（Track S，零訓練起步）。
> 命名：`wc1` 已被 well_clock1 佔用 → 工具 `wz1_*`、報告/TSV `wc1x`。

```
well_cap1
├─✓ P0 | 兩軌共同審計：I0-b 標籤對帳硬 gate ＋ S0 代理驗證/接線 ＋ Track R 文字確認
│      | I 軌 6 檢查全 PASS（s5 144 欄 / s6b 576 欄 / stats 576 列逐 bit、27,352 段構造 0 違反、
│      | 密度 940.0 精確複現 ws1 P2）→ **可進訓練**
│      | S 軌：frozen 陷阱已切（raw npy 到 2026-06-11 → 切 2024-12-11）；**代理雙 gate 半過**——
│      | cross-symbol τ=0.889 過（規劃時已抽查、非預測），**within-symbol ρ 中位 0.056 ≪ 0.50 不過**
│      | ＝ DV 在**時間維度追不動簿深**（pooled ρ 0.804 全是跨幣 level 差）→ 依 spec 預註冊條款
│      | S1/S2 限 2023-01+（≈1.9 個 W1 fold），報告頭須寫明樣本限制
│      | Keep → [report](reports/wc1x_p0_audit.md) · [S0](reports/wc1x_s0_audit.md)
├─⌛ P1 | Track I：addendum 預註冊 → demo_he_n8_c40 F3 s42 3M 訓練（單變因 n: 3 → 8）
├─◐ P2 | Track S S1：容量曲線（AUM 掃描 × EW/LW/CAP ＋ CAPflat 對照）
│      | gate 形式上過（AUM* 比值 ≥ 11.9、EW 美元損益 10 M 見頂 2.58 $M/yr、CAP q20 100 M 仍升 45.5）
│      | **但 CAPflat（liquidity-blind 固定 clip 上限）給 46.8 ＝ 逐幣簿深資訊邊際 ≈ 0**；
│      | LW（真正的按流動性分配）Δ(alpha mix) −0.306 落在 size-matched null 帶內 ＝ 集中度機制
│      | Keep+GateFail → [report](reports/wc1x_s1_capacity.md)
├─✗ P3 | Track S S2：簿深條件化 universe（θ ∈ {0.10,0.20,0.33}，PIT trailing-90d 校準）
│      | 字面 3/9 過 gate 但**全在 AUM=100 M**（base Sharpe −8.93 / −472 $M/yr 的災難，
│      | 剔除後仍 −6.6 ～ −7.5）；W1 可行區（≤10 M）5/6 格 Δ 為負；Δ(alpha mix) 全負；
│      | **疊在 S1 的 clip 上限之上 9/9 格為負（−0.324 ～ −0.012）＝ 有害不是零增量**
│      | GateFail（P-C-5 字面推翻、實質兌現 L-UG01）→ [report](reports/wc1x_s2_universe.md)
├─✗ P4 | Track I I2：demo_he_n8_c40 F3 s42 3M（單變因 n: 3 → 8，密度 1898 → 940）
│      | **P-I-2 主要可證偽點被推翻且方向相反：EARLY_STOP 75/75（n=3 錨 72/75）**
│      | ＝填洞不但沒切斷破產迴路，反而更普遍；P-I-3 亦推翻（−231 vs 預測帶 [−100,−25]）；
│      | P-I-1/4/5 兌現（克隆 0.978 over 獨立基線 0.336、econ gate 0/75、弱錨不優於退火）
│      | GateFail → [report](../btcusdt_1min_mcts_oracle/reports/stage6b_g3b.md)
├─✓ P2b| Track S S1b：上限水位掃描（用戶裁決後追加，零訓練）
│      | 最適上限按 AUM 線性縮放 ≈ AUM 的 1–2 %（待決是無量綱比例非美元數字）；
│      | 依簿深設上限只贏 2/5 點（+0.1 vs −1.4/−10.6/−24.1）＝ 簿深買不到東西；
│      | 損益隨 AUM 續升但**不可宣稱**（超網格 + fold 穩健性隨上限放鬆崩壞 −48.2/+38.2）
│      | Keep（記錄件 R-WC1X-01）→ [report](reports/wc1x_s1b_capsweep.md)
└─✓ P5 | 三軌裁決表 → [verdict](reports/wc1x_p5_verdict.md) · [closure](closure.md)
       | R 已結；I 注入軸關閉（強化版，§9.5 條款用盡）；S 容量座標收口（L-WC1X-01）、S3 不開
```

## P0 揭露的新事實（S1 必須帶著走）

1. **流動性代理是跨幣的、不是跨時的**：ρ_within 逐幣 −0.209（BTC）～ +0.685（SOL），中位 0.056。
   BTC 為負 = 成交額尖峰時簿深反而薄。→ 任何「用 trailing DV 當簿深代理」的做法只能用在
   **標的排序**，不能用在**時點加權**；S1 的 LW 權重因此只用長視窗 trailing 中位（排序用途），
   成本面一律直接讀簿深。
2. **儀器界限**：clip 耗盡 ±5 % 帶時 `slip_bps` 回 NaN ＝「有界成本下不可執行」，非 0 亦非可外推。
   pooled 耗盡率 $1M 0.0 % / $3M 0.8 % / $10M 41.5 % / $100M 77.7 % → S1 的 AUM 掃描必須把這些
   格子記為 not-executable，不得靜默丟棄（否則容量曲線會被倖存者偏誤抬高）。
