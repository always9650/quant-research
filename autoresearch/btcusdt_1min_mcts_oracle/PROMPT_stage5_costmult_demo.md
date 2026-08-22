# Stage 5 — 成本倍數 demo 重開 MaskablePPOWithDemo（預註冊 spec）

**定稿：2026-08-21（設計討論凍結，用戶裁決開工）。本檔於 G0/G1 執行前寫入並 commit
（L-S2-04 預註冊紀律）；判準一經寫定不得因讀數回頭修改。**

## §1 動機與定位

回應 **L-S4-04**（Stage 4 p3：Δ=1 下 BC 錨達成 98% demo 克隆，但 36/36 ckpt 破產、
train 段重放亦負——「教得會」與「付得起」完全解耦）：DP demo 為**最優**而設計，
克隆後殘差 ~2% 的不一致 × 14 bps/回合 × 高頻換倉即足以破產。Stage 5 把 demo 改為
**為容錯而設計**：只在未來視窗內能付得起 n 倍來回成本時才給方向——每段自帶
(n−1)×cost 的犯錯預算，克隆殘差有 buffer 可吃。

**定位聲明（L-LR01 碰撞）**：本 campaign **不宣稱**成本倍數標籤可監督預測（標籤
重設計軸已於 label_redesign 關閉）；只宣稱它是**比 DP demo 更好的行為先驗**
（BC 注入用）。判準看**經濟與交集**，不看克隆率——克隆率只作機制診斷指標。

## §2 標籤宇宙（36 臂）

36 = 3 出場定義 × 4 (Δ, 視野) × 3 n。

### §2-1 座標與成本

- 成本座標：`COST_PER_SIDE_TAKER = 0.0007`（7 bps/leg）→ 來回 `c_rt = 0.0014`（14 bps）。
- 障礙：`B = n × c_rt`，n ∈ {2, 3, 5} → 28 / 42 / 70 bps。
- **觸障判定座標 = gap-zeroed 1× 報酬的 additive 前綴和 S**（與 `replay_1x` 單利
  會計同座標）：`S[k] = Σ_{i<k} r[i]`，r 來自 `load_universe_ts`（縫界 r=0）。
  entry t → bar u 的損益 = `S[u] − S[t]`。Close 判定（bar 收盤才裁定，無 intrabar
  High/Low 先驗）；縫界跳空因 r=0 對標籤與重放**一致不可見**（保守）。
- h 無最短持有限制。

### §2-2 (Δ, 視野) 2×2（wall-clock 60 / 300 分鐘對齊）

| 代號 | 決策格 | 視野 W | wall-clock |
|------|--------|--------|-----------|
| d1W60  | 1min bar | 60 bars  | 60 min |
| d1W300 | 1min bar | 300 bars | 300 min |
| d15W4  | 15min block | 4 blocks  | 60 min |
| d15W20 | 15min block | 20 blocks | 300 min |

15min block = per-segment `np.add.reduceat(r, arange(0, n, 15))`（段首對齊，
沿 `s2_make_demo` DP 前例）；成交價 = block 邊界的 1min 收盤（同
`s2_make_15min_cache` 前例：15min 沿用 1min 開收盤作成交價）。

### §2-3 出場定義（皆在窗 (t, t+W] 內、additive S 座標）

令 `D_u = S[u] − S[t]`，u ∈ [t+1, t+W]：

1. **first_touch（ft）**：先碰哪邊算哪邊——最小 u 使 `D_u ≥ +B`（→ +1）或
   `D_u ≤ −B`（→ −1）；持有 [t, u)，於 u 出場。時限內未碰 → 0（不進場）。
2. **MFE（mfe）**：`up = max_u D_u`、`dn = −min_u D_u`；若 `max(up, dn) ≥ B` 取
   較大者方向（平手 → 0，度量零事件），出場於該向極值的 **argmax bar**（首次
   達到極值處）；持有 [t, u*)。否則 0。
3. **horizon_end（he）**：`|D_{t+W}| ≥ B` → 方向 = sign，持有 [t, t+W)；
   `t+W` 超出段尾 → 0（保守，不進場）。

### §2-4 路徑構造（逐 bar 持倉 {−1, 0, +1}）

貪婪順序掃描：`t = 0` 起；bar t 觸發 → 填 `target[t:exit] = dir`、跳至
`t = exit`；未觸發 → `t += 1`。出場 bar 即可重新評估（允許直接翻倉；
legs=2 由 `replay_1x` 記帳）。標籤**逐 (fold × split) 段獨立計算**（窗於段尾
截斷，不跨 train/valid 邊界——與 DP demo per-fold 物化前例一致）。

構造保證（G0 sanity assert）：ft / mfe / he 每段 gross ≥ B ⇒ 每段
net ≥ (n−1)×c_rt > 0 ⇒ 36 臂 G0 必然全正。**G0 非 gate、僅實作 sanity。**

「≥5」倍數**非**生成參數：是 G2/G3 對 mfe / he 臂選配的實現倍數多類加權頂桶。

### §2-5 物化

`Datas/s5_labels_{fold}_{split}_d{Δ}.parquet`（16 檔 = F1–F4 × {train,valid} ×
Δ∈{1,15}）：欄 `ts`（1min 為 bar ts；15min 為 block 首 bar ts）+ 18 標籤欄
`{ft|mfe|he}_W{W}_n{n}`。生成器 `tools/mcts_oracle/s5_costmult_labels.py`；
裁決儀 `tools/mcts_oracle/s5_g01_replay.py` **只消費 parquet**（重算 r 後 assert
ts 對齊），保證裁決對象 = 物化標籤。

## §3 Gate 漏斗（預註冊判準）

### G0 — demo 自身重放（sanity，非 gate）

每臂 × F1–F4 × {train, valid} 以 `replay_1x`（含段末平倉）重放，含成本。
報：net/gross bps、段數、bar 覆蓋率、段長分佈、per-segment PnL、long share。
assert：每段 gross ≥ B − 1e-9（構造保證）；違反 = 實作 bug，停工修復。

### G1 — jitter 容錯（**真 gate**；複用 `dh_constrained_dp.replay_1x/jitter_replay`）

對每臂 × fold × split：

- **(a) 整體平移**：j ∈ {1, 2, 5, 10} bars（`jitter_replay`；bar 單位為主報，
  wall-clock 於報告註記——15min 臂 j 根 = 15j 分鐘）。
- **(b) 逐段隨機 jitter**：每段進出場**各自獨立**延遲 `d ~ DiscreteUniform{0..j}`，
  j ∈ {2, 5, 10}；50 draws（seed = 0..49 固定）；段重疊時後段進場優先覆寫、
  延遲後長度 ≤ 0 的段剔除；報 mean 與 p10 net。
- **(c) 漏段模擬**：每段獨立以 x% 機率丟棄，x ∈ {10, 25, 50}；50 draws；報 mean。

**臂級 kill 判準（寫死，執行前定）**：

- **K1（主 kill）**：任一 valid fold `net(j=1) ≤ 0` → 臂紙上關閉，零 GPU。
- **K2（段 jitter kill）**：pooled valid（F1–F4 net 加總）之 (b) j=2 `mean ≤ 0`
  → 臂紙上關閉。
- 存活 = 同時通過 K1 + K2。**G1 必要非充分**：存活≠升格，僅取得 G2/G3 入場券。
- (c) 為線性 sanity 診斷，非 kill。

**預測 P-S5-1（執行前登記）**：mfe 臂 G0 最漂亮（出場在極值），但 (b) 出場
jitter 後衰減最陡——oracle 出場不可執行；ft 臂衰減最平（障礙觸碰後的延遲
出場只吃 post-touch drift，不吃 excursion 回吐）。

### G2 — MI probe（**期望校準，非否決 gate**；只跑 G1 存活臂）

- 標籤 = 該 bar 的 demo 三類 {−1, 0, +1}；obs = market-only GBDT
  （d15 臂用 15min v5 cache 特徵、d1 臂用 1min v5 139 特徵；同 B2/imbalance 管線）。
- 方法照 `feedback_icmi_balanced_method`：**mi_nat + mi_bal 雙報、各配自身
  shuffled null**；one-vs-rest AUC；禁 resampling。
- probe 的 valid 交集率 = **G3 預測天花板**：G3 若超出 → 歸因行為先驗（BC），
  非可預測性。低 MI **不否決**（demo 是行為先驗不是預測宣稱）。
- mfe / he 存活臂選配：實現倍數多類版（≥5 倍頂桶）供 BC 樣本加權。

### G3 — PPO + BC（只收 G1 存活的少數臂）

- **sequential，禁並行訓練**（`feedback_no_parallel_training`）。
- 錨配方 = L-S4-01：`dqfd_bc_coef` 1.0 → 0.1@1.5M **恆值不歸零**。
- BC 設計：非零段全錨；0 類抽樣降權至方向類 1:1（比例入 config）；轉折鄰域
  0 類保留加權；倍數類別 → BC 樣本權重 / margin，**action 維持 {sell, buy, hold}**。
- 對照必含 crypto_universal TSMOM（4H L=168h；L-S4-02 規則化佔位）。
- **RL 正讀數宣稱前置 = L-S2-04 三件套**：①split-selection（valid 前半選/後半
  裁）②best ckpt ±1 鄰點穩定 ③train 段重放為正。缺一不得宣稱正讀數。
- **交集統計（用戶裁決版）**：模型活躍區間 ⊆ demo 段（邊界容差 ±2 kline）**且**
  該區間重放收益為正才計命中；circular-shift null 必配；報 bar 級覆蓋率＋
  進場延遲分佈＋capture ratio；多空分開報；跨 Δ 比較容差 wall-clock 對齊雙報。

## §4 產出

- `reports/stage5_g0g1.tsv` — 36 臂 × fold × split G0 主表。
- `reports/stage5_g1_jitter.tsv` — (a)(b)(c) 全曲線。
- `reports/stage5_g0g1.md` — net(j) 衰減曲線總表＋存活名單＋P-S5-1 裁定。
- research_tree.md 節點同步。

## §5 資料與凍結紀律

- 1min 宇宙 = `oracle_signals/BTCUSDT_1min_D60_{train,valid}.parquet`
  （`load_universe_ts`；dev < 2022-01-01）。**test 2022+ 凍結不碰**
  （`feedback_frozen_test_discipline`）。
- fold 切分 = `wf_folds.json`（F1–F4 expanding）。

---

## §7 G2 執行參數 addendum（2026-08-21，用戶裁決「G2 全部執行」；本節於 G2 執行前 commit）

- **臂集**：全 36 G1 存活臂（K1/K2 未 bind，形式存活即入場）。
- **估計器**：HGB 自然先驗 fit（`GBDT_KW` 慣例參數，seed 0）；MI = Barber–Agakov
  MI_LB（`sequence_joint_probe.mi_lower_bound`，H(y)−CE nats）。**mi_nat** = 自然
  權重；**mi_bal** = 以 (1/3)/π_y 樣本權重之加權 CE 對 ln3（單一 fit、雙權重評估
  ——鏡像 L-IMB01 表列重加權協定）；**null** = 20 個 deterministic circular-roll
  offsets（roll 預測 proba 對 label），mi_nat/mi_bal 各配自身 p95。
- **AUC**：one-vs-rest（+1/−1 各對 rest，Mann–Whitney）；另報 balanced accuracy。
- **交集率（G3 預測天花板）**：valid argmax 路徑 → 活躍區間 ⊆ demo 段（±2 bar
  容差）**且**區間單獨重放（gross − c_rt）> 0 → 命中；報 seg_hit_rate、demo bar
  覆蓋率、capture ratio（pred 路徑重放 net / demo net0）、進場延遲分佈、多空分開；
  circular-shift null（20 offsets）p95 必配。
- **特徵對齊**：d1 臂 = 1min v5 cache（139 特徵）ts 直接 join（缺列 pred=0，join
  覆蓋 assert >0.98）；d15 臂 = 15min v5 cache 特徵，block k 取 bar_close ≤ block
  決策時點（block 首 1min bar 收盤）的**最後一根已完成 15min bar**（backward
  searchsorted，零 lookahead；段對齊 block 與 calendar bar 錯位平均 ~7.5min 屬
  staleness 非洩漏，報告揭露）。
- **判準**：期望校準非否決——無 kill；讀數供 G3 歸因（交集率=天花板）與臂選擇。
- **mfe/he 實現倍數多類版（選配）**：遞延至 G3 臂選定後，僅對入選臂執行
  （BC 樣本權重配置用）。

---

## §8 G3 執行 addendum（2026-08-21，用戶裁決「依序從最有機會的臂開始執行，v5 dataprocess」；本節於訓練前 commit）

- **臂序（G1 sj10 retention 降冪，逐臂 sequential、臂間先裁決再續）**：
  1. `he_d1W300_n3`（sj10 0.980；n2/n5 同質取中位 n 代表）
  2. `he_d1W60_n3`（0.898）　3. `mfe_d1W300_n3`（0.762）　4. 之後依 retention
  表往下，臂臂皆先 F3 後 F4；G1 無 buffer 臂（sj10<0.4）除非用戶再裁決不投。
- **每臂協議（沿 Stage 4 p3 管線，單變數=demo 內容）**：1MIN env、obs=1min v5
  cache 139 特徵（`--data.processor_version v5`，enable_data_process=false 讀
  cache）；config=`btcusdt_1min_s5.yaml`（基底 s4 p3 版逐欄一致：forcing
  W240/p0.00133、λ_BC 1.0→0.1@1.5M 恆值、raw_pnl_dense、3M steps、eval 20）；
  fold F3 先行（seed 42）→ F3 過 gate 才展開 F4 + seed 複製（s0/s123）。
- **demo 物化**：`s5_make_demo.py` — s5_labels train 段 → cache bar_close
  backward-lookup（逐字沿 s2_make_demo Δ=1 慣例）→
  `Datas/s5_demo_{fold}_{arm}.parquet`（schema 同 s4 + 新欄 `bc_weight`）。
- **BC 加權（比例入生成 config，訓練端 flag `dqfd_bc_use_weights` 預設 off）**：
  方向 bar w=1；轉折鄰域 ±2 bar 內 0 類 w=1；其餘 0 類
  `w0 = clip((zero_ratio×n_dir − n_near0)/n_far0, 0.01, 1.0)`（zero_ratio=1.0，
  **cap 1.0=只降權不升權**——0 類為少數的臂（如 he_d1W300 覆蓋 ~96%）自動退化
  為全 1 權重=Stage 4 配方原樣，密集 0 類臂（ft 短窗）才實際降權）；倍數多類
  加權維持選配，首臂不啟用。BC loss 改加權 CE（Σw·nll/Σw）；權重欄缺席或
  flag off → 與 Stage 4 bit-for-bit 同行為。
- **裁決（沿 s4_run_1min.sh 全套）**：best/final + 全週期 ckpt argmax + τ sweep
  + train 段重放（L-S2-04 (c)）+ demo 一致率三點；**新增 G3 交集統計**（spec §3：
  活躍區間 ⊆ demo 段 ±2 bar 且區間重放為正、circular-shift null、bar 覆蓋、
  進場延遲、capture、多空分開）——超出 G2 null 水位（he_d1W300_n3 hit null
  p95 ≈ 0.07–0.13）之部分歸因 BC 行為先驗。對照=crypto_universal TSMOM
  （4H L=168h 同 fold valid 重放）與 always-long。
- **正讀數宣稱前置**：L-S2-04 三件套全套；經濟 gate 沿 Stage 4（AL、shift-null、
  集中度 <50%、鄰點穩定）。輸出 `reports/stage5_g3_results.tsv`／
  `stage5_g3_agreement.tsv`／報告 `stage5_g3.md`。
