# Design — well_bcretest1（修儀器重測 BC × raw-vs-feature 可分性 × 持有長度 break-even 篩子）

> **預登記凍結（2026-09-18；用戶裁決開井，prompt `PROMPT_well_bcretest1.md` @48b9042）**。承接 L-S6B-03（克隆率 0.99 = 起點記憶）、L-WTS1-01 (e)（6b 好壞觸發只由 vol 決定）、L-S5-03（教得會 ≠ 付得起）、L-LH1-01（κ 是路徑濾網、vol 捷徑在讀出器側）、L-SSL01（價格內表徵層對方向類標籤收口）。
> 零 frozen 讀取（BTC dev < 2022-01-01；U9 不用）。三段順序固定 P1 → P2 → P3，每段 report 落盤後 STOP。
> 打破的共同假設：(P1) 先前所有「可分性」讀數都以 **dataprocess 工程特徵**為觀測（Part C / G2′ / wts1 P2）——從未用**原始走勢**當輸入；(P2) 先前所有「克隆率」讀數都在**固定起點 episode** 下量（L-S6B-03）；(P3) 先前所有短單井都把持有長度當自變數掃、沒有把 (μ, c, h) 寫成一條事前不等式。

## P1 — raw-vs-feature 可分性三臂（零訓練 / 極輕訓練）

### 問題
同一批 6b 好 / 壞觸發，在進場格的觀測換成原始 OHLCV 走勢視窗後，好壞是否比 v5 工程特徵更可分？（用戶假設：「好的走勢不一定對到好的 feature」→ dataprocess 可能丟掉走勢資訊。）

### 座標（二選一：**BTC 4 折**；理由）
- 沿 **Stage 6b Part C**（`s6b_g2_mi_probe.py part_c`）：BTC 1-min dev < 2022、F1–F4（`wf_folds.json`）、觸發表 `Datas/s6b_trigs_{fold}_{split}_d{1,15}.parquet`（`good` bool；`s` = grid 索引、`v` = 方向）。
- 理由：(a) 臂 (i) 可與凍結的 `stage6b_g2_pairdisc.tsv` **逐格對帳**（P0 gate），把「輸入不同」與「儀器不同」嚴格分離；(b) v5 1-min / 15-min 特徵 cache 只有 BTC（U9 沒有 139 維 v5 cache，臂 (i) 在 U9 不存在）；(c) Part C 讀數（AUC 0.50–0.59、12/14 不可分）就是本井要挑戰的對象。U9 複驗不做（無臂 (i) 對照即無法回答問題）。
- 代表臂 12 = {donch, zz, engulf} × {he, mfe} × {d1W60, d15W300}，n=3 κ=0.4（`{src}_{exit}_n3_c40`）。樣本 = 該臂全部觸發（好 = `good`），train 段 fit → valid 段評估；train 1.2k–3.7k、valid 250–540（valid 好觸發 31–175）。

### 觀測（臂）
決策點 = grid ts + 1 min（進場 bar 收盤；Part C 同）。所有臂同一批樣本、同一折、同一讀出器設定 `GBDT_KW`（HGB max_iter 250、lr 0.1、63 leaves、l2 1.0、early stop 10%、seed 0）。
| 臂 | 輸入 | 維度 |
|---|---|---|
| **FEAT**（i） | v5 進場格特徵（d1 = 1-min cache 對齊 bar；d15 = 最後已完成 15-min cache bar）+ v | 139 + 1（Part C 逐字） |
| **RAW60 / RAW240**（ii-GBDT） | 進場 bar（含）往前 L ∈ {60, 240} 根 1-min raw OHLCV，每根 5 通道：log return / σ、上影 / σ、下影 / σ、實體 / σ、log(V / V̄₂₄₀)；σ = 進場前 240 根 1-min log return 的 trailing std（單一標量，保留窗內形狀）；**有號通道乘 v、v=−1 時上下影對調**（方向對齊，樣本效率）；另加 v 欄 | L×5 + 1 |
| **CNN60 / CNN240**（ii-conv） | 同上張量 (5, L) | Conv1d(5→16,k5)-ReLU-MaxPool2-Conv1d(16→32,k5)-ReLU-GAP ⊕ v → Linear；Adam 1e-3、wd 1e-4、batch 64、≤ 60 epochs、train 尾 10% 時間序 early stop（patience 8）、pos_weight 類別平衡、seed 0、CPU 確定性 |
| **COMB60 / COMB240**（iii） | FEAT ⊕ RAW-L 攤平 | 140 + L×5 |
| **VOL**（vol 捷徑基線，必配） | ATR15（Wilder 20 @15-min TF，決策點前最後已收盤 15-min bar）/ C15 + v | 2；另報 ATR 單變數秩 AUC |
| **RAWSUM**（報告層補充，不進判準） | raw 視窗手工摘要：v·累積報酬 @{5,15,30,60,240}、RV @{15,60,240}、影線 / 實體均值、量比、|r| 最大 | ~16 |

d15 臂 raw 視窗同樣結束於 grid ts 的 1-min bar（= 進場價所在 bar），較 15-min 特徵 bar 多 1 分鐘資訊（300-min 視界下可忽略，記錄）。raw 視窗由 `Datas/BTCUSDT_1min_OHLCV.npy` 以 Date searchsorted 取前 L 列（缺 bar 以 ffill close 平 bar 補，並記錄比例）。

### 讀數與判準（沿 S6 §4 / Part C 凍結）
- 每 (臂 × 折 × 輸入)：valid AUC；null = label-shuffled 20 抽 p95（rng [12, arm_key, draw]，Part C 同）；**可分** ⇔ AUC > p95 於 ≥ 3/4 折。
- 輸入間比較（48 cells = 12 臂 × 4 折）：ΔAUC 的中位數、> 0 的 cell 數（二項 null 48 cells 95% 帶 [17, 31]）、逐臂 ≥ 3/4 折同號數。
- **P0 gate**：FEAT 臂 48/48 cells 與 `stage6b_g2_pairdisc.tsv` 的 `auc` 四位小數相同（儀器同一性）。

### 三種結論（預先寫死的判定規則）
- **C-A「資訊不在價格」**：RAW-GBDT、CNN、COMB 三者對 FEAT 的 ΔAUC 中位數皆在 ±0.02 內 ∧ 任一輸入的可分臂數 ≤ 2/12 ∧ 最佳輸入 − VOL 的中位 ≤ +0.03。
- **C-B「dataprocess 丟資訊」**：RAW（GBDT 或 CNN 任一）− FEAT 中位 ≥ +0.03 ∧ > 0 於 ≥ 32/48 ∧ RAW 可分臂 ≥ 4/12。
- **C-C「工程特徵有加值」**：FEAT − RAW（兩種讀出皆）中位 ≥ +0.03 ∧ > 0 於 ≥ 32/48 ∧ FEAT − VOL 中位 ≥ +0.03。
- 三者皆不成立 → `mixed`，原樣報告、不下結論。

### 凍結預測（寫入後不得改）
- **P1-0（P0）**：FEAT 臂 48/48 與 Part C 逐格四位小數相同。
- **P1-1（主）**：**C-A 成立**——RAW60 / RAW240 GBDT 對 FEAT 的 ΔAUC 中位在 [−0.02, +0.02]，> 0 cells 落 [17, 31]；任一輸入可分臂 ≤ 2/12（Part C 的 FEAT 只有 engulf_he_d1W60 3/4 折）。
- **P1-2（vol 捷徑）**：VOL 臂 d1W60 六臂 AUC 0.55–0.62（ATR 高 → good 多；wts1 P2 supp 五分位 2×）、d15W300 六臂 0.47–0.55；**FEAT − VOL 中位 ≤ +0.03**（d1W60 子集）= Part C 的可分性主要是 vol 捷徑。
- **P1-3（讀出器）**：CNN − RAW-GBDT 中位 ≤ 0（n_tr 1–4k，conv 沒有樣本優勢）；RAW240 − RAW60 中位 ≤ +0.01（更長視窗只加噪音維度）。
- **P1-4（互補）**：COMB − max(FEAT, RAW) 中位 ≤ +0.01（無互補資訊）。
- **P1-5（對用戶假設的預答）**：「好的走勢不一定對到好的 feature」在**這個標籤**上不會顯現——不是 dataprocess 丟了資訊，而是進場前 60–240 根走勢裡沒有「未來 60 / 300 min 會達成 n×14 bp 且乾淨」的資訊，任何編碼都讀不出；若 P1-1 反預測（C-B 成立），則 L-S6B-01 的「不可分」需加註「以 v5 為觀測」、P2 的 BC 應改以 raw 視窗為 obs。

工具 `tools/well_gen/wbr1_p1_sep.py`；輸出 `reports/wbr1_p1_cells.tsv` + `reports/wbr1_p1_sep.md` → STOP。

## P2 — 修儀器重測 BC（預註冊；P1 裁決後執行）

### 工程（flag-gated，預設關）
- `hp.run.random_episode_start: bool = False`、`hp.run.min_episode_len: int = 0`（0 = 不限）。開啟時 `BaseTradingEnv.reset()` 的起點 `t0 ~ U[slide_window, N − min_episode_len]`（env 的 `np_random`，seed 沿 `hp.run.seed`），obs buffer 以 `[t0 − slide_window, t0)` 填充；`save_result` / trade_log 的 Date 對齊改用 `_episode_start`；eval env 永遠固定起點（valid 全段一次）；demo 標籤查表沿 datetime 對齊（不依賴 step 編號）。
- Smoke：預設關時 500 步 reward / obs / trade_log 逐 bit 等於 flag 不存在時；開啟時 10 次 reset 起點分佈覆蓋 ≥ 5 個不同 50k 區間。

### 訓練
demo 臂 `s6b_demo_he_d1W60_n3_c40` F3 seed 42，配方沿 `configs/btcusdt_1min_s5.yaml` + `s6b_run_g3.sh` 對應參數，3M 步，只開 `random_episode_start`（`min_episode_len` = 50,000）；禁並行；每 30 分監控。

### 量測（主指標＝轉換層）
`tools/mcts_oracle/s6b_transition_timing.py` 擴充：train 隨機抽 ≥ 10 個 50k-bar 視窗（rng seed 0，排除起點前 20k）+ valid 全段；六類轉換 recall@n / precision@n（n ∈ {0,1,2,3,5,10}）配 **chance baseline** = 模型該類轉換每 bar 頻率 × (2n+1)（precision 的 chance = demo 該類每 bar 頻率 × (2n+1)）；每日轉換次數 demo vs model、多餘轉換 / 日（未配對）；逐 bar 一致率只作輔助；ckpt = final 與 best；對照 = L-S6B-03 固定起點臂同儀器重算。

### 凍結預測（寫入後不得改）
- **P2-1（主）**：隨機起點後 train 主體（10 窗中位）recall@3 **≤ 2× chance**（BC 學 P(a|obs)、標籤對 obs 的 MI ≈ 0：L-S6B-01 mi_nat ≈ 0）；valid recall@3 ≤ 2× chance。
- **P2-2**：起點區塊（train 前 2,700 bars）一致率由 0.97+ 降到 < 0.7（記憶被打散）。
- **P2-3**：模型每日轉換次數仍 ≥ 1.5× demo（活躍度不由起點決定）；train / valid gross 段外仍為負。
- **升級條件**：recall@3 ≥ 5× chance ∧ valid ≥ 2× chance → 「起點記憶」不是唯一機制，開討論。

## P3 — break-even 篩子入 `_common.md`（純文件；P2 裁決後執行）
W* = 2c / (μ − h)；μ ∈ {0.3, 0.7, 1.5} bps/h × c ∈ {maker 2, taker 7} × h ∈ {0, 0.02, 0.1} bps/h；來源：W1 bps/day（μ）、wf1 funding 拖累（h ≈ 0.02）、L-S6M-01（maker 有效成本 ≈ taker）。條款：新提案先報 (μ, c, h, W) 過不等式 μ·W > 2c + h·W；先探討持倉成本下可行性，避開 h 的方法（現貨對沖 / 收 funding 腿）列為後續。

## 紀律
零 frozen；程式碼 flag-gated 預設關；spec / code / exp / docs 分層 commit；預測寫死不回改；儀器修正（P2 隨機起點、P2 量測工具）與判準回改嚴格區分——P2 只改「怎麼量」不改「什麼算克隆」；克隆率宣稱一律轉換層 + chance baseline + 多窗。
