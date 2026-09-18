# PROMPT — well_bcretest1（修儀器重測 BC × raw-vs-feature 可分性 × 持有長度 break-even 篩子）

> 用戶 2026-09-18 裁決開井。承接 well_trendsess1（L-WTS1-01）與 Stage 6b G3 post-hoc（L-S6B-03）。
> 本檔為新對話的啟動 prompt；執行前先依 `autoresearch/_common.md` 讀 baseline §C 的 L-S6B-01/02/03、L-WTS1-01、L-S5-03、L-LH1-01、L-SSL01，以及記憶 feedback_transition_precision_metric / feedback_bc_retest_random_start。

## 背景（三句）
1. Stage 6b G3「demo 臂克隆率 0.99」是 episode 固定起點的記憶（`base_trading_env.reset()` 從 slide_window 起步 + 高破產率 episode → 訓練分佈塌縮到 train 段首）；train 主體逐 bar 一致率 0.46–0.58、valid 0.39 ≈ 隨機；買賣點轉換 recall@3 僅 10–21%（train，含起點區）/ 3%（valid，= 隨機命中底線）。
2. 6b 好 / 壞觸發（n × 14 bp 標籤）在進場點以 v5 工程特徵不可分（AUC 0.50–0.59）；good% 唯一有效預測量是當下波動度（11% → 21.5% 跨五分位）。**尚未測**：原始 OHLCV 走勢視窗是否比工程特徵更可分（用戶假設「好的走勢不一定對到好的 feature」）。
3. 短單死因是 break-even 持有長度：W > 2c / (μ − h)，saga 實測 μ ≈ 0.7 bps/h、h（funding）≈ 0.02 bps/h → taker ≈ 20 h、maker ≈ 6 h；本井把它寫成篩子，並**先探討持倉成本下的可行性，後續才討論能否避開持倉成本**。

## 三段任務（順序固定；P1 → P2 → P3；每段 report 落盤後 STOP 等裁決再開下一段）

### P1 — raw-vs-feature 可分性三臂（零訓練或極輕訓練，一天內）
- 樣本：6b 好 / 壞觸發，代表臂 n=3 κ=0.4（he 與 mfe、d1W60 與 d15W300 各一），進場源 donch / zz / engulf；座標沿 well_trendsess1 P2（U9 1-min 2020–24，`tools/well_gen/wts1_p2_labels.py` 的 `triggers()` / `classify_vec()`；或 BTC dev < 2022 沿 6b 折 F1–F4，二選一並說明理由——建議 BTC 4 折以與 Part C 讀數同座標，U9 作複驗）。
- 三臂輸入（同一批觸發、同一折、同一 GBDT 設定 `GBDT_KW` seed 0）：(i) v5 工程特徵（進場格 139 維）；(ii) raw OHLCV 視窗：進場前 60 / 240 根 1-min 的正規化報酬、影線、實體、量（除以 trailing ATR 或 rolling std），GBDT 一版 + 小 CNN/1D-conv 一版；(iii) (i)+(ii)。
- 讀數：valid AUC、label-shuffled null p95（20 抽）、逐折可分 ≥ 3/4 判定（沿 S6 §4）；**必配 vol 對照臂**：只用 ATR15 單特徵的 AUC（vol 捷徑基線）。三種結論預先寫死：(ii) ≈ (i) ≈ vol 基線 → 資訊不在價格；(ii) > (i) → dataprocess 丟資訊；(i) > (ii) → 工程特徵有加值。
- 凍結預測 P1-1～P1-4 由執行 agent 在 design.md 寫死後才跑。

### P2 — 修儀器重測 BC（flag-gated，一次 3M 步訓練 ≈ 5 h，禁並行）
- 工程：`hp.run.random_episode_start`（預設 False，不動既有路徑）→ `reset()` 起點於 [slide_window, N − min_episode_len] 均勻抽樣；`min_episode_len` 可設；smoke 測試證明預設關時行為逐 bit 不變。
- 訓練：demo 臂 `s6b_demo_he_d1W60_n3_c40` F3 seed 42，配方沿 `btcusdt_1min_s5.yaml`，只開隨機起點。
- 量測（主指標，沿 feedback_transition_precision_metric）：`tools/mcts_oracle/s6b_transition_timing.py` 擴充——train 隨機抽 ≥ 10 個 50k-bar 視窗（排除起點前 20k）+ valid 全段；轉換層 recall@n / precision@n（n = 0,1,2,3,5,10）**配 chance baseline** = 模型該類轉換每 bar 頻率 × (2n+1)；每日轉換次數 demo vs model、多餘轉換/日；逐 bar 一致率只作輔助。
- 凍結預測（執行前寫死）：隨機起點後 train 主體轉換 recall@3 落在 chance baseline 的 2× 以內（BC 學 P(a|obs)，標籤 MI ≈ 0）；若 recall@3 ≥ 5× chance 且 valid 亦 ≥ 2× chance → 「起點記憶」不是唯一機制，升級討論。
- 經濟面不設 gate（教材未來驗證）；報告 gross 段內 / 段外分解。

### P3 — break-even 篩子入 `_common.md`（純文件）
- 表：W* = 2c / (μ − h)，μ ∈ {0.3, 0.7, 1.5} bps/h × c ∈ {maker 2, taker 7} × h ∈ {0, 0.02, 0.1} bps/h；附 saga 實測來源（W1 bps_day、wf1 funding 拖累、L-S6M-01 maker 有效成本 ≈ taker）。
- 條款：任何新提案先報 (μ, c, h, W) 並過不等式；**持倉成本 h 的可行性先探討，避開 h 的方法（現貨對沖 / 收 funding 腿等）列為後續**。

## 紀律
零 frozen 讀取（dev < 2024-12-11 / BTC dev < 2022-01-01）；程式碼走 worktree、flag-gated 預設關；spec / code / exp / docs 分層 commit；P1 → P2 → P3 每段 STOP；預測寫死不回改；儀器修正與判準回改嚴格區分；克隆率宣稱一律轉換層 + chance baseline + 多窗。產出：`autoresearch/well_bcretest1/{design,research_tree,closure}.md`、`reports/`、baseline §B/§C/§D、記憶同步。
