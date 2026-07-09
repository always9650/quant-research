# BTC 1MIN v3（B 臂 stable-47）× bankruptcy_penalty / ent_coef 軸清帳 — 預登記協定

> 日期：2026-07-09（訓練開始前凍結）
> 性質：**清帳/關軸 campaign**。ent_coef 上方向與 bankruptcy_penalty 劑量是 baseline §B
> 「仍未飽和」清單的殘存軸。先驗 = RL NoGo 不變（根因 A 缺 edge，L-SPOT01/L-MO16）。
> 成功判準只認**經濟正轉**，不認「交易變多 / 崩潰變晚」。
> 上游：`autoresearch/feature_diag/btcusdt_1min/stat_tests/paper_stable47_stability_and_ablation.md`
> （stable-47 stability battery + RL ablation）、`ablation_plan.md`（B 臂 47 欄 drop 清單）。

---

## 1. 觀測固定：B 臂 stable-47

編輯 `modules/Fit_Model.yaml` BTCUSDT `drop_column` 為 `ablation_plan.md` 的 47 欄清單
（= 94 − h5∩h30∩h60 stable core），**整個 campaign 期間維持**，全部結束後
`git checkout -- modules/Fit_Model.yaml` 還原（repo 預設 = C 臂 BB_Width×3，不得鎖成 B）。

理由：ablation 已證 B≥A 無損（6/6 runs 終態嚴格相等）＋ 低噪音測試床。
速度增益實測僅 ~3%，非選擇理由。

## 2. 上輪 tfevents 實測錨點（本 campaign 判讀基準，直接引用）

- 6 ablation runs entropy（`train/entropy_loss` 還原）：0.667(32K) → ~0.1–0.18(393K) →
  ~0(819–983K)；**entropy 歸零時點與 eval 崩潰（Trades=0 到底）時點精確重合**。
- 崩潰時點 vs ent_coef 兩點外插：0.02→540K、0.05→~900K → 線性推過 2M 需 ent_coef ≈ 0.14。
- 訓練期 episode 破產主導：ep_len_mean 首 ~140 bars、全程均 ~5,200、末期 ~13K；
  truncation 上限 481,367 bars 從未觸及 → terminal bankruptcy_penalty 是高頻事件。
- 量級：terminal −10 佔 episode reward ~30%（−10.8 / ep_rew_mean ~−30）；改 −2.5 後
  降至 ~10%，對齊 liquidation_penalty −2.0 尺度（L01 量級對齊原則）。
- action space `MultiDiscrete([3])` + masking → max entropy ln2–ln3（0.69–1.10 nats）→
  ent_coef 大到把 entropy 釘滿 2M 後，響應按構造飽和；**探 >0.3 無資訊**。

## 3. 執行協定（全 runs 統一）

```bash
PYTHONUNBUFFERED=1 uv run python main.py \
  --config configs/btcusdt_1min.yaml \
  --data.processor_version v3 \
  --data.enable_data_process false \
  --run.seed {SEED} \
  --run.project_name {PROJECT} \
  --run.evaluation_interval 5 \
  --run.n_eval_episodes 3 \
  --feedback.bankruptcy_penalty={PEN} \
  --ppo.ent_coef {ENT} \
  --ppo.learning_rate 0.0003 \
  --ppo.clip_range 0.10 \
  --ppo.vf_coef 0.3 \
  --ppo.gae_lambda 0.95 \
  --ppo.max_grad_norm 0.5 \
  --network.transformer_dim_feedforward 256 \
  --network.transformer_dropout_rate 0.2 \
  --ppo.total_timesteps 2000000
```

- 其餘參數 = baseline §A 冠軍（yaml 已鎖 n_steps 16384 / batch 2048 / n_epochs 6 /
  sortino feedback + metric）；cache = 既有 `Datas/BTCUSDT_1min_v3.npy`（94 特徵，
  **勿再跑 process2npy**）。
- ⚠️ bankruptcy_penalty 為**負值**，CLI 必須用等號形式 `--feedback.bankruptcy_penalty=-2.5`
  （+2.5 會獎勵死亡）。
- **eval 解析度**：`evaluation_interval 5`（每 81,920 steps，2M 共 ~24 次）＋
  `n_eval_episodes 3`（新 flag；valid_segment_ratio 0.0833<1.0 時每 episode reset 抽
  不同隨機 57K-bar 片段，3 episodes = 3 個不同 40 天窗，mean 是真實方差縮減——
  callback.py 原註解「deterministic 下多 episode 純浪費」只對 segment_ratio=1.0 成立）。
- sequential（禁止並行）、主信號 tfevents `eval_on_valid_set/*`、
  **禁用 `--mode evaluate` trade_log**（D3 同質性）、test 2022-01+ 不接觸、
  背景訓練每 30 分鐘監控一次。
- **eval 節奏已改 → 與 ablation 六 runs 對照必須用 steps 對齊，不可用 eval index 對齊。**

## 4. Phase 設計（訓練前凍結）

### P0 — bankruptcy_penalty −10 → −2.5（2 runs）

| run | seed | penalty | ent_coef | project_name |
|-----|------|---------|----------|--------------|
| P0_s42 | 42 | −2.5 | 0.05 | `btcusdt_1min_v3_entpen_P0_s42` |
| P0_s123 | 123 | −2.5 | 0.05 | `btcusdt_1min_v3_entpen_P0_s123` |

對照 = 現成 `runs/btcusdt_1min_v3_ablation_B_s{42,123}`（penalty −10 免費 baseline，
同觀測同參數）。比較維度（steps 對齊）：崩潰時點 / 交易期經濟（Sortino、CAGR、Trades）/
entropy 軌跡。

**判定**：先驗 = 無質變 → P1/P2 退回 penalty=−10 保歷史可比；**有質變才沿用 −2.5**。
「質變」= 觸發 §6 活訊號，或崩潰時點/交易期經濟出現超越 seed 內變異（ablation 819K vs
983K = 一個 eval 間距）的系統性位移。

### P1 — ent_coef 上方向定界偵察（2 runs，seed 42）

| run | ent_coef | penalty | project_name |
|-----|----------|---------|--------------|
| P1_e015 | 0.15 | 依 P0 判定 | `btcusdt_1min_v3_entpen_P1_e015_s42` |
| P1_e030 | 0.30 | 依 P0 判定 | `btcusdt_1min_v3_entpen_P1_e030_s42` |

主讀出 = `train/entropy_loss` 全軌跡（釘住 vs 衰減時間常數）+ 崩潰時點 + 交易期經濟。
下方向不探（0.02/0.03/0.04 已掃全滅；機制上是加速 entropy 崩潰的反方向用藥）。
不用二分法——定界（0.15 ≈ 外插臨界 0.14 略上、0.30 ≈ 構造飽和邊界）+ 事後網格。

### P2 — 依 P1 決策樹（2–4 runs，訓練前凍結）

| 分支 | P1 觀察 | 行動 |
|------|---------|------|
| a | 兩點皆 2M 內崩潰 | {0.07, 0.10} × 1 seed 補中段響應曲線 → 關軸 |
| b | 0.15 崩、0.30 釘住但全程放血 | 判定「entropy 是時鐘不是門」→ 關軸 |
| c | 崩潰時點近比例延後但經濟不變 | 關軸，響應曲線記入 lesson |
| d | 任一點觸發 §6 活訊號 | 該點鄰域 2 seeds × 2 值加密 |

## 5. 需 code 變更（flag-gated，獨立 commit）

`run.n_eval_episodes`：`params.py` RunConfig 新欄位 default **1**（行為預設不變）；
`callback.py` `build_callbacks()` 原寫死 `n_eval_episodes = 1`（callback.py:516）改讀 hp。
依 debug commit 分層紀律：code / config / report 拆獨立 commit。

## 6. 活訊號唯一定義（凍結）

> **連續 ≥2 個 eval 同時 Trades > 0 且 Sortino > 0。**

其餘一切（交易變多、崩潰變晚、entropy 釘住、ep_rew_mean 改善）一律不算活訊號，
終局 = 關軸。L-V01 紀律：所有比較用全曲線，不用 best_model；lucky eval 需標註
（已知其一部分是 valid 隨機片段運氣；n_eval_episodes=3 會稀釋但不消除）。

## 7. 交付物

1. 本 plan（訓練前 commit）。
2. `n_eval_episodes` code commit（flag-gated）。
3. 結案 report md：P0 penalty 判定、ent_coef 響應曲線（崩潰時點 vs ent_coef）、
   與 ablation 六 runs 對照。
4. `baseline.md` §B ent_coef 軸終判 + bankruptcy_penalty 軸記錄 + 新 lesson。
5. `modules/Fit_Model.yaml` 還原（git checkout）。
