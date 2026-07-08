# 從統計穩定性到 RL 消費端：BTC 1MIN v3 stable-47 特徵集的兩階段驗證

> 小論文（campaign 彙整）。日期：2026-07-06 ～ 2026-07-08。
> 涵蓋：① 特徵穩定性檢定 battery（[`feature_stability_report.md`](./feature_stability_report.md)）
> ② RL ablation 訓練驗證（[`ablation_plan.md`](./ablation_plan.md) / [`ablation_report.md`](./ablation_report.md)）。
> 本文自足：含全部實驗流程、步驟、參數與復現命令，可直接據此開啟新訓練。

---

## 摘要

我們對 BTCUSDT 1 分鐘 K 線 × DataProcessor V3 的 94 個特徵，執行兩階段驗證：
**第一階段**以時序感知的三層假設檢定 battery（效果量分佈檢定 + Newey-West HAC block IC +
circular-shift permutation null + BH-FDR），純用 dev（2017-08～2021-12）內部資訊選出
47 特徵 stable 核心集；frozen test（2022-01～2025-05）一次性 readout 顯示 dev→test IC
符號一致率 0.89–1.00（rejected set 僅 0.61–0.71）、|IC_test| 為 rejected 的 3–4 倍——
「分佈/關係穩定特徵篩選＝免費 OOS 改善」在本專案第三次跨市場複現。
**第二階段**依「IC/MI 非主導」原則，以 MaskablePPO 實訓 ablation 作主導判準：
三個觀測子集臂（A 全 94 / B stable-47 / C 僅剔漂移源 BB_Width×3）× 2 seeds × 2M timesteps，
6/6 runs 全部收斂到同一 observation-independent always-hold 終態，交易期經濟全負，
seed 內變異 ≥ 臂間變異——**統計層的 OOS 改善不轉移到 policy 層**。
結論：stable-47 是真實的統計結構，其價值在監督式/統計工作流；RL 端的瓶頸是觀測缺
edge（根因 A），特徵工程軸對本 RL 系統已完全鈍化，唯一前進路徑是新資料模態。

---

## 1. 背景與研究問題

### 1.1 動機

本專案長期觀察到：walk-forward 下 train/valid 表現相近、但 test 漂移。上游 campaign
已確立兩個背景事實：

- **根因 A（缺 edge）**：OHLCV 衍生觀測的方向訊號天花板 |IC| ~0.06，1MIN 頻率扣除
  成本後不可交易（L-SPOT01 spot 決定性實驗、mcts_oracle oracle-MI ≪ 0.3）。
- **穩定特徵篩選的跨市場證據**：TW 日線 stable-49、TW 1MIN stable-101 兩次顯示
  「dev 內部統計選出的穩定特徵子集，OOS 不劣於甚至優於全特徵集」。

研究問題：**(RQ1)** BTC 1MIN v3 的 94 特徵中，哪些具跨期分佈與關係穩定性？
**(RQ2)** 純 dev 統計選集的 OOS 改善是否成立（frozen test）？
**(RQ3)** 該統計層改善是否轉移到 RL 訓練端（ablation 主導判準）？

### 1.2 方法論立場

- **IC/MI 非主導**：統計指標只作 gate 與 QA；最終判準必須是下游消費者（RL 訓練）的實測。
- **預登記**：ablation 判準於訓練前凍結（`ablation_plan.md`），避免事後遷就。
- **test 純度**：frozen test 只做一次性 readout（第一階段消費）；第二階段訓練/選模全程
  不接觸 test。

---

## 2. 資料與環境

| 項目 | 值 |
|------|-----|
| 標的 / 頻率 | BTCUSDT 永續，1MIN K 線 |
| Cache | `Datas/BTCUSDT_1min_v3.npy`（2026-07-06 由 `_raw` 重建；B 類 audit 後 94 特徵；4,039,629 有效 rows；欄位 = Date/OHLC + 94 特徵，無 Volume 欄） |
| 欄位清單 | `Datas/BTCUSDT_1min_v3.txt`（per-file 欄位檔） |
| 特徵規格 | [`../v3_feature_spec.md`](../v3_feature_spec.md)（94 特徵計算式/輸出範圍/陷阱） |
| dev（開發集） | 2017-08 ～ 2021-12（2,287,228 bars；內分 early/late 各半） |
| frozen test | 2022-01 ～ 2025-05（1,752,401 bars；含熊市+牛市） |
| Processor | V3（`--data.processor_version v3`），normalize = rolling zscore、clip = soft |

Cache 重建命令（僅在 cache 失效時需要；本系列實驗直接消費既有 cache）：

```bash
uv run python tools/process2npy.py \
  --config configs/btcusdt_1min.yaml \
  --data.processor_version v3 --data.enable_data_process true
```

> ⚠️ 陷阱備忘：(1) v3 spec 的三值狀態特徵與 weekday/hour/minute 被 rolling zscore(100)
> 二次變換，語意失真（weekday 已實證為純噪音）。(2) 另一 session 曾以錯誤 flag 建出
> 92 特徵的 TW `_v3_zscore` 檔——消費 cache 前務必核對 per-file `.txt` 欄位數。

---

## 3. 實驗一：特徵穩定性檢定 battery

### 3.1 工具與執行

工具：`tools/feature_diagnostics/feature_stability_tests.py`（本系列新增，394 行，已 commit `2c196c2`）。

```bash
uv run python tools/feature_diagnostics/feature_stability_tests.py \
  --npy Datas/BTCUSDT_1min_v3.npy \
  --train-end 2022-01-01 --test-start 2022-01-01 \
  --horizons 1,5,30,60 \
  --out-dir autoresearch/feature_diag/btcusdt_1min/stat_tests
```

### 3.2 固定參數（寫死於工具，移植他 config 時注意）

| 參數 | 值 | 說明 |
|------|-----|------|
| `SEED` | 20260706 | 全域 RNG |
| `HEAD_DROP` | 5000 | 剔除頭部長窗 warmup 的 ffill/0 非真實區 |
| `BAR_PER_DAY` | 1440 | 1MIN；**移植 TW 需改 session 長度（~266 bar/日）** |
| `--block-days` | 30（預設） | 不重疊 block 長度 |
| `--subsample` | 10（預設） | **label 先算再抽格**（L-FF01：先在全解析度算 forward return，再每 10 bar 取樣，避免 label 語意被 subsample 破壞） |
| `MIN_BLOCK_ROWS` | 500 | subsample 後 block 內最少樣本，不足則捨棄該 block |
| `PSI_BINS` | 10 | quantile bins，邊界固定於參照樣本 |
| `DIST_SAMPLE` | 200,000 | 分佈檢定等量子抽樣上限（控 KL/AUC 的 n confound） |
| `N_OFFSETS` | 20 | circular-shift null 偏移數（→ p 值解析度下限 1/21 ≈ 0.048） |
| `NW_LAG` | 2 | block IC 序列的 Newey-West lag |
| `CATEGORICAL_MAX_UNIQUE` | 12 | 唯一值 ≤12 視為類別型，分佈檢定改用頻率表 PSI |

Label：以 **raw Close** 計 forward log return（cache 保留原始 OHLC 欄，不受 normalize 影響）。

### 3.3 三層協定

**① 分佈穩定性（marginal drift）— 只用效果量，不用 i.i.d. p 值**
（1MIN 自相關使 KS/MW p 值虛低，故 p 值一律不採）：

- PSI(dev_early vs dev_late)、PSI(dev vs test)：bins 固定於參照樣本 quantiles。
- KS statistic（僅效果量）。
- 單變量 domain AUC（Mann-Whitney U / n1n2，等量子抽樣 200k）。
- **drift_flag 判定：`PSI(dev,test) > 0.25` 或 `AUC(dev,test) > 0.60`**。

**② 關係穩定性（feature → forward return）— 只用 dev 內部資訊**：

- 52 個 30 天不重疊 block 的 Spearman IC 序列 → **Newey-West HAC t**（lag=2）。
- block 符號一致性（block sign vs pooled sign）＋二項檢定。
- dev 前/後半（row-based 對切）IC 符號一致。
- **circular-shift label null**：label 整段循環平移 20 個隨機 offset 重算 IC，
  保留特徵與 label 各自的自相關結構；`p_null = (1 + #{|IC_null| ≥ |IC_real|}) / 21`。

**③ 多重校正**：BH-FDR per horizon（94 特徵 × 4 horizons），q ≤ 0.10。

**Verdict 規則（全部 dev-only）**：

```
stable        = p_null ≤ 0.05  AND  前/後半同號  AND  block 符號一致 ≥ 0.70  AND  FDR q ≤ 0.10
unstable_flip = 過 null 但符號不穩
no_power      = 沒過 null
stable_drifted = stable 疊加 drift_flag
```

### 3.4 結果

**分佈層**：94 特徵僅 3 個 drift_flag —— `BB_Width_100`（PSI 0.390 / AUC 0.677）、
`BB_Width_50`（0.270 / 0.646）、`BB_Width_20`（0.192 / 0.623）。皆為正規化豁免的
絕對波動水位通道，與 TW dist_stable campaign「絕對波動水位＝漂移載體」鏡像。
此 3 欄在關係層同時 no_power → 可零 trade-off 剔除。
TW 拒絕清單 `MS_BodyRatio_1/5` 在 BTC **不複現**（PSI 0.12/0.009、AUC≈0.50，反入
stable 核心）→ 支持 L-FF01 精修：TW 1MIN 漂移主源是 session/fill-order pipeline
artifact，非特徵本身；BTC 連續市場無此結構。

**關係層** verdict 分佈（94 × horizon）：

| horizon | stable | unstable_flip | no_power |
|---------|--------|---------------|----------|
| 1 | 36 | 31 | 27 |
| 5 | 52 | 19 | 23 |
| 30 | 61 | 9 | 24 |
| 60 | 56 | 14 | 24 |

- **h5∩h30∩h60 核心 stable 集 = 47 特徵**（h1 的 36 個中 35 個含於其中）。
- 頂部 IC 一律**負號**（RSI_20 h5 −0.061、RSI_100 h60 −0.073、Regime_Trend_100 h60 −0.062）
  ＝全面短線均值回歸，與 TW 1MIN Close_Position_vH20 負向微結構同構。
- `unstable_flip` 正確攔截 dev→test 真翻號者（`MS_Range_1440/240` dev +0.014/+0.009 →
  test −0.003；日線冠軍 1MIN 不轉移再證，穩定診斷須部署頻率原生）。

**Frozen test 一次性 readout（dev-only 選集的 OOS 驗證）**：

| horizon | stable set | dev→test 符號一致率 | mean \|IC_test\| | rejected 一致率 | rejected mean \|IC_test\| |
|---------|-----------|-------------------|-----------------|----------------|--------------------------|
| 1 | 36 | **0.89** | 0.0117 | 0.62 | 0.0044 |
| 5 | 52 | **0.98** | 0.0209 | 0.71 | 0.0046 |
| 30 | 61 | **0.98** | 0.0174 | 0.61 | 0.0049 |
| 60 | 56 | **1.00** | 0.0167 | 0.61 | 0.0047 |

### 3.5 stable-47 核心集（h5∩h30∩h60，即 RQ3 的 B 臂觀測）

```
BB_Position_{20,50,100}
Close_Position_vH{20,50,100}
Low_Position_50, Low_Position_vH50
Open_Position_vH{20,50}
MS_BodyRatio_{1,5,30,240,1440}
MS_Return_{1,5,30,240,1440}
Momentum, Momentum_Bull_Regime, Momentum_x_Hurst
OC_Gap, OC_Gap_x_Hurst
RSI_{20,50,100}
Regime_Quad_{20,50,100}_{BullHigh,BullLow,BearHigh,BearLow}   (12 欄)
Regime_Trend_{20,50,100}
Return_{1,5,10,20}
```

（機器可讀來源：`relation_stability.tsv` 過濾 horizon∈{5,30,60} 三者 verdict 皆
`stable*` 的交集。）

---

## 4. 實驗二：RL ablation 訓練驗證（主導判準）

### 4.1 設計

三個觀測子集臂，餵入**同一** v3 cache，僅以 env 層 `drop_column` 過濾：

| 臂 | 觀測特徵數 | drop_column | 假說 |
|----|-----------|-------------|------|
| **A**（全集） | 94 | `[]` | 對照組 |
| **B**（stable-47） | 47 | 47 欄（= 94 − stable 核心；清單見 `ablation_plan.md`） | 觀測縮減無損且降噪（B ≥ A） |
| **C**（僅剔漂移） | 91 | `BB_Width_{20,50,100}` | 零 trade-off 剔除（C ≥ A） |

**關鍵發現（設計時）**：repo 現行 `modules/Fit_Model.yaml` 的 BTCUSDT `drop_column`
預設**已是** BB_Width×3（Trial 017 遺留）——即 **C 臂＝現行預設**，standing baseline
一直在 ~C 臂觀測下訓練；A 臂反而需要清空 drop_column。

**過濾機制（零程式碼修改）**：`--run.fit_model` 為 `Literal["Tw_Daily","BTCUSDT"]`，
argparse choices 會擋新 Design_for 值；但訓練 sequential（禁止並行），故直接**逐臂
編輯 `modules/Fit_Model.yaml` 的 BTCUSDT `drop_column`**（`main.py` 啟動時讀取一次），
全部 runs 結束後 `git checkout` 還原。drop 生效於 `make_env.py:61` →
`base_trading_env._apply_drop_columns()`，obs 維度自動隨 `total_feature_dim` 調整。

### 4.2 訓練協定（全臂統一；預登記凍結）

**完整啟動命令**（{ARM} ∈ {A,B,C}、{SEED} ∈ {42,123}；先依 4.1 設定 yaml）：

```bash
PYTHONUNBUFFERED=1 uv run python main.py \
  --config configs/btcusdt_1min.yaml \
  --data.processor_version v3 \
  --data.enable_data_process false \
  --run.seed {SEED} \
  --run.project_name btcusdt_1min_v3_ablation_{ARM}_s{SEED} \
  --ppo.learning_rate 0.0003 \
  --ppo.clip_range 0.10 \
  --ppo.vf_coef 0.3 \
  --ppo.gae_lambda 0.95 \
  --ppo.max_grad_norm 0.5 \
  --network.transformer_dim_feedforward 256 \
  --network.transformer_dropout_rate 0.2 \
  --ppo.total_timesteps 2000000
```

**有效參數全表**（yaml + CLI + default 合成後；來源 = baseline.md §A 冠軍參數）：

| 類別 | 參數 | 值 | 來源 |
|------|------|-----|------|
| PPO | learning_rate | 3e-4 | CLI（Network3；5e-5 訓練癱瘓） |
| PPO | n_steps | 16384 | yaml（Network3 T013） |
| PPO | batch_size | 2048 | yaml（4096 退步，L-D08） |
| PPO | n_epochs | 6 | yaml |
| PPO | gamma | 0.99 | default |
| PPO | gae_lambda | 0.95 | CLI（雙向退步→飽和） |
| PPO | clip_range | **0.10** | CLI（Network3 T013 關鍵突破） |
| PPO | ent_coef | 0.05 | yaml（延緩 entropy 崩潰） |
| PPO | vf_coef | **0.3** | CLI（Network3 T011） |
| PPO | max_grad_norm | 0.5 | CLI |
| PPO | total_timesteps | 2,000,000 | 本實驗協定（≥2M 下限；標準完整訓練為 3M） |
| Network | nn_model_type | Transformer | default |
| Network | env_mode | single_long | default |
| Network | transformer_hidden_dim | 128 | default |
| Network | transformer_num_heads | 4 | default |
| Network | transformer_num_layers | 2 | default |
| Network | transformer_dim_feedforward | **256** | CLI（default 512） |
| Network | transformer_dropout_rate | **0.2** | CLI（default 0.1；軸飽和） |
| Network | pooling_mode | mean | default |
| Feedback | feedback_type | risk_adjusted_sortino | yaml（fix_data T002） |
| Feedback | enable_risk_reward_only_on_close | true | yaml |
| Feedback | risk_return_scale | 0.05 | yaml（偏離即訓練停滯） |
| Feedback | risk_sortino_weight / risk_drawdown_weight | 1.0 / 1.0 | yaml（雙向飽和） |
| Feedback | risk_lock_in_bonus | 0.2 | default（nocost T003 甜蜜點） |
| Trade | leverage | 50.0 | yaml（用戶鎖定不可調軸） |
| Trade | allow_day_trading | true | yaml（Rule A，settlement 每 8h） |
| Data | symbols / kline_freq | [BTCUSDT] / 1MIN | yaml |
| Data | enable_data_process | false | 消費既有 v3 cache，**勿再跑 process2npy** |
| Data | train_end_date / test_start_date | 2022-01-01 / 2022-01-01 | default |
| Data | train_valid_split_rate | 0.7 | default（valid = pre-2022 內部後 30%） |
| Run | metric_for_best_model | sortino_ratio | yaml（必與 sortino feedback 配對） |
| Run | enable_earlystop | false | yaml（觀察完整軌跡） |
| Run | evaluation_interval | 10 | yaml（每 10×16384 = 163,840 steps 一次 eval，2M 共 12 次） |

**執行紀律**：
- 6 runs **sequential**（禁止並行訓練），順序 A42→B42→C42→A123→B123→C123
  （先完成單 seed 全臂對照）。
- 主信號 = tfevents `eval_on_valid_set/*`；**禁用 standalone `--mode evaluate`
  trade_log**（D3 同質性：standalone eval 會收斂於 bankruptcy attractor）。
- 實測單 run 牆鐘 ~3.3–3.5 小時（~163 fps，Apple Silicon），6 runs 合計 ~20 小時。
- 監控節奏：背景訓練每 30 分鐘檢查一次 tfevents last_step（工具可用
  `tensorboard.backend.event_processing.event_accumulator`）。

**預登記判準**（訓練前凍結）：
1. B/C 相對 A 的 eval Sharpe/Sortino/CAGR/Trades 曲線與 best_model 指標。
2. B ≥ A → 支持「觀測空間縮減無損且降噪」。
3. B < A → 區分訊號損失 vs 容量效應。
4. C vs A → BB_Width 零 trade-off 假說。
5. seed 間分歧 ≥ 臂間差異 → 判定臂間無可分辨差異。
6. test（2022-01+）不接觸。

### 4.3 結果

**六 runs 全覽**（eval 每 163,840 steps，共 12 次；「交易期」= Trades > 0 的 evals）：

| run | 交易期 Trades 序列 | 崩潰時點（此後 Trades=0 到底） | 交易期經濟 | ep_rew_mean 首→末 |
|-----|--------------------|------------------------------|-----------|------------------|
| A_s42 | 30/14/7（evals 2–4） | **819,200** | CAGR −1.0×3；Sharpe −116~−3 | −38.6 → −30.3 |
| A_s123 | 24/39/1/1（evals 2–5） | 983,040 | CAGR −1.0；819K lucky（1 筆、Sortino cap 100） | −36.7 → −30.4 |
| B_s42 | 4/15/5（evals 2–4） | **819,200** | CAGR −1.0×3；Sortino −5.6~−8.5 | −37.8 → −36.4 |
| B_s123 | 35/10/1（evals 2–4） | **819,200** | CAGR −1.0×3 | −37.3 → −33.8 |
| C_s42 | 20/2/19/12（evals 2–5） | 983,040 | 混合；819K lucky（Sortino +9.8） | −38.1 → −30.3 |
| C_s123 | 5/63/26/9/37（evals 1–5） | 983,040 | CAGR −1.0×4；327K lucky | −36.9 → −34.5 |

崩潰後（~1.0M–2.0M）所有 runs 恆為 always-hold 簽名（Trades=0、Sortino/Sharpe/CAGR=0、
DA h5/h30=0.5、WR=0、MDD=0），無一恢復交易。

**判準逐條判定**：

1. **B ≥ A 形式上成立**（終態嚴格相等），但無「降噪」正面證據——A 本身無可保留的正訊號。
2. 訊號損失 vs 容量效應：不適用；三臂 ep_rew_mean 皆 ~−37 → −30~−36 同步改善，
   **訓練 reward 與 eval 經濟解耦**（重現 L-SPOT01）。
3. **C 零 trade-off 成立**。唯一臂級規律：C 兩 seeds 皆 983K 崩（比 B 的 819K 晚一個
   eval）、交易活動最多（臂合計 C 193 > A 117 > B 70）；但 A 臂內已橫跨 819K/983K
   （= 臂間全變異範圍），n=2 下僅暗示性。
4. **判準 5 觸發：seed 內變異 ≥ 臂間變異 → 臂間無可分辨差異**。
5. test 全程未接觸；因終態全同、無選擇需驗證，亦未消費 test 做 readout。
6. best_model 皆為 lucky-eval 高水位（L-V01 陷阱），不可用於評價。

---

## 5. 討論

### 5.1 統計層 GO ≠ 經濟層 GO 的實測閉環

本系列把這句話從推論升級為兩端實測：同一組特徵，監督式讀出端（frozen test 符號
一致率 0.89–1.00）**真**，RL 消費端（觀測空間砍半對結果影響 = 0）**無感**。
機制：PPO 在 sortino-shaped reward 下找不到超過成本的 edge，最優解是
observation-independent 的 always-hold——此終態下任何觀測子集等價。這不是
stable-47 選錯，是消費者放棄了消費。

### 5.2 與歷史 lessons 的關係

- **L-SPOT01 / L-MO15 dichotomy 再現**：trade-lose → always-hold 相變，本次在
  6/6 runs、三種觀測維度（47/91/94）下同構複現，且相變時點集中在 0.8–1.0M steps
  （≈ entropy 衰減視窗）。
- **L-V01 再現**：崩潰前最後一個交易 eval 常出現高水位 lucky 指標（Sortino cap 100 /
  +9.8），會被 best_model 選中——ablation 比較必須用全曲線，不可用 best_model。
- **L-FF01 跨市場精修**：TW 拒絕清單 MS_BodyRatio_1/5 在 BTC 反入 stable 核心，
  確立「穩定診斷 / 拒絕清單皆須部署市場+頻率原生」。

### 5.3 操作性結論（對後續 campaign）

1. **BTCUSDT `drop_column` 維持 BB_Width×3 預設**（C 臂＝預設；統計層漂移+no_power
   證據不變，訓練層背書剔除無損）。
2. **不要**把 stable-47 鎖進 RL drop_column：訓練端無收益，卻砍掉未來觀測模態實驗
   一半的通道。
3. stable-47 的用途 = 監督式/統計工作流：Layer 1 gate、probe 基線、跨市場穩定性
   比較、新模態實驗的 OHLCV-baseline 對照組。
4. RL Go/NoGo 不變：唯一前進 = 新資料模態，先過離線 oracle-MI gate ~0.1（L-MO19：
   免費 Binance 路徑已窮盡，突破需付費歷史檔 L2/OI）。

---

## 6. 限制

1. ablation 用 2M timesteps（協定下限）非 3M 完整標準、2 seeds/臂；但 6/6 終態
   完全一致且與歷史 3M runs 同構，加碼改變結論的先驗極低。
2. 單一 reward 設計（sortino-shaped）；結論嚴格說是「該 reward 下觀測子集無差異」。
   但歷史上 kline/sharpe/combined reward 亦收斂同類終態。
3. circular-shift null 僅 20 offsets（p 下限 0.048）；頂部特徵 p_null 全在下限屬
   解析度限制，由 NW-t + FDR 三重把關補強。
4. dev 前/後半為 row-based 切分；跨市場複用（尤其 TW）需改 calendar 對齊，
   `BAR_PER_DAY`/`--block-days` 需 session 對齊。
5. frozen test 已於第一階段消費一次，**同一 test 期不可再用於任何選擇迭代**。

---

## 7. 復現速查（開新訓練用）

```bash
# 0) 前置檢查：cache 存在且 94 特徵（99 欄）
wc -l Datas/BTCUSDT_1min_v3.txt        # 應為 99（Date/OHLC + 94）

# 1) 統計 battery（如需重跑；~分鐘級）
uv run python tools/feature_diagnostics/feature_stability_tests.py \
  --npy Datas/BTCUSDT_1min_v3.npy \
  --train-end 2022-01-01 --test-start 2022-01-01 \
  --horizons 1,5,30,60 \
  --out-dir autoresearch/feature_diag/btcusdt_1min/stat_tests

# 2) 設定觀測臂：編輯 modules/Fit_Model.yaml → BTCUSDT.drop_column
#    A: []   B: ablation_plan.md 的 47 欄   C: BB_Width×3（= 現行預設，不用改）

# 3) 訓練（§4.2 完整命令；sequential，一次一個）
#    3M 完整標準訓練：--ppo.total_timesteps 3000000；多 seed {42,123,0}

# 4) 讀 eval 曲線（主信號；勿用 --mode evaluate trade_log）
#    tensorboard --logdir runs/<project_name>
#    或 EventAccumulator 讀 eval_on_valid_set/{Sortino Ratio,Total Trades,...}_mean

# 5) 訓練結束還原 yaml
git checkout -- modules/Fit_Model.yaml
```

## 8. 產出物索引

| 檔案 | 內容 | commit |
|------|------|--------|
| `tools/feature_diagnostics/feature_stability_tests.py` | 三層檢定工具 | `2c196c2` |
| `stat_tests/feature_stability_report.md` | 第一階段報告 | `fb73b8c` |
| `stat_tests/distribution_stability.tsv` | 94 × 分佈層指標 | `fb73b8c` |
| `stat_tests/relation_stability.tsv` | 94×4 × 關係層指標 + verdict | `fb73b8c` |
| `stat_tests/frozen_test_readout.txt` | stable vs rest test readout | `fb73b8c` |
| `../v3_feature_spec.md` | 94 特徵規格 | `fb73b8c` |
| `stat_tests/ablation_plan.md` | 預登記協定（含 B 臂 47 欄 drop 清單） | `3dbf7fc` |
| `stat_tests/ablation_report.md` | 第二階段結果報告 | `4558ce3` |
| `runs/btcusdt_1min_v3_ablation_{A,B,C}_s{42,123}/` | 6 runs tfevents | （不入 git） |
| 本文 | campaign 彙整小論文 | 本 commit |
