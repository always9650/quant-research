# Autoresearch Baseline — Per-Config 冠軍參數 / 飽和軸 / 教訓索引

> 被 `program.md` / `data_program.md` / `debug_program.md` 在「規劃 / 繼承」階段引用。
> **唯一事實來源**：新 campaign 的 baseline trial、debug、data Phase B 一律從本檔套用參數，
> 不再逐一翻歷史 campaign 資料夾。
>
> **2026-07-21 瘦身**：§結構性結論修訂史 / §B / §C / §D 的長文已整段外移
> [`baseline_archive.md`](./baseline_archive.md)（append-only 全文快照，零失真）；
> 本檔只保留檢索 hook（ID + 一句話結論 + 連結），細節一律查各 campaign `closure.md` / archive。
> 歷史 campaign 資料夾保留為審計存檔。

---

## 如何使用本檔

| 使用者 | 動作 |
|--------|------|
| 新 `program.md` campaign | 讀對應 config「§A 冠軍參數」→ 繼承為固定背景 → 只探索自己維度（單變因原則） |
| 新 `data_program.md`（Phase B） | 讀「§A 冠軍參數」整合 PPO/Network/Feedback；低信心維度可列候選微調 |
| `debug_program.md` | 讀「§A 冠軍參數」作短訓基準配置 |
| 規劃任何 trial 前 | 讀「§B 飽和軸」避免重複探索、「§C Lesson 索引」避免踩坑；長文查 closure.md / archive |

**維護規則**：任何 campaign 出現 `Keep` 級突破、軸飽和判定、或新 Lesson 時，同步更新本檔對應
config 區段——**§C 只新增一行索引（ID＋一句話＋closure 連結），長文寫進該 campaign 的 closure.md**，
不再寫回本檔。

---
---

# ═══════════ btcusdt_1min ═══════════

> Config：`configs/btcusdt_1min.yaml`　|　最後彙整：2026-07-21

## ⚠️ 結構性結論（規劃任何 trial 前先讀）

- **根因 A（observation 缺方向 edge）確認、根因 B（leverage-50 清算尾部）非 binding**——OQ-34 spot
  決定性實驗（L-SPOT01）：移除清算後 CAGR 仍 −1.0、DA h30 ≈ 0.50（隨機硬幣）。
- **降曝險 / position_ratio sizing / leverage 軸永久封死**；`trade.leverage` 用戶鎖定不可調
  （memory: leverage_off_limits）。42.5× 曝險非 ceiling，真實瓶頸 = direction-prediction collapse
  （Win Rate 0.36 < random；L-D12）。
- **RL 全 NoGo**：TF / reward / feature 三軸窮盡（L-MO16）；entropy 崩潰=時鐘非門（L-EP01）；
  特徵工程軸對 RL 完全鈍化（stable-47 ablation，memory: v3_feature_stability_battery）。
- **監督 probe saga 十一輪已結**（gbdt_wf → gbdt_tau_heldout，§D #23–32）：監督端 13+ 軸關閉；
  僅存記錄件 **R-TQ01**（v3_C00 top1%@maker 執行域立案）+ **R-TH01**（持出段選點可部署）。
  唯一前進 = L2 執行裁決案（計價縫隙+叢集去重單位；出場決策軸已死 L-XO01）或新資料模態（先過離線 oracle-MI gate ~0.1）。
- **oracle_tolerance Stage 1+2+2b+3 已終局（2026-08-18，Stage 3 糾偏）**：
  ⚠ **B2 撤銷部署候選**——Stage 3 Phase 1 自洽驗證揪出 Stage 1 儀器 15 天 lookahead bug
  （dh_ce_probe.build_features close_time 錯位 1440 bars；MS_Return_1440 於 t+15d =
  (t,t+15d) 未來報酬直接變現），修正後 B2 四 folds 全負（F3/F4 −55.3/−23.2 vs 凍結
  +81.7/+82.6）、全輸 AL → 「監督可捕捉通道」不存在（L-S3-01~03）。部署候選回到
  R-CT01/R-DC01。Stage 2/2b RL 讀數乾淨（obs=cache）、負結論獨立成立；
  「fold-win 0/8 輸 B2」重定性為「監督與 RL 皆負」；R-S2-A1F3=選擇偏差實證、
  L-S2-04 三件套、L-S2-05 時程軸關閉均不變。Stage 3 蒸餾主線無對象結案；
  reward 幾何修復（raw_pnl_dense/KL 錨）flag-gated 入庫未啟用。
  詳見 [stage3](./btcusdt_1min_mcts_oracle/reports/stage3_distill_finetune.md)。
- **Stage 4 慢 cell DQfD+BC h-sweep（2026-08-20，注入軸重定性關閉）**：BC loss 錨
  （λ 恆 0.1 不歸零）使一致率 69–88%（Stage 2 forcing ≈基線）——注入首次「教得進去
  且記得住」；h240/F3 seed 複製成立（s0 +108 四執行器過 gate、帶 17/18 正；≥2/3
  seeds）= saga RL 首個完整紀律 seed 複製正讀數，**但跨 fold F4 帶負（3/18）轉移
  失敗 → 不升格**；edge = regime 條件性慢頻動量先驗（2021-01+05 佔 84%），BC 繞過
  而非突破 obs 天花板（根因 A 相容）；+15% 資料 overfitting 無好轉無延遲。
  詳見 [stage4](./btcusdt_1min_mcts_oracle/reports/stage4_hsweep_bc.md)（L-S4-01~03）。
- 沿用現有配置直接 RL，**請預期 trading-real 失敗**；campaign 目標應設為 diagnose 而非正 CAGR。
  決策必須交叉看 `total_assets_max` 時序 + CAGR + Win Rate（L-D09）。
- 歸因修訂史（5 次，2026-05-25 ~ 06-10）與破局路徑演進全文見 [archive](./baseline_archive.md)。

---

## §A 冠軍參數（新 campaign 繼承來源）

> **使用語義（重要）**：本檔「冠軍參數」**是探索起點，不是最終真理**。
> - 新 campaign 用它作為**固定背景**，並向**鄰域**做單變因探索（不局限於照抄）。
> - 「信心」欄是判讀依據——**低信心**或「在 yaml？=否（須補）」的軸，
>   優先列入鄰域探索；**高信心 + 飽和軸**才視為定錨。
> - 上游 reward 訊號改變（_common.md §11 情況 C/D）時，本檔任何維度都應**重新驗證**，
>   不因為它寫在這裡就免疫。
> - 決策依據是 §4 加權 improvement + seed-variance 校驗，**不是**參數值符合本檔。

**現行 standing baseline = fix_data Trial 002**（已鎖入 `configs/btcusdt_1min.yaml`，commit `7c599d6`）
= V2 cache + Network3 PPO/Network + Sortino feedback。
但 yaml **只鎖了部分參數**，冠軍 PPO/Network 值須由本檔補齊（見下表「在 yaml？」欄）。

### A-1 PPO

| 參數 | 冠軍值 | 在 yaml？ | 信心 | 來源 |
|------|--------|:--------:|:----:|------|
| `learning_rate` | `0.0003` | 否（default） | 高 | Network3（Trial 012 下調 5e-5 訓練癱瘓） |
| `n_steps` | `16384` | ✓ | 高 | Network3 Trial 013 |
| `batch_size` | `2048` | ✓ | 高 | Network3 Trial 013（Trial 017 4096 退步；L-D08） |
| `n_epochs` | `6` | ✓ | 中 | Network3 baseline |
| `gamma` | `0.99` | 否（default） | 高 | PPO Trial 018（0.97 短視退步） |
| `gae_lambda` | `0.95` | 否（default） | 高 | Network3 Trial 015/016 雙向退步 → 飽和 |
| `clip_range` | `0.10` | **否（須補）** | 高 | Network3 Trial 013 ⭐ 關鍵突破（default 0.2） |
| `ent_coef` | `0.05` | ✓ | 中 | Network3 Trial 008（0.03/0.04 下方向飽和） |
| `vf_coef` | `0.3` | **否（須補）** | 高 | Network3 Trial 011 ⭐ 關鍵（default 0.5） |
| `max_grad_norm` | `0.5` | 否（default） | 中 | PPO Trial 013（0.2 削弱學習） |

### A-2 Network（Transformer）

| 參數 | 冠軍值 | 在 yaml？ | 信心 | 來源 |
|------|--------|:--------:|:----:|------|
| `transformer_hidden_dim` | `128` | 否（default） | **低** | Network3 未在當前 reward regime 重搜；見「待解問題」 |
| `transformer_num_heads` | `4` | 否（default） | 高 | Network / Network3 一致 |
| `transformer_num_layers` | `2` | 否（default） | 高 | Network / Network3 一致（1 容量不足、3 無收益） |
| `transformer_dim_feedforward` | `256` | **否（須補）** | 中 | Network3 Trial 009（default 512） |
| `transformer_dropout_rate` | `0.2` | **否（須補）** | 中 | Network3 Trial 010（default 0.1；dropout 軸飽和） |
| `pooling_mode` | `mean` | 否（default） | 中 | Network3 Trial 023（last/cls 未測） |
| `transformer_norm_first` | `false` | 否（default） | 中 | Network3 Trial 022（Pre-LN 退步） |

### A-3 Feedback

| 參數 | 冠軍值 | 在 yaml？ | 信心 | 來源 |
|------|--------|:--------:|:----:|------|
| `feedback_type` | `risk_adjusted_sortino` | ✓ | 中 | fix_data Trial 002（vs Sharpe marginally 勝；兩者 trading-real 皆失敗） |
| `enable_risk_reward_only_on_close` | `true` | ✓ | 中 | yaml 預設（longShort 線曾測 false，見「待解問題」） |
| `risk_return_scale` | `0.05` | ✓ | 高 | config 設計值；longShort L14 證實偏離即訓練停滯 |
| `risk_sortino_weight` | `1.0` | ✓ | 中 | fix_data Trial 002 |
| `risk_drawdown_weight` | `1.0` | ✓ | 高 | fix_data Trial 006 ↑3.0 + nocost Trial 004 ↓0.5 皆破壞 critic（L-D11 + L-NC04）→ 雙向飽和 |
| `risk_lock_in_bonus` | `0.2` | 否（default） | 高 | nocost Trial 003 確認甜蜜點（A-3 原本漏項）|
| `enable_risk_reward_only_on_close` | `true` | ✓ | 高 | nocost Trial 005/008 false 短訓偶測 0.0 但 full 3M 退回（L-NC08） |

### A-4 Data（processor）

| 參數 | 冠軍值 | 在 yaml？ | 信心 | 來源 |
|------|--------|:--------:|:----:|------|
| `processor_version` | `v2` | 否（CLI 帶 `--data.processor_version v2`） | 中 | fix_data；v3 為新版尚無 campaign |
| `normalize_method` | `zscore` | 否（default） | 高 | v2 Trial 003（percentile_rank 退步、破壞 fat-tail） |
| `clip_strategy` | `soft` | 否（default `hard`） | 高 | v2 Trial 002 ⭐（hard/winsorize 皆失效 → 飽和） |
| `enable_data_volume` | `false` | 否（default） | **低** | v2 Trial 005 in-flight 未結；未驗證 |
| `enable_regime_features` | `true` | 否（default） | 中 | v2 default；未單獨 ablation |
| `enable_multi_scale_returns` | `true` | 否（default） | 中 | v2 default；未單獨 ablation |

### A-5 Run

| 參數 | 冠軍值 | 信心 | 來源 / 備註 |
|------|--------|:----:|------|
| `metric_for_best_model` | `sortino_ratio` | 高 | 必與 `feedback_type=*_sortino` 配對（memory: sortino_metric_pairing） |
| `total_timesteps` | `3000000` | 高 | 標準完整訓練（databackground）；短訓不可作結構結論（L-V04） |
| `enable_earlystop` | 視情況 | 中 | Network3 用 `true`+warmup 0.5；v2/fix_data 用 noES 跑滿觀察完整軌跡 |
| `seed` | `[42, 123, 0]` | 高 | 多 seed 必要；單 seed Keep 不可信（L-D06 高 seed sensitivity） |

### 冠軍 CLI（複製即用 — V2 線 standing baseline）

yaml 已提供 `ent_coef / batch_size / n_steps / n_epochs / feedback / metric`；
以下 CLI 補齊本檔標「須補」的冠軍值：

```bash
uv run python main.py \
  --config configs/btcusdt_1min.yaml \
  --data.processor_version v2 \
  --data.enable_data_process false \
  --run.seed 42 \
  --ppo.learning_rate 0.0003 \
  --ppo.clip_range 0.10 \
  --ppo.vf_coef 0.3 \
  --ppo.gae_lambda 0.95 \
  --ppo.max_grad_norm 0.5 \
  --network.transformer_dim_feedforward 256 \
  --network.transformer_dropout_rate 0.2 \
  --ppo.total_timesteps 3000000
```

> 多 seed 完整驗證請對 `seed ∈ {42,123,0}` 各跑一次（見 `data_program.md` Step 5）。

---

## §B 飽和軸（不要重複探索；一行一軸，長文見 archive / closure）

| 軸 | 結論 | 來源 |
|----|------|------|
| `ppo.clip_range` | 0.10 唯一甜蜜點 | Network3 T013/014 |
| `ppo.gae_lambda` | 0.95 唯一（雙向退步） | Network3 T015/016 |
| `ppo.vf_coef` | 0.3 best | Network3 T011 |
| `ppo.batch_size` | 2048 best、4096 退步（L-D08） | Network3 T017 |
| `ppo.ent_coef`（全軸終判） | 下方向 0.05 best；上方向 0.15/0.30 延後崩潰=延長放血（L-EP01） | Network3 T018/021 + [entpen](./btcusdt_1min_entpen/) |
| `feedback.bankruptcy_penalty` | −2.5 系統性延後崩潰但交易期經濟全負不變（L-EP01） | entpen P0 |
| `ppo.learning_rate` | 下方向飽和（5e-5 訓練癱瘓） | Network3 T012 |
| `transformer_dropout_rate` | 0.2 best（兩端退步） | Network3 T009/010 |
| `transformer_norm_first` | Pre-LN 退步 | Network3 T022 |
| `data.clip_strategy` | soft 唯一可用（hard/winsorize 摧毀 fat-tail） | v2 T002/004 |
| `data.normalize_method` | zscore 唯一 | v2 T003 |
| `feedback_type` | risk_adjusted / sortino 皆無 trading-real positive（L-D07） | fix_data T001/002 |
| reward shaping 全軸 | 皆無法破 trap（anti-signal policy 下 reward 改寫無效，L-D12 再詮釋） | longShort L01–L18 |
| `risk_lock_in_bonus` | 0.2 甜蜜點（0 全面退步；L-NC03） | nocost T003 |
| `enable_risk_reward_only_on_close` | 雙向飽和於 −0.5 CAGR ceiling（L-NC05/08） | nocost T005/008 |
| `risk_hold_decay` | 三點同 attractor、0.7 局部最佳（L-NC07） | nocost T006/007 |
| `trade.trading_cost` | cost=L-CV2-D11 症狀放大器非 root cause（L-NC01） | nocost T001 |
| `trade.leverage` | 10/50 同終態（印證 L-D12）；用戶鎖定不可調 | p0v2 |
| **曝險軸（含 spot 端點）** | **永久封死**：spot（1×、無清算）仍 CAGR −1.0 / DA 0.50（L-SPOT01） | [spot_oq34](./btcusdt_1min_spot_oq34/) |
| `drop_column` 特徵剪枝 | 無 FPS 亦無品質效益（L16） | longShort T017 |
| Combined kline shaping | 任何劑量皆有害（L17/L18） | longShort T018/019 |
| 單一標的 OHLCV 方向 edge（v5 全特徵） | 結構性 NoGo：~54% dir_hit、edge≪7bps、net leverage-invariant（L-V5G01~05） | [v5_bigwindow](./btcusdt_1min_mcts_v5_bigwindow/closure.md) |
| cross-asset 橫斷面特徵工程 | 真 alpha 但三軸收斂 MI lift ~+0.021、飽和於成本牆（L-CA01） | [cross_asset](./btcusdt_1min_cross_asset/closure.md) |
| TW 日頻橫斷面 selector（G1→G2.5→G2 arm-3→Study A′） | 隔夜段訊號真但變現輸 0050 24h、regime 依賴修不掉；池/label/口徑/對沖/正則全軸已掃（L-TWX01~09） | [tw_stock_xsec_daily](./tw_stock_xsec_daily/closure.md) |
| TW 日線強走勢尾部 selector × H=20（G0→G1→G2→G2.5→盤中普查→frozen） | 零參數 mom20 top-10 存活但 alpha 宣稱撐不住（frozen 輸自己的 roll null、同期 0050 +51.8）；ML/棄權/當沖/反向閘門四軸全關且三軸為**反向**（L-TSM01~16） | [tw_stock_strong_move](./tw_stock_strong_move/closure.md) |
| TW 交易所榜單當池 + 三大法人籌碼（recon→G0→G1） | 八個實榜池無一贏現行池（縮池抬 null > 抬載體）；外資/投信買超 ≈ 隨機 null 且訊號 100% 在買不到的隔夜跳空（L-BP01~06） | [tw_stock_board_pool](./tw_stock_board_pool/closure.md) |
| TW 當沖空方執行層（路線 A 現沖 / 路線 B 融券 / 盤中 breakdown / 價位分箱） | 鎖死尾部 +600 bps × 鎖死率 18%（每年 7–34%）吃掉路線 A（八年全負）；路線 B 多付 15 bps 稅後帶滑價 0/12；breakdown 比隨機分鐘差 49 bps；價位五箱全負（L-OP02~05） | [tw_stock_daytrading_operator](./tw_stock_daytrading_operator/closure.md) |
| TW handbook 三態決策（當沖 / 隔日沖 / 不動；M0→A1→A2→A3→A4） | 四個預註冊臂全死：隔日沖 = L-TWX01 重述、當沖出場紀律 = 縮短曝險（同曝險 null 下 8/8 為負）、「不動」三層無新資訊（日層反向）、A 轉壓不過 7.1% 鎖死線（L-TRI01~09） | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| TW 個股期貨當載體（W1 覆蓋率清點） | 高漂移名字（日內腿 D1–D3）∩ 有合約 ∩ 當日 ≥ 100 口的逐日名字數年均 6.3–17.5、8/8 年 < 20 → 個股期路徑關閉；死因 = 漂移愈負愈沒有期貨（D1 有合約 2.5–20% vs D10 48–84%），不是市場太小（L-MIC01） | [tw_stock_microstructure](./tw_stock_microstructure/reports/w001_futures_census.md) |
| TW 多方日內腿監督式（W4 尾部分類器） | precision 過 junk 3.4× 但 net 比隨機進場續抱更差 32 bps（買最高波動）；隔夜腿可學但變現 = L-TWX01 同格子（L-MIC03） | [tw_stock_microstructure](./tw_stock_microstructure/reports/w004_supervised_bound.md) |
| macro 跨資產 lead-lag（1h 免費） | 三臂無 gross-lift；binding=樣本（11K bars）非訊號、未否證本體（L-MX01） | [macro_xasset](./btcusdt_1hour_macro_xasset/closure.md) |

**仍未飽和、可探索的方向**：`network.transformer_hidden_dim`（當前 reward regime 未重搜）、
`network.pooling_mode` last/cls、`data.enable_data_volume` true、action 層 min-holding-period。

---

## §C Lesson 索引（進場前必讀；一行一 ID，長文見來源 closure.md / archive）

### C-1 結構性 / 失敗模式

| ID | 一句話結論 | 來源 |
|----|-----------|------|
| ~~L-D10~~ | ~~42.5× 曝險=deterministic liquidation~~【已被 L-D12 推翻】 | fix_data |
| L-D12 | $1995 終態=direction-prediction collapse（WR 0.36<random），非 liquidation ceiling | [p0v2](./btcusdt_1min_p0v2/closure.md) |
| L-D09 | read_metrics best-Sharpe 回填虛高；必交叉看 total_assets_max 時序+CAGR+DD+WR | [fix_data](./btcusdt_1min_realtime_dataprocessor_v2_fix_data/closure.md) |
| L-D06 | Sharpe-trap 3/3 seeds universal，非 seed sensitivity；根因為 L-D12 | fix_data + p0v2 |
| L-D11 | reward 層強化（drawdown_weight 雙向）破壞 critic；anti-signal 下放大錯誤訊號 | fix_data + nocost |
| L-NC09 | CAGR≤0 ceiling 跨 9 trials/5 shaping 軸/2 cost/2 seed/2 訓練長度——reward shaping 窮盡 | [nocost](./btcusdt_1min_nocost/closure.md) |
| L-MO01 | oracle V* 存在（Sharpe 16.7–24.4）但 features-MI max 0.0135 ≪ 重建門檻 0.3＝訊號層瓶頸 | [mcts_oracle](./btcusdt_1min_mcts_oracle/closure.md) |

### C-2 Reward / Feedback 設計

| ID | 一句話結論 | 來源 |
|----|-----------|------|
| L-D07 | Sortino feedback 修訓練動態、不修 trading-real CAGR | fix_data |
| L14 | `risk_return_scale` 偏離設計值 0.05 是訓練停滯主因 | [longShort](./btcusdt_1min_longShort/closure.md) |
| L09 | tanh 雙向張力：scale 太小飽和成常數、太大輸出趨零 | longShort |
| L17/L18 | Combined kline shaping=噪音注入；kline 型態在 BTC 1MIN 無 edge | longShort |
| L01 | `bankruptcy_penalty` 強度必須與 `ep_rew_mean` 量級對齊 | longShort |
| L-EP01 | entropy 崩潰是時鐘不是門（驅動項=advantage 幅度）；延後崩潰=延長放血≠edge；`evaluation_interval 5`×`n_eval_episodes 3` 建議沿用 | [entpen](./btcusdt_1min_entpen/) |

### C-3 Best-model / Metric

| ID | 一句話結論 | 來源 |
|----|-----------|------|
| L-V01 | sortino best-model 下 0-trade Hold 機械式擊敗 negative trading Sortino（Hold-bias） | [tagV2_5_1](./btcusdt_1min_tagV2_5_1_baseline/closure.md) |
| L-V03 | `risk_hold_decay` 在 `only_on_close=true` 下為 dead code | tagV2_5_1 |

### C-4 訓練方法 / 流程

| ID | 一句話結論 | 來源 |
|----|-----------|------|
| L-V04 | 短訓（warmup 0.1，~20 updates）不可作 baseline / 結構性結論 | tagV2_5_1 |
| L-V02 | 「Lucky-early-breakthrough」在 clean split + full 3M 下部分推翻 | tagV2_5_1 |
| L-D08 | playbook 調參結論不跨 reward/data context 轉移，須重新驗證 | fix_data |
| L-D05 | commit `< 59cc184` 的 valid_sharpe 為 leak 數字，舊 V2 baseline 全丟棄 | fix_data |

### C-5 特徵 / 資料 / 監督 probe

| ID | 一句話結論 | 來源 |
|----|-----------|------|
| L16 | drop_column 大量剪枝無效益；no_power 特徵 RL 仍可能組合利用 | longShort |
| A1 | h30 是 BTC 1MIN 的 IC 甜蜜點（mean\|IC\| 0.013）；h1 純噪音 | longShort A1 |
| v2-F1 | V2 fat-tail 統計量 → clip_strategy 設計直接決定特徵可用性 | v2 子專案 |
| L-MO02 | V2 全 strong_test 對 oracle MI <0.02——「無狀態 lossy 壓縮」同觸一 ceiling | [mcts_oracle](./btcusdt_1min_mcts_oracle/closure.md) |
| L-MO03 | oracle D 飽和於 30（vs 240 差 <1%） | mcts_oracle |
| L-MO04 / L-MO04-rev | V3 HLC3/MSRange 同 NoGo；「觸頂」結論限定於 1MIN 取樣 | mcts_oracle |
| ~~L-MO05~~ → L-MO05-rev | cross-TF \|IC\| 單調升 1MIN 0.058→1D 0.234（4×）＝取樣率問題非變換能力 | mcts_oracle |
| L-MO06 | alpha 家族時間尺度分佈：RSI@1MIN→gap@15M-1H→統計矩@3-6H→波動視窗@12H-1D | mcts_oracle |
| L-MO07 | 1D oracle MI 0.0466（3.45× 1MIN）；1day RL 樣本不足、broadcast 為主路徑 | mcts_oracle |
| L-MO08 | broadcast MVP：best MI 2.8×、joint +1.18pp、broadcast-only>V2-only → Conditional Go | mcts_oracle |
| L-MO09 | v3_mtf 完整整合 joint +1.43pp（未過 0.05 嚴格門檻）→ Phase 2'(b) PASS | mcts_oracle |
| L-MO10 | funding rate 個別最強但與 MTF 完全資訊冗餘 → 不啟用 | mcts_oracle |
| L-MO11 | aux value head NoGo：WR 與獲利解耦、1.47M 崩 always-hold；raw_pnl+50×=負 EV 賽局 | mcts_oracle |
| L-MO12 | V4 signed/頻域家族 1MIN Layer-1 IC 全 NoGo；頻域無狀態變換同觸 1MIN ceiling | [feature_diag v4](./feature_diag/btcusdt_1min/feature_diag_report_v4.md) |
| L-MO13 | 跨 TF oracle-MI 單調升、12h 首過 0.05 但樣本不足；6H=MI/樣本最佳平衡 | mcts_oracle |
| L-MO14 | 高 TF RL（6H/12H/1D）全 always-hold；清算尾部=leverage 驅動非 TF 驅動 | mcts_oracle |
| L-MO15 | 4H 完整複製 dichotomy；−0.5 CAGR ceiling 跨 TF 不變；高 TF×50× 必須 bounded reward | mcts_oracle |
| L-MO16 | mcts_oracle 結案：BTC perp RL 結構性 NoGo（雙 root cause A/B；A 後由 L-SPOT01 確認） | [mcts_oracle](./btcusdt_1min_mcts_oracle/closure.md) |
| L-MO17 | 1MIN 頻域再表徵三路 marginal——缺方向（signed）不是缺頻率解析度 | [obs_edge](./btcusdt_1min_obs_edge/closure.md) |
| L-MO18 | processor 版本×TF 矩陣：max\|IC\| 由 TF 軸決定非版本軸（1MIN 四版本同 0.0577） | obs_edge |
| L-MO19 | 免費 Binance 外部模態（basis/taker flow）oracle gate 全 NoGo；突破=付費 L2/OI 歷史 | obs_edge |
| L-MO20 | 因果 pre-filter 全 5 TF NoGo；去噪=守恆訊號零和重分配（net ΔMI≈0） | [prefilter_ic](./btcusdt_1min_prefilter_ic/closure.md) |
| L-SPOT01 | spot 決定性實驗：根因 A 確認、根因 B 非 binding；曝險/sizing/leverage 軸永久封死 | [spot_oq34](./btcusdt_1min_spot_oq34/) |
| L-KR01 | Kronos forecast 過離線 gate 仍 RL 無效（三度印證根因 A）；MI gate 須 n≥5000+bins20 | [kronos_forecast](./btcusdt_1min_kronos_forecast/closure.md) |
| L-V5G01~06 | v5 全特徵 6-gate：單標的 OHLCV 方向結構性 NoGo；cross-sectional=首個真實新訊號 | [v5_bigwindow](./btcusdt_1min_mcts_v5_bigwindow/closure.md) |
| L-CA01 | cross-asset 橫斷面=真 idiosyncratic alpha（null+beta-adj 雙過）但特徵工程飽和於成本牆 | [cross_asset](./btcusdt_1min_cross_asset/closure.md) |
| L-CA02 | cost 敏感度必 decouple 標籤成本/執行成本（`--exec-cost`），coupled 是陷阱 | cross_asset |
| L-CA03 | maker 刀鋒零逆選擇容忍（breakeven ~2.5bps、+1bp 即翻負）→ effectively NoGo、不投 Phase B | cross_asset |
| L-FF01 | TW 1min 漂移主源=MS_BodyRatio_1/5；穩定特徵集不跨頻率；穩定 101 集=決定性 OOS 改善；RL NoGo | [tw_1min_featfilter](./feature_diag/tw_1min_featfilter/closure.md) |
| L-UG01~04（L-UG01/L-UG02/L-UG03/L-UG04） | TW 日線 L1 universe gate=非槓桿；L1 比較必 size-matched random control+calendar 對齊；層級鏡像 L-DS-M2 補完 | [tw_universe_gate](./feature_diag/tw_universe_gate/closure.md) |
| L-L3S01 | TW 1min 主漂移載體=fill 順序 pipeline artifact（prefill 即解）；診斷每層須部署頻率原生；h≥60 用 per-session label | [tw_1min_l3session](./feature_diag/tw_1min_l3session/closure.md) |
| L-MX01 | macro lead-lag 3 臂 GateFail 但 binding=樣本；樣本<~5 萬 bar 須先確認 baseline MI_LB>0 | [macro_xasset](./btcusdt_1hour_macro_xasset/closure.md) |
| L-AS01 | TW 1min sizing 軸：統計增量真實、經濟殘值為零（cost/gain 5–32×）；與 BTC 死因互補 | [tw_1min_actsizing](./feature_diag/tw_1min_actsizing/closure.md) |
| L-TWX01~09 | TW 日頻橫斷面 selector：隔夜段真訊號（AUC .68、hit 2.6×、4/4 過 null）但每折輸贏由 regime 決定、輸 0050 24h；universe 偏誤=高估 selector 低估池；13:00 鎖漲停須在池層剔除；交易所漲幅榜 label 不可預測/不可交易；beta 對沖與抗過擬合皆無效；TEST 面花掉後同跨度新 label 仍 in-sample | [tw_stock_xsec_daily](./tw_stock_xsec_daily/closure.md) |
| L-TSM01~16 | TW 日線 H=20 動能尾部：**尾部命中率不是瓶頸**（positive control precision 0.389 而 econ 不動）、GBDT 對尾部 label 退化成買最高波動、零參數規則四度勝 ML；**市場層二元棄權 24/24 反向**（maxDD 比同比例隨機棄權更深、水下期拉長），因為**進場日報酬對市場強度負相關**（Spearman −0.10~−0.22）；棄權研究必用**資本中性會計 + 同比例隨機 null + 同曝險 scaled 線**，判準勿寫「中位不降」；**台股日內腿系統性為負**（−24.3 bps/場），當沖三大指標是**單調反向指標**且比隨機更差，空方毛利為正但全落在滑價假設上；exec cache 與日線 panel 是**兩條還原軌**、跨軌相除必錯；frozen 存活但**幅度是 regime**（載體 3.4× / 指數 2.8×）且**DEV 的動態排序歸因未在 OOS 重現**；**預註冊的幅度預測比方向預測有資訊量** | [tw_stock_strong_move](./tw_stock_strong_move/closure.md) |
| L-BP01~06 | TW 榜單池與籌碼：**榜單本身就是選擇**（池 556→40~86 檔使隨機 k null +10.2→+12~+27，載體只掉到 +17~+31，縮池與選股不疊加）；**盤後公布資料的「次日 IC」必須先拆隔夜段**（外資 close→close +0.038 全部來自 close→open 跳空 +0.105，兩條可交易腿皆負 −0.004/−0.005，等於假設能用公布後資訊買公布前收盤）；**覆蓋率要問對方向**（新資料∈舊資料 0.579 是錯的 universe，交易池∈新資料 0.9950 才是判準）；**量綱檢查要拿權威源當分母**（以 bars 量評分違反 4.1e-3，換交易所量後 2.3e-06，bars 在違反列只有 0.537）；`tw_daily.bars` 成交量另有 857 列/234 檔（含 1102/1216/1301/1303）**以張非股記錄**，絕對量判準須先處理；零參數規則第五度勝新資料源（mom20 +34.4 vs 外資 +10.0 vs 籌碼×動能 +16.6，後者 roll null 0/4） | [tw_stock_board_pool](./tw_stock_board_pool/closure.md) |
| L-OP01 | 操手情報管線（YouTube 逐字稿 → T1 Haiku chunk 閘門 → T2 Sonnet）**chunk 層 T1 閘門不穩定**：同一組 chunk 重跑 T1，chunk 層一致率 0.558、rule-segment Jaccard 0.475；位移半窗重切後 0.396 / 0.363；主張集 coarse-sig Jaccard **0.156 ≪ 0.6** → y0000 批次無效（反向 0.875、grounding 0.833、channel_rules 21 三門檻皆過）。LLM 變異單獨已壓破門檻，邊界效應再扣 ~0.11；口語語料沒有推文式天然邊界，PTT 管線的 T1 設計不可直接移植。**不放量 247 部**；修法（拿掉 T1 閘門／segment 層標記／T1 升 Sonnet）需重做同輸入重跑 + 位移兩個對照且判準不變。情報面：字幕優先（202/247 有創作者字幕、0 自動字幕）使 ASR 需求縮到 45 部；large-v3 對核心詞「當沖」錯 4/5；借券「日利率 7%」= 現沖鎖死的標借懲罰費率（每日上限），影片沒錯、研究者第一次修正錯（法規數字 `needs_regulatory_check` 規則擋下的是研究者誤判） | [tw_stock_daytrading_operator](./tw_stock_daytrading_operator/reports/claims_ledger.md) |
| L-OP02 | 現沖放空的鎖死尾部**可量測且每年都致命**（分 K 同軌量測）：gap top-10 空方收盤鎖死率 DEV **18.3%**（逐年 7–26%；2025–26 26.5%、2026 34%）；鎖死條件尾部 ≈ **+600 bps**（隔日開盤回補 +310 ＋ 券差借券費 +288/日，實際費率 ~3%/日、非上限非零）；break-even 鎖死率 **7.1%** → 路線 A（43.5 bps）真實期望 DEV **−67**、2025–26 **−80**，**八個年度無一為正**（2021 疫情多頭 −117 最差、2022 空頭 −43 最好）；fee=0 仍全負。census 的「零滑價 +42.9」是「未鎖死日 +69~+246、鎖死日 −600」的平均，執行上拿不到。不是 regime 問題——第一版「0.4%→26% 趨勢」是日線還原價 artefact（L-OP07） | [tw_stock_daytrading_operator](./tw_stock_daytrading_operator/reports/short_exec_measurement.md) |
| L-OP03 | 路線 B（融券當沖，稅不減半 58.5 bps）以 census §2.5 重跑：零滑價只剩 gap k=10 **+27.9**（2/12 格），帶滑價 **0/12**；融券可得性／平盤下放空／處置股／標借尾部皆未建模，且鎖死日（18%）融券同樣買不回、變非自願隔夜倉 → **空方兩條執行路線皆不可宣稱**，L-TSM11 收緊為「路線 A 每年皆死、路線 B 不可宣稱」 | 同上 |
| L-OP04 | 盤中 breakdown 進空（前日漲停 ∪ gap top-10，跌破 09:01–09:30 低點以該 bar 收盤進空、13:25 出）：淨 A **−29.2** / 淨 B **−36.4**（零滑價），六年無一年轉正；**比同名同日隨機分鐘進空差 49 bps**（+18.6 vs null +67.7）——負漂移日內腿上「順勢確認」是反向指標（L-TSM10 的空方鏡像：愈早空愈好）。每檔每月 1.3 次過 H-EVENT (a)，但每天 8–12 筆，事件式只在檔層成立、組合層仍是 census | 同上 |
| L-OP05 | 價位分箱（R29「只做 10–35 / 100–350 元」）死：census 全池五箱日內腿毛利 **−14 ~ −27 bps 全負**（分 K 軌分箱）、0/5 過 +23 地板；tick/成本比確實隨價位變（0.7–2.0 tick 過 23 bps）但比漂移小一個量級；<10 元箱過 null（−13.6 vs p95 −19.7）仍差地板 37 bps → 結構性停損 H-OP-01 不開 | 同上 |
| L-OP06 | （資料）現沖鎖死費率有公開逐日逐檔歷史：TWSE `rwd/zh/dayTrading/BFIF8U`（2014-05 起）、TPEx `www/zh-tw/intraday/fee`（2015-06 起），欄位 = 股數 × 費率(%/日，收盤價計，上限 7%)；2019–2026 共 132k 筆、加權 298 bps/日、5–14% 股數在上限。與 `BFIB8U` **標借**（證金融券差額，屬路線 B）是不同制度；影片「借券每天 3~7%」對的是 BFIF8U 的高端。回補工具 `tools/tw_daytrading_operator/fetch_daytrade_borrow_fee.py` → `Datas/tw_daytrade_borrow_fee.pkl` | 同上 |
| L-OP07 | （資料，跨 campaign）**`tw_daily.bars` 的 OHLC 是除權息還原價，不是成交價**：與分 K 最後成交的比值 2019 中位 **1.205**（p90 1.45）、2021 1.126、2023 1.032、2024 起 1.000（yfinance 式 auto-adjust）。凡拿它當「raw」跟分 K 相除都是跨軌（L-TSM12 的第三條軌）：本 campaign 第一版漲停價／隔日開盤因此失真（鎖死率 4.6% → 18.3%）；`tw_xsec.common.locked_at_1300`（`p1300 / raw_close(t−1)`）亦跨軌，2019 誤標 **8.2%** 名字為 13:00 鎖死（2024 1.6%）→ `aprime` 池 2019–2022 多剔 4–6% 名字（tw_xsec / strong_move / board_pool 共用；方向性影響未評估，open thread）。分 K 軌前收用 `Datas/tw_min_close_panel.pkl`（exec cache `px_last`） | 同上 |
| L-TRI01 | TW 多方**日內腿的負漂移分佈在全天，不是早盤現象**：九個 30 分子窗在全池／衛生／當沖候選池全負（c01→c10 −20.5 / −25.8 / −36.9 bps，六年全負），最差子窗是 **12:00–12:30**（−8.2）而非早盤（c01→c02 只佔 22%）→ handbook「早盤看戲」以每分鐘流失速率成立、「中盤主戰場」不成立。最強的負漂移標記是盤後資料：`dt_share(t−1)` 三分位單調 −9 / −24 / −44、注意(t−1) 名字 −97（D1 池條件剔掉的正是最深負漂移那群）；振幅池再 −10（L-TSM10 同型） | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| L-TRI02 | handbook 的零參數隔日沖狀態 S（站穩 session VWAP ∧ 貼今高 0.995 ∧ 量能）**不含選擇資訊**：套全衛生池毛利 +22.7 < 同池隨機 k p50 +31；四個池臂（振幅 / P-A / P-B / 領頭羊→落後股）× S 在 58.5 與 38.0 兩檔皆未過「四折中位 > 隨機 k p95 且 Q1 > 0」，最好的池臂 1 毛利 +47.8 ≈ 振幅池隨機 p95 +48.5 → **+47.8 全部來自振幅池位移而非 S**，A1 = L-TWX01 重述。f=0 續抱全臂 −35 ~ −74（S 名字隔日日內腿 ≈ −50，「開盤即出」方向正確） | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| L-TRI03 | （資料，跨 campaign）**漲幅榜分母換成 1min 軌前收會改變結論**：gainer-1300 rank1-10 毛利 +64.4 / net@58.5 +5.9 / net@38.0 +26.4（Q1 +18.8），比 A′ 同臂高 30 bps，差異來源 = A′ 用 `raw_close(t−1)` 跨軌（L-OP07）、本池再加 10 bps。過 lagged-hygiene、可買性（5.1% 貼漲停，剔除後 +60.9）與軌一致三項審計 → **tw_xsec 的 gainer 結論需以 1min 軌重讀**（open thread） | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| L-TRI04 | **出場紀律的價值 100% 是縮短曝險，沒有路徑資訊——而 null 選錯會給出相反答案**：多方日內腿上「規則 − 續抱」= +10.5 ~ +19.7 bps，對**出場分鐘置換 null** 過 p95（+2.6 ~ +8.2）看似紀律有效；但該 null 有 fallback 偏差（借來的分鐘早於本身進場時退回續抱、曝險被灌長，p50 恰為觀測值一半），改用**同曝險（持有時長）置換 null** 後 **8/8 格為負**（−1.3 ~ −5.3）。每分鐘漂移：停損臂 −0.41 vs 續抱 −0.09 bps/min（停損必在下跌那根出場、吃價差）。→ **棄權／出場研究的 null 必須配對曝險，不只配對頻率**；design 寫 null 時要指定「置換什麼」 | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| L-TRI05 | **分鐘級停損規則在 1 分 K 上會退化**：「進場 bar 低點 + 5 分 K 移動防守」觸發率 **100%**、中位持有 **2 分鐘**、42.5% 的交易毛利恰為 0、每筆成本倍數中位 3.4 → 量到的是 tick 粒度與價差不是紀律；移動防守只能採進場後**才完成**的 5 分 K（否則進場前的 5 分 K 低點會壓在市價之上、下一根即出場，三條臂退化成同一條）。停損成交以「下一根 volume>0 bar 收盤」近似時，實測比停損價位好 1.1–4.0 bps（對停損臂有利的假設，仍輸同曝險 null） | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| L-TRI06 | **日層擇日不動第三次反向**：0050 前收 < 20 日均線（f = 0.35）套在四個隔夜載體 × 兩檔成本 + 三個日內臂共 11 格，ΔSharpe(Q1) 對同比例隨機**日** null = −0.31 ~ −3.7，**無一格為正**，在唯一 net 正的載體上代價最大 → 棄掉的是比隨機日更好的日子（G2.5 24/24 反向、L-TSM05 的複製）。**日層 null 的正確形狀 = 「同棄權天數、隨機日」**：用「同日內隨機丟同樣張數」對整天棄權會退化成自己（第一版即此 bug） | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| L-TRI07 | **「不動」的路徑層沒有日內自相關、名字層唯一的資訊是既有池條件**：連賠 3 筆／當日 −5%／一天 ≤ 3 筆下，規則保留的交易每筆淨值 −44.1 vs 基準 −44.2 bps、對日內順序置換 null 為 −0.6 ~ −1.8（8 格 7 格反向），ann 改善與 f 一比一（與 scaled 線差 ≤ 3.4 bps）；名字層 4/40 格過 null 且全在「S 全體」這個本就無選擇資訊的載體上，棄權方向＝「留高振幅」＝已預註冊的振幅池條件（L-BP01 縮池形狀），在已內建振幅的臂上邊際 0、在唯一 net 正載體上為負。路徑層要有意義必須把並行組合改寫成**單部位順序交易者**，且指標用算術（順序書每日 −3~−12%，複利撞 −100%） | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| L-TRI08 | **handbook「A 轉」方向對但壓不過鎖死線**：10:30 前路徑峰值 ≥ +5% 的名字 `p_lock` = **31.9%**，加「回落 ≥ 2%」→ 11.3%、再加「30 分反彈失敗」→ **10.7%**（DEV）／11.1%（已花面），四折 4/4、逐年 5/6 皆 ≥ 現沖放空 break-even **7.1%**（L-OP02）→ A 轉放空併入 L-OP02/04、帳本 HB-08-11 **已否證**；嚴格版（峰值同時是當日最高）18.9%。附帶方法：**日層旗標（`lock`）的「同名同日隨機分鐘」null 構造上退化**（任何分鐘同值），要改用巢狀人口分解當參照 | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| L-TRI09 | （資料）Phase 0 四組資料層落地 NetGetStocks（2018-11 起、每日 cron 22:40–23:10）：**「不得現沖」的權威旗標是當沖清單缺席**（處置期 2019–2025 100% 缺席；2026-08-10 起處置第 6–8 個交易日重回清單，`needs_regulatory_check`）；注意交易資訊盤後公布 → 只能 t−1；`dt_share(t) = dt_shares/(v_day×1000)` 同軌（不用 `tw_daily.bars.volume`）；融資融券／借券全部換算為股，券資比 2019→2026 由 0.038 降到 0.006、借券賣出/日量 p90 0.08→0.14；重大訊息 93% 在 13:30 後 → 只能 t+1 事件旗標，cnyes 是唯一可截盤中的新聞源（09:00 前 10%），月營收保守可用日 = 次月 11 日 | [tw_stock_tristate](./tw_stock_tristate/closure.md) |
| L-MIC01 | **個股期貨不是負漂移名字的載體**：TAIFEX 逐日行情 2018-11 起落地（`futures.daily` 3.54M 列 / `stock_contracts` 351 張含 31 張已下市 / `margin_snapshot`，cron 23:20），有合約標的 201→272、日均 ≥ 100 口 110→205（2019→2026，市場在長大）；但多方日內腿最負三個十分位 ∩ 有合約 ∩ 當日 ≥ 100 口的逐日名字數年均 **6.3 / 10.4 / 9.0 / 6.7 / 6.6 / 8.8 / 8.8 / 17.5**，8/8 年 < 20 檔/日 → 凍結 kill、路徑關閉、無回測。機制：掛牌跟市值與成交額走，負漂移最深的是小型高當沖比重名字——D1「有合約 %」2.5–20% vs D10 48–84%、單調（預註冊的反向）。事實列舉（非成本結論）：收盤最後最佳買賣價價差 p50 40–55 bps 與現股當沖 43.5 同量級；基差 p50 0 ~ +32、p10/p90 ±45–130；期貨成交股數 ≈ 現貨 1/6–1/10；契約 08:45–13:45、第三個週三到期、最後結算價 = 現貨收盤前 60 分鐘算術平均。已下市契約只能從 `getFutcontract.do?queryDate=` 依日期抽樣取得 | [tw_stock_microstructure](./tw_stock_microstructure/reports/w001_futures_census.md) |
| L-MIC02 | **台股橫斷面 IC 的鏡像結構**（W002，54 特徵 × 6 target 逐日橫斷面 Spearman、衛生池 234 檔/日）：波動／散戶家族（30 日振幅、當沖比重 t−1、20 日波動、融資使用率 t−1、昨日振幅）對多方日內腿 IC **−0.11 ~ −0.14**、對隔夜腿 **+0.12 ~ +0.15**，四折與 0050 四象限全部同號、MI 0.03–0.07——tristate 名字層 ρ(日內, 隔夜) −0.73 的逐日版；合成 24h 只剩 −0.03、h5/h20 −0.04 ~ −0.06 且 BearHigh 翻正（regime 依賴）。`has_fut`（有股期 = 大市值）是同一結構的反面（+0.09 / −0.09）。衛生池 20/60 日動能對 h5/h20 是**弱反轉**（−0.02 ~ −0.03，四折同號）而非動能；新聞（cnyes ≤09:00）、美股前夜族群、股期 OI 變動在六個 target 全 no_power；月營收 yoy 只在隔夜 +0.05。方法：橫斷面逐日 IC 下 \|IC\| ≥ 0.02 是低門檻（107/267 格過）、判準要配 IR 或幅度分層；target 進場價為視窗 VWAP 時，同視窗特徵（最後一筆 vs VWAP）IC 含機械項（`pos_c01` +0.20）必須另標剔除；鎖漲停旗標是不可成交不是資訊 | [tw_stock_microstructure](./tw_stock_microstructure/reports/w002_tw_layer1.md) |
| L-MIC03 | **台股一日腿的監督式上界**（W004，LightGBM q=2% 尾部 × W2 strong_test、inner-val 四折、junk/shuffle/隨機 k/滾動 null 齊備）：**日內腿**——尾部命中率 3.4× 過 junk，但 net@43.5 中位 **−91.5 比隨機進場續抱 −59.8 更差**（4/4 折、gross −38 ~ −81 < 池 −20.7）：分類器為了尾部買最高波動名字（vol20 rank 0.86），L-TSM02「尾部命中率不是瓶頸、GBDT 退化成買最高波動」在一日腿完整重現 → 多方日內腿的進場點／出場紀律／名字排序／監督式四軸全關。**隔夜腿**——可學（4.2×、gross +65.8 vs 池 +30.6）、net@58.5 中位 +6.3 / Q1 +3.3 過零參數規則與滾動 null，但帶滑價（09:01–09:15 出場窗 sd/mean）4/4 折負、逐年 2/4 負、對 0050 24h 只贏 2/4 = **L-TWX01 selector 第三次重現**（rule → A′ → GBDT），沒有新井；38.0 檔零滑價 +26.9 與 T001 gainer-1300 同屬「只值得前向量測」。方法：一日腿 label 用 purge 41 仍受幾何限制（DEV 1,452 日剛好）；特徵清單在整個 DEV 上選出、junk 臂只對照隨機特徵不對照「同樣篩選過的隨機特徵」 | [tw_stock_microstructure](./tw_stock_microstructure/reports/w004_supervised_bound.md) |
| L-RC01 | regime-conditioning 非槓桿；資料集軸（L1–L4/conditioning）全關；正確 null=shuffled-z 循環滾動 | [tw_regime_conditioning](./feature_diag/tw_regime_conditioning/closure.md) |
| L-3C03 / L-3C04 | v5-139 監督端不破 v3-94（K1 高維假象）；junk 對照臂=加特徵 probe 標配；E2 邊界格不複現（L-3C04） | [gbdt_3class_v5](./btcusdt_1min_gbdt_3class_v5/closure.md) |
| L-3C05 | class weighting=純校準、與特徵集無關（K1；L-3C02 第三次確認）；階層分解讀數（M/D 通道+per-class AUC）標配 | [gbdt_3class_w1v5](./btcusdt_1min_gbdt_3class_w1v5/closure.md) |
| L-AL01 / L-AL02 | 出場資訊=進場資訊重推導（r_h 類別工程窮盡）；binary MI 負 p95 null 陷阱→rank-AUC 交叉裁決（L-AL02） | [gbdt_actionlabel](./btcusdt_1min_gbdt_actionlabel/closure.md) |
| L-TT01 / L-TT02 | τ 時點軸（K2）：統計雙 gate 首過但 U 型條件分佈期望值收縮不可執行；oracle-exit 恆正=噪音 premium 只當 kill switch、時點 probe 必配 decision-dispersion（L-TT02） | [gbdt_tte](./btcusdt_1min_gbdt_tte/closure.md) |
| L-TT03 | τ 回歸重編碼（K2b）：高熵是標籤性質非 artifact；GT-D 必要非充分；出場 headroom 大宗=側配（方向） | [gbdt_tte_reg](./btcusdt_1min_gbdt_tte_reg/closure.md) |
| L-HP01 | HGB 容量軸關閉（K-OF；K-R 未觸發）：凍結點=平坦高原頂部、高容量單調有害；inner-val+配對 Δ-null=調參 probe 模板 | [gbdt_hgbparam](./btcusdt_1min_gbdt_hgbparam/closure.md) |
| L-HP02 | 超參數×v5 交互 null：junk 臂完整對稱選擇協定=選擇端 curse 量測（未來加維度+調參的預設門檻） | [gbdt_hgbparam_v5](./btcusdt_1min_gbdt_hgbparam_v5/closure.md) |
| L-TQ01 / R-TQ01 | R-TQ01：v3_C00 top1%@maker GT-E 4/4=saga 首次經濟 gate 過（立案≠可交易）；L-TQ01：經濟判準選擇軸 null、tail-selection curse 帶比 score_ic 寬一個量級 | [gbdt_topq](./btcusdt_1min_gbdt_topq/closure.md) |
| L-XD01 / R-XD01 | L-XD01：in-sample 選點偏置**雙向**（過緊/過鬆皆見）→選 τ 必用與 fit 不重疊持出段；R-XD01：執行 bracket 未決、風險定位出場腿（進場端良性） | [gbdt_execdom](./btcusdt_1min_gbdt_execdom/closure.md) |
| R-TH01 | GT-F′ 4/4：持出段（inner-val）選點可部署（saga 首次）；部署誠實門檻≈0.600；三面同框協定=選 τ 宣稱標準模板；去重會計 2/4 弱化屬 L2；L-XD02 未觸發 | [gbdt_tau_heldout](./btcusdt_1min_gbdt_tau_heldout/closure.md) |
| L-XO01 | 出場軸紙上死：ORACLE−frozen 落 vol-matched off-signal null p50 正中（√W 縮放=純噪音幾何）；rule 家族零增量（ts60 最優）；gated executor RL 第三度 NoGo 於零算力；oracle 類讀數必配 vol-matched null | [exit_oracle](./btcusdt_1min_exit_oracle/closure.md) |
| L-XT01 / R-XT01 | R-XT01（ortho 輪重定位）：非獨立資訊軸——RESID（rank 去方向）全死+等容量純方向≥XT=edge 全由方向中介；存留價值=方向訊號唯一 test-verified 高容量操作點（DEF2×240 去重 med 4/4 折 +8.0~+9.8@mk2 逐折勝 vol-matched p99；XT\TH>null p99=容量非資訊，R-TH01 min-τ 點切太深）；taker 僅 +0.57=maker 依賴；⚠supp 輪：Q1 −11~−72、mean per-fold [+0.86,−1.07,+7.66,+4.19]=med 穩健 mean 薄肥左尾；L-XT01：置中/zigzag 標籤高 IC=nowcast 洩漏（統計 GT 必附特徵歸因）、min-τ 掃描不可以 n_clu 作 break（駝峰型）、選點面 med≈門檻=停止規則機械產物必 A/B 硬化 | [gbdt_extremum](./btcusdt_1min_gbdt_extremum/closure.md) |
| R-DC01 | 方向軸高容量操作點（τ_dir^cap [0.618,0.534,0.646,0.627]，容量錨=XT bar 數）test comb med@mk2 +7.44 > vm p99 +0.91 立案；f2 折層未過自身 null（n=115）；tk10 comb −0.56=maker 依賴；肥左尾同 R-XT01——部署前置=尾部管理或 L2 計價 | [gbdt_extremum](./btcusdt_1min_gbdt_extremum/closure.md) §4c |
| R-L201 | L2 兩輪（spot aggTrades，E1=R-TH01 錨 4/4）：執行面全解——maker 兩腿 definite-fill 0.89–0.99+Close 會計 tape 誠實（縫隙 med ≤0.9bps，R-XD01 悲觀格過度保守）；r2 全功率 P1r2 PASS：maker-chain 會計 E1 chain_med 4/4 正（med₄ +4.22）、**E2=R-DC01 chain_med [+15.2,+8.8,+6.2,+4.8] 且 mean 四折全正**=目前唯一 med+mean 雙正載體；肥尾仍在（chain_q1 −8~−47，L-TM01）；部署優先序 R-DC01 > R-TH01 點 | [l2_exec](./btcusdt_1min_l2_exec/closure.md) |
| L-TM01 | 肥左尾=方向錯誤固有分佈，非 vol 可分離：corr(RV,net) 微正+corr(RV,\|net\|) 正=vol 放大兩尾淨貢獻偏正；worst-5% 對 RV 頂端兩分位集中度僅 ~0.4（f1 例外）；vol-parity/頂分位排除兩桿 B 面全死（隨機排除 null 免疫）；尾部管理宣稱必先過歸因集中度 ≥50% 線 | [tailmgmt](./btcusdt_1min_tailmgmt/closure.md) |
| L-PD01 | 組合層分散軸關閉（GREY）：三載體=「方向單因子+timing 殘差」（ρ̄ +0.456/λ1 0.618 未達拷貝線；DC-TH 巢套 corr 0.73）；等預算組合 dCVaR05 vs 成員平均 4/4 折正但薄（iv +0.09~+0.34、test comb +0.19 bps/日）、vs 最佳單載體多數負；**左尾共現 3–5× 獨立期望、3/3 pairs 超 circular-shift null p95=尾部系統性、分散不出去**；組合宣稱必雙基準（vs 平均+vs 最佳）+共尾檢定；單載體部署優先序維持 R-DC01（XT+DC=唯一尾部貼平組合） | [portfolio_div](./btcusdt_1min_portfolio_div/closure.md) |
| L-LR01 | 標籤軸關閉（NoGo）：triple-barrier/CUSUM/uniqueness/hysteresis 重定義進場母體不可轉移——heldout med₄ +19.17 冠軍 test 面容量崩（n_clu 38/36<50 於 2/4 折）+f1 均值轉負；型態(a)（方向先錯熬過波動）佔 R-TH01 母體 29–38% 為真但標籤層不可分離（L-3C05 標籤版；對照 L-XO01 出場層同構）；CUSUM 同框抽樣只砍容量不加 edge；hysteresis k=heldout 過擬合磁鐵；insample 面選標籤族會加冕 +60bps 假黃金（Δ+29~+53）；Phase 0：τ* 折間離散 56% 為校準刻度假象（f0 真離群）；監督鏈四面圍死（L2/出場/組合/標籤），唯一存活=R-DC01 | [label_redesign](./btcusdt_1min_label_redesign/closure.md) |
| L-TC01 | 選點層軸關閉（NoGo，但方向與前四面相反）：零自由度校準門檻 calib_pi0.5107（π̄=median π*，τ(π̄)=[0.605,0.475,0.645,0.645]）test 面 maker 域全維度優於 per-fold τ*（clu med₄ +0.795→+6.53、Q1₄ −1.58→+3.73、正折 2/4→3/4、n_clu 4/4≥50）＝per-fold 選點自由度是 test 面負資產；但 clu tk10 med₄ −1.48 敗 R1-a②——校準修選點自由度、修不了成本域（taker 死與 R-L201/R-DC01 同構，訊號層 gross ~+8.5bps/clu 天花板）；insample 臂同點虛報 +15~+72；監督鏈五面圍死（L2/出場/組合/標籤/選點），唯一存活=R-DC01 | [tau_calib](./btcusdt_1min_tau_calib/closure.md) |
| R-CT01 | 部署首選換位：calib_pi0.5107 全量 tape 單讀（E3 9,398 ev/264 全事件日，maker-chain 會計）G1+G2 全過——chain_med 4/4 正 med₄ **+8.324 > R-DC01 +7.481**、chain_mean med₄ **+5.385 > +2.651**、容量 2×；L-TC01 誠實邊界第三條兌現（tk10 的 8bps 壓力成本在實測 maker-chain 域不存在）；⚠f1 mean −2.11 仍負（第八次同型）=未繼承 R-DC01 唯一 med+mean 雙正性質（§7 完整版 ③ 會敗，透明記錄）；肥左尾原樣（q1 −14~−45）；仍不加冕、不可交易宣稱 | [calib_tape](./btcusdt_1min_calib_tape/closure.md) |
| L-MG01 | 觀測模態軸（免費域）關閉：三模態 oracle-MI gate 全 NoGo——ΔMI_excess M1 OI+positioning +0.0045 / M2 aggTrades 逐筆 +0.0049 / M3 DXY +0.0004（報讀線 0.05 的 1/10、與純噪音錨同級）；OQ-26=否（OI 不獨立於 V3+MTF，funding 死法 L-MO10 在 positioning 全家族重演）；L-MO19 由聚合面推廣到逐筆面（size/intensity/impact 全 ≤0.0048）；方法論：低頻模態 ffill 廣播單獨-MI 膨脹（0.029>基線 0.0135 假象），任何低頻模態宣稱必配 joint+同構 shuffle-null（KSG 維度偏差 raw −0.034 由 null 吸收）；情報：data.binance.vision「沙箱封鎖」真因=本地 DNS 污染，--resolve 可繞過=Vision 全歷史檔案域可用；剩餘選項=部署工程/非 BTC 標的/付費 L2·on-chain（採購在用戶） | [modality_gate](./btcusdt_1min_modality_gate/closure.md) |
| L-FT01 | frozen test(2022-01→2025-05)雙重記名消費:R-CT01/R-DC01 真 OOS 終局讀取——靜態 f3 部署 @mk2 R-CT01 Sharpe +0.05/CAGR +1.0%(≈打平)、R-DC01 −0.25/−5.7%,@tk10 兩者全滅(CAGR −46%/−64%);重訓 16×(80 天節奏,τ=iso⁻¹(0.5107) 零自由度延伸)事件 med 恢復 +1.1→+4.7 bps 但 PF 0.892/Sharpe −0.68=**edge 死亡假說勝出,重訓不可修**(陳舊性只解釋中位數面,左尾 Q1 −33 原樣+容量縮半);信心分箱簽名:dev 單調有效(0.65+:58→65→84→100%)→2022+ 靜態 0.70+ 反轉(47.8/43.1/37.8%)=陳舊模型最高信心區=regime 翻轉最徹底處,重訓修復反轉但抹平梯度(全 bin 50–56%);dev 面視窗 ablation:expanding 中性偏優(f2/f3 med+容量 5.6–7.6× 升,大樣本收縮 p_side 極端自信)=460k literal 非最優;紀律:frozen test 已花費,2022+ 此後任何調參/選點=in-sample | [frozen_test](./btcusdt_1min_frozen_test/report.md) |
| L-IMB01 | 估計層 class-imbalance IC/MI 前後比較(方法學):偏差機制真實(合成對照 CTRL_DIR h=1 被 natural-prior MI 折價 2.8×,逐字吻合 I=Σp(y)KL 線性折價)但 v3-94 排名免疫(mi_nat vs mi_bal ρ 0.95–0.99/top20 16–20/20,h∈{1..720} 全域,無被掩埋稀有類特徵群);真篩選偏誤在反向=h=1 pooled IC 次成本雜訊高估(active-only 腰斬 0.042→0.020,h≥30 消失);oracle label 實測 51/24/24 溫和+D30≡D240 飽和,重算 max mi 0.0033/0.0031 距 0.3 門檻 ~90× 根因 A 不翻案,且 oracle-MI ≈ forward-return label 1/2(擇時+成本資訊更稀薄,印證 L-XO01);**方法定調(用戶 07-29):之後 MI 雙報 nat+bal 各配自身 null+one-vs-rest AUC+Kish n_eff,h=1 IC 必配 ic_act,禁 resampling 評估**;訊號峰值 h=60(RSI 均值回歸 IC −0.085)12h 內衰亡 | [imbalance_icmi](./btcusdt_1min_imbalance_icmi/closure.md) |
| L-DH01~03 | oracle 容錯掃描 Stage 1：premium(Δ,h) 面無紅區（慢角落 cost<2%=瓶頸是方向資訊）；容錯旋鈕=h 非 Δ（jit5 −0.45→+0.93）、帶寬≠容錯；oracle-derived 標籤 AUC 不可作 gate（後視鏡+nowcast 汙染，裁決必落 P&L 直測）；交叉區 {(Δ15,h15,τ0.6)} 過雙否證器 → Stage 2 | [oracle_tolerance](./btcusdt_1min_mcts_oracle/reports/oracle_tolerance_map.md) |
| L-S2-01~03 / R-S2-A1F3 | Stage 2 DQfD G1 結案（fold-win 0/8）：~~B2 τ0.6 監督執行器升格部署候選~~（**2026-08-18 撤銷**，Stage 3 揪出 lookahead bug，見 L-S3 列）；R-S2-A1F3 經 Addendum 重定性=+52.6 為選模尖峰（鄰點 −78/−47、train −19.8、跨 fold 12/12 死、demo 一致率=獨立基線→L-S2-01 升級：demo forcing 無可測貢獻）；15MIN env=（Δ,h）約束零修改實現、熵全程無塌縮（L-EP01 熵崩潰=1min 頻率產物）；遲滯 τ 執行器對高熵策略退化；best 檔名字典序陷阱 | [stage2](./btcusdt_1min_mcts_oracle/reports/stage2_dqfd_cell1515.md) |
| L-S2-04~05 | 選模 winner's curse 三件套護欄（split-selection/±1 鄰點穩定/train 段重放為正，RL best-ckpt 正讀數宣稱前置）；Stage 2b 退火時程 2× 消融（6M/3M）四判準全不成立→時程軸關閉：72/72 週期 ckpt 全負、demo 一致率三點 ≈ 獨立基線、best-on-valid 反前移退火早段、破產時鐘後移未解除；reward 幾何修復屬 Stage 3 不得以時程消融替代 | [stage2b](./btcusdt_1min_mcts_oracle/reports/stage2b_anneal2x.md) |
| L-S3-01~03 | **Stage 3 糾偏（B2 撤銷）**：dh_ce_probe.build_features close_time 錯位 1440 bars（V5 warmup 剔除 + pandas insert RangeIndex 靜默對齊）→ 決策點用 t+15d 未來特徵，MS_Return_1440 直接變現 (t,t+15d) drift；修正後 B2 四 folds 全負（F3/F4 −55.3/−23.2）、CE 反升（aucT 0.58-0.66=nowcast 族統計活經濟死）→ Stage 1.5/1.5b 全 grid 作廢、Stage 2「輸 B2」重定性「監督與 RL 皆負」；紅線：merge_asof 型儀器必附特徵值 vs 可信網格逐列驗證＋時間欄取 processor 自帶；與家族史矛盾的突正讀數（delay 不敏感/CE-P&L 背離/長視窗欄位）先過洩漏審計再開戰；teacher 重放自洽 assert 是本案唯一攔截點（蒸餾/模仿管線不可省） | [stage3](./btcusdt_1min_mcts_oracle/reports/stage3_distill_finetune.md) |
| L-S4-01~03 | Stage 4 慢 cell DQfD+BC h-sweep：注入正解=loss 端 BC 錨恆值不歸零（一致率 69–88% vs forcing 40.4%≈基線；行為端退火=零保留）；「教對課」（demo 頻帶匹配成本結構：h60/h120/h240 劑量反應與兩平門檻排序一致）+「能記住」缺一不可；h240/F3 seed 複製（≥2/3、s0 帶 17/18 正）但 F4 帶負轉移失敗 → 行為先驗 alpha 為 regime 條件性（高 |trend| 月動量、Jan+May 84%）、三 seed best 全落 BC 高劑量段（final 全劣於 best=on-policy 侵蝕）；overfitting 與資料量無關（+15% gap 重合）；機制驗證（一致率 vs 獨立基線）必須前置於績效判讀 | [stage4](./btcusdt_1min_mcts_oracle/reports/stage4_hsweep_bc.md) |
| L-S4-04 | Stage 4 p3 Δ=1 加測：機制天花板隨 Δ 變細升高（BC 錨終態 98% 克隆）但經濟對殘差不一致容忍度歸零——98% 一致仍 36/36 ckpt 破產、train 段重放亦負（vs demo 同段 DP +3.28M bps）；「教得會」與「付得起」為獨立軸，注入 cell 的兩平需求（成本結構）先於機制設計硬約束；五點劑量反應（d1h30→15min h240）單調同曲線；1min+BC 錨無 always-hold 熵塌縮（L-S2-02 加註：崩潰時鐘=1min+無錨組合產物） | [s4p3](./btcusdt_1min_mcts_oracle/reports/stage4p3_d1_hsweep.md) |
| L-S5-01 | Stage 5 成本倍數 demo G0/G1 離線裁決：36 標籤集（ft/mfe/he × d1W{60,300}/d15W{4,20} × n{2,3,5}，障礙 n×14bp RT、additive gap-zeroed 座標）全過預註冊 K1/K2——**高毛利 oracle 系標籤「net(j=1) 轉負」型 kill 不 bind**（pooled valid net0 550–3500 bps/day），G1 辨識力全在 retention 曲線；容錯排序 he>mfe>ft、**主導軸=段長對延遲的重疊率非出場精度**（P-S5-1 兩項反預測：G0 最漂亮與衰減最陡都是 ft 非 mfe）；ft 短段×每段邊際貼 B 最脆（d15W4 家族 j=5 全 fold 轉負、ft_d1W60_n2 j10 剩 4%）；容錯冠軍 he_d1W300（進出場各延遲 0–10bar 仍保留 97–98%）=300min 點對點慢頻趨勢先驗，與 h240/TSMOM 同構=「容錯本質是低換手」；同 wall-clock 延遲下粗決策格（15min）較穩（bar 座標結論反轉，跨 Δ 必 wall-clock 對齊）；漏段線性 1.000–1.006=無單段集中 | [stage5_g0g1](./btcusdt_1min_mcts_oracle/reports/stage5_g0g1.md) |
| L-S5-02 | Stage 5 G2 MI probe（全 36 臂 ×F1–F4=144 cells）：市場 obs 對成本倍數 demo 標籤**統計顯著但量級極微**（|mi_nat|≤0.065 nats，距 oracle-MI gate 0.3 五十倍，幾乎全臂超自身 circular-roll null=根因 A 第五度背書）；**交集天花板=null 水位、經濟全滅**（144/144 自由 argmax 路徑 pred_net<0、capture 全負 d1 臂 −0.9~−2.9；hit 超 null 僅 d15 短窗臂 +3~7pp 密度效應；G1 容錯冠軍 he_d1W300 hit<null 0/4）；破碎機制=demo ~570 段 vs probe ~16k 段+延遲 200+bar+翻倉燒成本（統計活/經濟死 L-DH01/L-FF01 同構重現）；**G1 量可執行性、G2 量可預測性，兩軸正交**；歸因框架=G3 正讀數超出 null 部分全額記 BC 行為先驗非可預測性（Stage 4 h240 機制獨立確認） | [stage5_g2](./btcusdt_1min_mcts_oracle/reports/stage5_g2_mi.md) |
| L-S5-03 | Stage 5 G3 三臂 PPO+BC 裁決（he_d1W300_n3/he_d1W60_n3/mfe_d1W300_n3 × F3，gate 全敗）：**「教得會＋付得起≠找得到」三分離終局**——克隆 99%+ 三臂皆成；容錯 buffer 兌現（最稀疏臂破產迴路切斷=L-S4-04 死因解除、best 觸零）；定位失敗（交集 hit≤null 兌現 G2 天花板；例外=mfe_d1W300 首見超 null +4~7pp 且超 G2 監督天花板=BC 行為先驗定位貢獻首個非零讀數，capture −0.03 不足變現）；**經濟排序跟隨 demo 段密度（換手）單調非 G1 retention**（510段→−29觸零/1058→−58/2796→−210+全破產）——buffer 每段固定 (n−1)×cost、段密攤薄；完備性：餘 33 臂 (retention,密度) 皆劣於已測→注入軸關閉；容錯 demo 設計正資產=破產迴路可工程切斷 | [stage5_g3](./btcusdt_1min_mcts_oracle/reports/stage5_g3.md) |
| L-S6-01 | Stage 6 TA 理論 demo 普查+G0'+G1' 離線裁決（observable-defined 雙軌，spec 預註冊 5ad2211）：**Track A 8/8 可執行 base 臂 G0' 全滅**（TA 五卡普查成臂 13：star/dtb 死於頻帶、cap→15min 主場）——趨勢/突破族 gross 本身負（donch_N20 −30k bps whipsaw）、反轉族 gross 正但<成本（hammer +4.7k vs legs×7bp≈10.3k）=統計活/經濟死；空邊 8/8 全負；**observable 進場消滅定位缺口但不創造 edge**（與根因 A 不同層：非 obs 缺訊號而是規則無 net edge）；**Track B 0/36**——κ·B 尺度段內逆行約束（構造保證 n(1−2κ)>1 綁定容忍 6.3–21bp）把 300min 單調段全滅（密度 ≤0.75 段/fold、mask 0.88–0.99）=「移除傾角磨損」與「保留教材量」在此參數化不可兼得；帶內僅（短段×最寬κ）角落又死 K1' retention 0.34–0.43=L-S5-01 容錯=段長逐字複現；唯二存活=future_exit 教材臂（engulf/hammer_mfx，60min 深延遲轉負=教材價值集中事件後30min）；未來出場資訊價值 mfx−base gross Δ+12k~+43k bps（L-XO01 同構）；P-S6-1/5 皆反預測；方法學：普查零事件異常=廉價儀器 bug 攔截點（sr_breakout 前收參考） | [stage6_g0g1](./btcusdt_1min_mcts_oracle/reports/stage6_g0g1.md) |
| L-S6-02 | Stage 6 G2' MI 期望反轉+配對鑑別（10+3 臂方法學讀數，無 kill）：**MI 期望反轉族分裂**——nowcast 狀態族成立（donch_N20 mi_nat +0.347 超 oracle gate、Δ vs S5 對照 +0.32 4/4；zz +0.14）、事件錨定族反預測（K 線全族 MI_LB 深負：15min 幾何=1min v5 結構性 obs 缺口；donch_N55 825min 超特徵記憶同死）→「obs 函數標籤」可預測的充分條件=可由既有特徵集重建；**終局雙面圖：「找得到但不值錢（TA nowcast，MI 0.35 無 edge）vs 值錢但找不到（oracle demo MI≤0.065）」=根因 A 完整形狀；oracle-MI gate 裁決力限「標籤攜帶未來資訊」假說**（標籤=obs 確定函數時高 MI 量重建難度非資訊優勢）；配對鑑別 kept vs masked 四配置全可分（AUC 0.69-0.80）→教 0 有統計基礎（caveat：或載於 vol-regime）；方法學：circular-roll null 對長 run 標籤失鑑別力（超 null 恆真，量級比較才有意義）、capture 負/負=正比值禁經濟解讀、配對 probe 方向欄必由 base 標籤回收防洩漏 | [stage6_g2](./btcusdt_1min_mcts_oracle/reports/stage6_g2_mi.md) |
| L-S6B-01 | Stage 6b 混合臂（可觀測進場×κ潔淨度教0×L_min=9 構造容錯；144 臂 spec 27c660b）G0–G2 收口：存活 123/144（kill 全在密度 gate：demo d1W60 18 臂 >1200「太密」=κ×R 寬容忍下 S6「太疏」死因側翻轉；G1 全深度 ±j 零 kill）；**統計面四象限**——進場可定位（donch/zz 8/8 hit 超 null 4/4、3–10×）但教材標籤不可重建（mi_nat≈0，base 0.347 被未來驗證分派稀釋歸零=「找得到觸發≠找得到標籤」）且**好/壞觸發於進場點不可分（12/14 臂 AUC 0.50–0.59）——κ×R 尺度自由比率拿掉 vol-regime 捷徑後 G2' 可分性（0.69–0.80）消失=「教 0 統計基礎」載體確認為 vol-regime 非壞觸發預知，G3 通道 B 可學性前提不成立**；經濟基準 ATR 閘可執行變體 18/18 負且閘不 binding；正資產=通道 A 離線量尺（donch/zz he 36/36 臂提前側 r_m4>1，1.06–1.38=觸發滯後於機會）；方法學：wall-clock 雙報必配決策格容錯（d1 wc60m 全轉負=L-S5-01 三度複現）、TSV verdict 欄 "null" 字串 pandas 須 keep_default_na=False；P-S6b-5 雙臂對照完全反向（預測假設「可分性=觸發可重建性」錯誤） | [g0g1](./btcusdt_1min_mcts_oracle/reports/stage6b_g0g1.md) · [g2](./btcusdt_1min_mcts_oracle/reports/stage6b_g2_mi.md) |
| L-S6B-02 | Stage 6b G3 四臂 PPO+BC 裁決（假設載體制最小集；addendum f427a68）：0/300 econ gate＋train 段全負（L-S2-04 (c) 四度）；統一機制=虧損∝活躍度（net-flat corr 0.93–0.98），BC 退火/弱錨相位非有效座標（字面 2/2 分裂）；通道 A r_m4>1 紙上量尺零兌現（oracle-實得落差家族）；通道 B=全量棄權非選擇性否決（engulf final 0 trades）；demo 密度 1898 破產（EARLY_STOP 72/75）=L-S5-03 密度單調三度復現；方法學：agreement 儀器對 flat 0.98+ 稀教材無鑑別力（克隆率不可判）、active-0 教 0 成功內容=教會棄權；G3 注入軸關閉、6b 收口=「教什麼會什麼，除了賺錢」 | [stage6b_g3](./btcusdt_1min_mcts_oracle/reports/stage6b_g3.md) |
| L-AA01 | PPO action-advantage readiness Phase 0 NoGo:以 PPO 同語義(target position {-1,0,+1}+inventory 四欄+成本後 A_H(a;p)+LCB 容量規則)重測 v5 觀測集可學性,H-D/H-S 雙敗——zero-fit 方向對齊真實(冠軍規則 gross +1.29 bps>null p95 0.85)但 maker2 已 −0.05;HGB probe D pooled mean −0.22(G1a/b/c 全 FAIL)、四折全在 shift-null p95 內、且輸 inventory-only(+3.10);D+S 相對 D 折勝僅 2/4=state 無序列決策殘差;H240 續行臂符號混沌;**關鍵機制:inv_entry_dist(入場以來報酬)已內嵌均值回歸資訊,市場特徵在其上加不出增量**;統計層活/經濟層死再現(同 L-FF01/L-AS01 結構),oracle-實得 ~50× 落差重演 L-XO01;結論=改學習語義(action advantage vs 分類)不是繞過根因 A 的路,PPO 不開訓;方法學:p⊥r 下 zero-fit oracle-vs-null 恆假(G0 需 fixed-rule 版)、v5 RSI 存 /100 尺度規則必配 scale assert | [ppo_actionadv](./btcusdt_1min_ppo_actionadv/closure.md) |

---

## §D Campaign 時間線與資料夾地圖（一行一輪；細節見各 closure.md / archive）

| # | 資料夾 | 期間 | 一句話結論 |
|---|--------|------|-----------|
| 1 | `btcusdt_1min_PPO` | 04-15~19 | PPO 掃描；已被 #3 取代（combined regime） |
| 2 | `btcusdt_1min_PPO_Network` | 04-23 | Network 掃描；⚠ combined regime 已失效 |
| 3 | `btcusdt_1min_PPO_Network3` | 04-27~05-04 | ⭐ V1 線最新權威（PPO/Network 冠軍來源，T013 突破） |
| 4 | `btcusdt_1min_realtime_dataprocessor_v2` | 05-05~07 | ⚠ valid leak 已失效（L-D05） |
| 5 | `..._v2_fix_data` | 05-07~10 | 結案：結構性失敗（L-D05~D11）；T002=yaml 鎖定 baseline |
| 6 | `btcusdt_1min_tagV2_5_1_baseline` | 05-12~13 | 結案：確認 #5（L-V01~V04） |
| 7 | `btcusdt_1min_p0v2` | 05-14 | 診斷：$1995 slow-bleed=direction collapse（L-D12） |
| 8 | `btcusdt_1min_longShort` | 05-14~20 | 結案：reward 軸窮盡（L01~L18） |
| 9 | `btcusdt_1min_nocost` | 05-27~28 | 結案 STOP：CAGR≤0 ceiling 跨軸確診（L-NC01~09） |
| 10 | `btcusdt_1min_mcts_oracle` | 05-30~06-02 | 結案 NoGo：oracle/aux head/高 TF 全滅、雙 root cause（L-MO01~16） |
| 11 | `btcusdt_1min_obs_edge` | 06-02~03 | 結案 NoGo：頻域再表徵/版本×TF/免費外部模態（L-MO17/18/19） |
| 12 | `btcusdt_1min_prefilter_ic` | 06-03~05 | 結案 NoGo：因果 pre-filter 全 5 TF、零和重分配（L-MO20） |
| 13 | `btcusdt_1min_spot_oq34` | 06-02~03 | 結案 PASS gate：根因 A 確認、曝險軸永久封死（L-SPOT01） |
| 14 | `btcusdt_1min_kronos_forecast` | 06-02~03 | 結案 GateFail-PhaseB：foundation model 特徵救不了 RL（L-KR01） |
| 15 | `btcusdt_1min_mcts_v5_bigwindow` | 06-09 | 結案：單標的方向 NoGo；cross-sectional=新訊號（L-V5G01~06） |
| 16 | `btcusdt_1min_cross_asset` | 06-09~10 | 結案 effectively NoGo：真 alpha 但 maker 刀鋒（L-CA01~03） |
| 17 | `btcusdt_1hour_macro_xasset` | 06-11 | 結案 effectively NoGo：binding=樣本非訊號（L-MX01） |
| 18 | `crypto_universal` | 06-11 | 結案 G1–G3 PASS+OOS 不否證：saga 首個 OOS 淨正載體（見獨立區段） |
| 19 | `feature_diag/tw_universe_gate` | 07-04 | 結案：L1=非槓桿（L-UG01~04） |
| 20 | `feature_diag/tw_1min_l3session` | 07-04 | 結案：fill 順序=主漂移載體（L-L3S01） |
| 21 | `feature_diag/tw_1min_actsizing` | 07-04~06 | 結案 Saturate：sizing 軸 TW 執行域關閉（L-AS01） |
| 22 | `feature_diag/tw_regime_conditioning` | 07-06 | 結案 Converge：資料集軸全關（L-RC01） |
| 23 | `btcusdt_1min_gbdt_3class_v5` | 07-15 | 結案 0/5 NoGo+K1：表徵軸監督端關閉（L-3C03/04） |
| 24 | `btcusdt_1min_gbdt_3class_w1v5` | 07-16 | 結案 0/5 NoGo+K1：不平衡軸終局（L-3C05） |
| 25 | `btcusdt_1min_gbdt_actionlabel` | 07-16 | 結案 0/16 NoGo：動作型標籤軸關閉（L-AL01/02） |
| 26 | `btcusdt_1min_gbdt_tte` | 07-16 | 結案 NoGo K2：出場時點軸關閉（L-TT01/02） |
| 27 | `btcusdt_1min_gbdt_tte_reg` | 07-17 | 結案 NoGo K2b：重開否證性 probe 維持關閉（L-TT03） |
| 28 | `btcusdt_1min_gbdt_hgbparam` | 07-18 | 結案 NoGo K-OF：容量軸關閉、錨不換（L-HP01） |
| 29 | `btcusdt_1min_gbdt_hgbparam_v5` | 07-18 | 結案 NoGo：超參數×v5 交互 null、v5 雙重終局（L-HP02） |
| 30 | `btcusdt_1min_gbdt_topq` | 07-20 | 結案 Record+NoGo：R-TQ01 立案+選擇判準軸關閉（L-TQ01） |
| 31 | `btcusdt_1min_gbdt_execdom` | 07-21 | 結案雙記錄件：選點軸（train-tail 面）關閉+bracket 未決（L-XD01/R-XD01） |
| 32 | `btcusdt_1min_gbdt_tau_heldout` | 07-21 | 結案 Record：R-TH01 持出段選點可部署、saga 首次選點 gate 過 |
| 33 | `btcusdt_1min_exit_oracle` | 07-21 | 結案 NoGo：出場軸紙上死、RL 第三度 NoGo 零算力（L-XO01） |
| 34 | `btcusdt_1min_gbdt_extremum` | 07-23 | 結案 Record：R-XT01 極值事件進場軸 test 過→ortho 重定位方向操作點；R-DC01 立案；肥左尾警訊（L-XT01） |
| 35 | `btcusdt_1min_l2_exec` | 07-23 | 兩輪 Record：R-L201 執行面全解；r2 P1r2 PASS（maker-chain 4/4）；E2=R-DC01 med+mean 雙正 |
| 36 | `btcusdt_1min_tailmgmt` | 07-23 | 結案 NoGo：L-TM01 肥左尾=方向錯誤固有，vol 座標進場層兩桿全死 |
| 37 | `btcusdt_1min_portfolio_div` | 07-24 | 結案 GREY：L-PD01 組合層分散軸關閉——方向單因子+timing 殘差；共尾 3/3 超獨立 null；分散增益薄不及最佳單載體 |
| 38 | `btcusdt_1min_label_redesign` | 07-27 | 結案 NoGo：L-LR01 標籤軸關閉——TB/CUSUM/uniq/hyst 冠軍 heldout +19.17 test 容量崩；型態(a) 29–38% 為真但不可分離；監督鏈四面圍死 |
| 39 | `btcusdt_1min_tau_calib` | 07-27 | 結案 NoGo：L-TC01 選點層關閉——校準門檻 test 面全維度優於 per-fold τ* 但 clu tk10 med₄ −1.48 敗壓力臂；監督鏈五面圍死，R-DC01 唯一存活 |
| 40 | `btcusdt_1min_calib_tape` | 07-27 | 結案 Record：R-CT01 部署首選換位——calib_pi0.5107 tape 單讀 G1+G2 過（chain med₄ +8.324/+5.385 雙勝 R-DC01、容量 2×）；f1 mean 仍負，R-DC01 保留唯一雙正/備援 |
| 41 | `btcusdt_1min_modality_gate` | 07-28 | 結案 NoGo：L-MG01 觀測模態軸（免費域）關閉——OI/aggTrades 逐筆/DXY 三模態 ΔMI_excess 全 <0.005（噪音級）；OQ-26=否；免費新訊號路徑窮盡 |
| 42 | `btcusdt_1min_frozen_test` | 07-29 | 終局讀取:L-FT01 frozen test 雙重記名消費——R-CT01/R-DC01 真 OOS 靜態 ≈打平/負、重訓不可修(edge 死亡);高信心單調性反轉簽名;「不加冕」紀律被背書 |
| 43 | `btcusdt_1min_imbalance_icmi` | 07-29 | 方法學結案:L-IMB01 估計層 imbalance 偏差機制真實但 v3-94 排名免疫;真偏誤=h1 pooled IC 次成本高估;oracle gate 51/24/24 重算不翻案;IC/MI 計算方法定調(雙報+matched null+AUC) |
| 44 | `btcusdt_1min_ppo_actionadv` | 07-30 | L-AA01 PPO action-advantage readiness Phase 0 NoGo:H-D/H-S 雙敗,D 輸 inventory-only 且全在 null 內;語義換裝不改根因 A,PPO env campaign 不開 |
| 45 | `tw_stock_xsec_daily` | 08-31~09-07 | 結案 NoGo：L-TWX01~09 台股日頻橫斷面 selector——訊號真（AUC .68/hit 2.6×）但 58.5 bps + 續抱 24h 曝險 + fold-2 regime 使無組態同時過 null/Q1/0050 24h；Study A′（1,189 檔）量出 universe 偏誤方向；曝險層/抗過擬合/混合池/xboard100 全無效；4 TEST 面已花，只剩前向 |
| 46 | `tw_stock_strong_move` | 09-08~09-09 | 結案 Converge（有條件）：L-TSM01~16 台股日線 H=20 動能尾部——G0 證 H=1 成本牆可靠拉長持有期攤掉、G1 雙載體 PASS（mom20 +34.4/Q1 +30.4、4/4 過雙 null、相對 0050 3/4）；G2 ML（precision 過 econ 不過）/ G2.5 棄權（24/24 反向）/ 盤中當沖普查（0/12、日內腿 −24.3 bps 且指標單調反向）三軸全關；**frozen 已花**（+117.2%/yr 過 null 但輸自己的 roll null、同期 0050 +51.8）→ 載體存活但 alpha 歸因未重現；交付 = 零參數 mom20 k=10 H=20 sticky |
| 47 | `tw_stock_board_pool` | 09-09~09-10 | 結案 NoGo：L-BP01~06 榜單當池 + 籌碼維度——recon 八個交易所實榜池無一贏 aprime（+34.4/對 null +24.2），最好的聯集 +28.8/+9.6，漲幅榜可執行率僅 0.399；新建 `chips.daily`（TWSE T86 + TPEx，3.48M 列/1,865 天/對帳 0 不符/池覆蓋 0.9950）G0 全過，但 G1 四臂預註冊 P-BP-01/04 失敗、02/03 成立——外資 +10.0 ≈ 隨機 null +10.2、投信 +1.3、籌碼×動能 +16.6 反而砍掉載體一半；死因=訊號 100% 落在 close→open 跳空（IC +0.105）而起點買不到；**未消耗任何乾淨面** |
| 48 | `tw_stock_daytrading_operator` | 09-10~09-11 | **量測完成、待前向**（L-OP01~07）：第一輪情報化——pilot 3 部 + y0000 10 部、字幕優先管線、y0000 四門檻 3/4（chunk 不變性 0.156 敗，T1 閘門）→ 不放量；帳本 35 條（未測 9 → H-OP-01/02/03、P-OP-01）。第二輪空方執行層量測（design 凍結 kill）——現沖鎖死費率有公開歷史（BFIF8U/TPEx，132k 筆、298 bps/日）；P-OP-01 鎖死率 **18.3%**（逐年 7–34%）、尾部 +600 bps、break-even 7.1% → 路線 A DEV −67 / 2025–26 −80、八年全負 **KILL**；路線 B 58.5 零滑價 +27.9/帶滑價 0/12；H-OP-02 breakdown 兩路線皆負且比隨機分鐘差 49 bps；H-OP-03 五箱全負 R29 死。順帶發現 `tw_daily.bars` 是還原價（L-OP07，`locked_at_1300` 跨軌 → aprime 池早年多剔 4–6%）。**空方兩條路線皆不可宣稱**；停放 T1 修法、43 部 ASR、chips.daily cron |
| 49 | `tw_stock_tristate` | 09-15~09-17 | **結案 NoGo（歷史面）**（L-TRI01~09）：handbook 205 部 → 帳本 94 條 → design 凍結三態決策 + 四個預註冊臂 + 11 條幅度預測。Phase 0 D1–D4 四組資料層全部落地（flags / daytrade / margin / theme，2018-11 起 + cron）；M0 時段剖面證多方日內腿九個 30 分子窗**全負**（最差 12:00–12:30，不是早盤）。**A1–A4 全死**：A1 四池臂在 58.5/38.0 兩檔皆未過 kill、狀態 S 不含選擇資訊（= L-TWX01 重述）；A2 十條線 net@43.5 全 ≤ 0（−44 ~ −64），「規則 − 續抱」+10~+20 過出場分鐘 null 但**同曝險 null 下 8/8 為負** → 紀律 = 縮短曝險；A3 三層（日層反向 11/11、路徑層無日內自相關、名字層唯一資訊 = 既有振幅池條件）；A4 `p_lock | A 轉觸發` 10.7%/11.1% > 7.1% → HB-08-11 已否證。預測記分 4 命中 / 3 部分 / 2 未測 / P-TS-09 混合。**未消耗任何乾淨面**；前向 F 未啟動；open thread = gainer-1300 跨軌重讀（L-TRI03） |
| 50 | `tw_stock_microstructure` | 09-17 | **本輪結案**（L-MIC01~03）：W001 個股期清點 GateFail（N/day 6.3–17.5、8/8 年 < 20、漂移愈負愈沒期貨；`futures.*` 三表 + cron 23:20）；W003 制度事件表 11 條只設計（E05 處置分盤 = L-TRI01 機制檢定最優先）；W002 Layer 1 地圖 267 格 / strong_test 107、鏡像結構；W004 監督式上界——日內腿 GateFail（比隨機更差、買最高波動）、隔夜腿可學但 = L-TWX01 同格子。**未消耗任何乾淨面**；open threads = W3 事件執行（E05 / E11 / E08 / E09）、隔夜 selector 38.0 檔前向 |

> 未列入時間線的同 config 子專案（皆有 closure）：`gbdt_wf`（saga 第一輪，L-GW01）、
> `crypto_1min_gbdt_wf_pool`（pooled 軸，L-GP01）、`gbdt_3class`（3-class 基輪，L-3C01/02）、
> `entpen`（L-EP01）、`residual_vol_ic`、`fomc_macro`、`combined_v2(_norsi)`、`kronos_embed`（L-KEMB-03）。

---

## 待解 / 開放問題

| 問題 | 說明 |
|------|------|
| Network arch 矛盾 | #2 找到 `hidden=256/ff=1024/dropout=0.1`（combined regime）vs #3 `128/256/0.2`（risk_adjusted regime）；**`hidden_dim` 在當前 reward regime 從未重搜**（A-2 低信心，合理探索方向） |
| only_on_close 分歧 | yaml 鎖 true（long-only 線）；longShort 線 false+scale 0.05 曾打破停滯；long-only 重測 false 待評估 |
| Trial 008 未評 test | tagV2_5_1 Trial 008 best model 尚未在 test split 評估 |
| memory 時效 | `project_network3_regression.md` 只描述 Network3 Phase 1，不反映 campaign 終態 |

---
---

# ═══════════ crypto_universal（4H universe9，離線規則線）═══════════

> Campaign：`autoresearch/crypto_universal/`（2026-06-11 結案）｜無 RL config——載體是離線規則。
> 資料：`Datas/universal/{SYM}_{1hour,4hour,1day}.npy`（SQL 迄 2026-06-11；`tools/universal_probe/resample_ohlcv.py` 重建）。

## §A 冠軍載體（凍結，OOS 已耗用）

| 項 | 值 | 來源 |
|---|---|---|
| 載體 | rule TSMOM：4H、`sign(r_168h)`、rebalance 24h | G1/G2（uni_002/004） |
| overlay | per-symbol vol-sizing：`pos=sign×clip(σ*_s/σ_t,0.25,1.5)`，σ*_s=dev 中位 EWMA(span180) σ | A4（uni_006） |
| universe | 等權 9（BTC/ETH/BNB/ADA/XRP/TRX/DOGE/SOL/AVAX；TRX 降權候選） | G3/OOS |
| 成本前提 | maker 2bps per-side；breakeven OOS 9.5bps（taker 仍正） | uni_007 |
| **OOS 18mo（2024-12→2026-06，一次性已耗用）** | net@maker +12.6%/yr、Sharpe 0.219、6/9 標的正 | uni_007 |

## §B 飽和/已決軸

| 軸 | 結論 | 來源 |
|---|---|---|
| GBDT on OHLC-衍生特徵（4H 跨標的） | 無增量（未脫 24-offset pooled null） | uni_004（L-UNI-02） |
| 快速 lookback L=72h | 2025–26 結構性失效；L≥168h 健在 | uni_003（L-UNI-03） |
| 閾值特化（global/per-symbol τ） | 無增量 / 過擬合彩票 | uni_006（L-UNI-04） |
| L=24h（短反轉區） | G1 唯一系統性失敗區 | uni_002 |

## §C Lessons（一行一 ID；長文見 [closure](./crypto_universal/closure.md)）

| ID | 一句話結論 | 來源 |
|----|-----------|------|
| L-UNI-01 | 頻率/成本 regime=saga 首個破牆軸（1min breakeven 2.5bps → 4H/1D 60–90bps） | uni_002/003 |
| L-UNI-02 | universality 載體=零參數規則；ML 同特徵無增量（composite ceiling 複現） | uni_004 |
| L-UNI-03 | momentum 衰減有 lookback 結構（快死慢活），敘事必按 lookback 分層 | uni_003 |
| L-UNI-04 | 特化僅 vol-targeting sizing 有效（前提=載體有 edge，與 L-SPOT01 不衝突） | uni_006 |
| L-UNI-05 | （流程）封存 npy 必須放 `Datas/` 之外；重建後必驗 shape/末日 | uni_003 |
| L-UNI-06 | （方法）null 裁決必須 pooled 口徑+≥20 offsets；per-fold null 噪音會誤導 | uni_004 |

## §D Open threads

live/paper 監測冠軍載體 → 擴 universe → 慢速第二載體（L≥720h）→ TRX 降權 → point-in-time universe。
**Phase B RL 不建議**（OOS Sharpe 0.22 + L-KRONOS-11）。

---
---

# ═══════════ cross_asset_alloc（34 標的日線配置，離線 supervised 線）═══════════

> Campaign：`autoresearch/cross_asset_alloc/`（2026-06-17 結案）｜無 RL config——載體離線 supervised tilt。
> 資料：`Datas/universal/{SYM}_1day.npy`（25 美股+9 crypto）。承 cross_asset_equity（固定等權近上界）。
> **問題**：模型能否贏 equal-weight 的「配置」？（方向維持零參數 TSMOM 規則，模型只決定配置）

## §A 冠軍配方（frozen-GO，OOS 已耗用 test≥2024-01）

**Path B 組合權重 supervised tilt**：GBDT 預測方向化 fwd_radj → `w_i ∝ softmax(z_i/τ=1.5)`（z=候選集分數 z-score），
**方向固定 = TSMOM 規則**（equity long_only/crypto long_short），walk-forward 長窗 W≥48 rebalance（≥2.6y）。
frozen test：tilt Sharpe **+0.645 vs equal +0.517（Δ+0.129）**、+24.2%/yr、fold 勝率 71%、**dev Δ≈test Δ 零退化**。
**saga 首個 OOS-confirmed 配置 edge**。modest（+4.3%/yr）+ supervised-specific → live-forward 監測，不投 RL。

## §B 飽和/已決軸

- 選股（Path A k=1）/ 方向預測（B2 開放方向）：**NoGo 封死**（模型輸規則；selection valid IC 天花板 ~0.05）。
- RL（PPO/policy gradient）：NoGo，RL≤supervised（edge 在 predict→tilt）。
- 特徵豐富化（V3 109=RL obs）：飽和，只增過擬合不破 valid IC 天花板。
- input 時序表徵（snapshot vs 序列窗）：三證封死（L-CAA09）→ snapshot 充分。
- vol-parity 配置：劣於 equal-weight。過度集中 tilt（τ<0.75）：退化成 Path A 即崩。

## §C Lessons（一行一 ID；長文見 [closure](./cross_asset_alloc/closure.md)）

| ID | 一句話結論 | 來源 |
|---|---|---|
| L-CAA01 | 跨資產 TSMOM 池 inverse-vol 反輸 equal-weight；配置真實門檻=equal-weight | cae_alloc_000 |
| L-CAA02 | 模型贏 equal-weight 唯一方式=分散保留下的軟權重 tilt（固定方向）；選股/方向軸皆輸規則 | cae_alloc 全 |
| L-CAA03 | V3 109 特徵重測：更過擬合但 valid IC 不升；OHLCV 衍生 valid IC 天花板 ~0.05 | cae_alloc_002 |
| L-CAA04 | selection 天花板 model-and-paradigm agnostic（GBDT/policy gradient 同 ~0.05）；牆=訊號性質 | cae_alloc_004 |
| L-CAA05 | （infra）MultiTargetEnv 訓練路徑從未端到端驗證；離線 RL proxy=高投報替代 | cae_alloc_003/004 |
| L-CAA06 | （方法）「無訊號 vs 分布偏移 vs 關係漂移」三聯診斷（domain-AUC+PSI+per-feature IC 變號）；本案=concept drift | cae_alloc_005 |
| L-CAA07 | （方法）時序 covariate shift 內生、IC 與 AUC 解耦；regime-conditional 訊號須長窗（≥3y 跨 regime）；綁定約束=regime cycle 數 | cae_alloc_006 |
| L-CAA08 | frozen GO=贏 benchmark 非贏大盤（多頭 buy-and-hold Sharpe 0.83>0.65）；配置加冕必附 buy-and-hold 對照分 alpha/beta | cae_alloc_014 |
| L-CAA09 | 顯式時序窗只增過擬合不加 edge（雙路徑+frozen 三證）；GBDT snapshot ≡ 序列輸入；序列 RL 先驗無增量 | cae_alloc_015/016 |

## §D Open threads

frozen 7 folds 小樣本+test 期無熊市→熊市行為未測；成本壓測/vol-parity 對照未跑；
live-forward 監測 2-sleeve+tilt book；第三 sleeve（商品/FX/債）/ point-in-time universe。

---
---

# ═══════════ tw_stock / tw_stock_swing / tw_stock_daytrading ═══════════

> RL config 層（`configs/tw_stock*.yaml`）尚無 autoresearch campaign。台股**離線**研究（非 RL）已有五個 campaign
> （`tw_stock_xsec_daily` / `tw_stock_strong_move` / `tw_stock_board_pool` / `tw_stock_daytrading_operator` / `tw_stock_tristate`），
> 其飽和軸、Lesson 與時間線暫掛在上方 `btcusdt_1min` 區段的 §B（TW 各列）、§C-5（L-TWX / L-TSM / L-BP / L-OP）、§D（#45–#49）。
> 首次對 RL config 啟動 campaign 時，於此新增對應區段（§A 冠軍參數 / §B 飽和軸 / §C Lesson / §D 時間線）並把 TW 條目搬入，格式同上。
> 不同 config 資料特性不同，Lesson **不互通**。
