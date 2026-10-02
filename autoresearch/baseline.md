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
- **價格內表徵層對日線 crypto 方向類標籤收口（用戶裁決 2026-09-05）**：from-scratch 序列（L-CAA09/gate_001）、跨標的 token attention（L-XDA01）、自監督預訓練 masked/contrastive/return-aux（L-SSL01）三路皆無增量且正控制全過＝觀測無訊號；此後**不再以表徵軸攻方向類標籤**。
- **紅線（用戶裁決 2026-09-05）：凍結表徵探針禁用「方向回歸」作預訓練 / auxiliary 目標**——L-SSL01 S3 於 r5 −0.14 / pool5 −0.20 深負，方向型目標把偽方向硬編進嵌入、讀出時自信地錯；預訓練目標限重建 / 對比 / 非方向（vol、狀態）標籤，且凍結探針必配植入結構可學性控制（P3）。
- **下一口井順序（用戶裁決 2026-09-05）**：(a) vol 狀態 label（可零成本重用 ssl encoder 快取接非方向標籤）→ (b) 棄權 meta-label 一般化 → (c) path-signature → (d) 多尺度一致。
  **全部測畢（2026-09-07）**：(a) L-WG7-01、(b) L-WG8-01 / L-WG9-01、(c) L-WG10-01、(d) L-WG11-01 皆 GateFail；W1 家族載體變體飽和、W1 段級第二模型三目標收口、價格內編碼軸對方向類與關係型標籤收口 → **價格內（OHLCV + funding）模態於 crypto 4h/日線已窮盡**；前進 = 新 observation 模態（先過離線 oracle-MI gate）或 live-forward 累積 OOS 讀數（W1v2 + 三項 shadow：FOMC 棄權 / keep vs no-keep / band336）。**時鐘軸亦收口（well_clock1，2026-09-08，L-WC1-01）**：1-min 反應速度對 W1 零價值、稀有事件不可辨識（Q_A 過 Go 為 onset 選擇機械效應）、事件驅動時鐘 ≤ null → 1-min 於方向層收口，快時鐘只留執行 / 日曆棄權 / 風控。**免費價格外模態 gate 亦收口（well_gen12，2026-09-08，L-WG12-01）**：DVOL / COT / 穩定幣 / 鏈上 / Vision 簿深五模態於 W1 段級 y_net / cs24 12 格 0 格 ≥ +0.005、慢頻 market-level 模態為負邊際 regime 代理（噪音錨 ≈ 0）、強平 snapshot 不可得 → 免費模態域於 1MIN（L-MG01）與 4h 段級兩尺度皆關閉；前進 = live-forward 累積或付費事件級模態（採購在用戶）。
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
| **價格內表徵層 × 日線方向類標籤**（from-scratch / 跨標的 attention / 自監督預訓練） | 三路凍結探針全 null、正控制全過＝觀測無訊號；表徵軸對方向類標籤關閉（L-XDA01 + L-SSL01） | [xasset](./xasset_daily_attention/closure.md) · [ssl](./ssl_pretrain_probe/closure.md) |
| **排程事件旗標 × 方向 / vol 狀態預測**（FOMC / CPI / NFP / Fed 演講 / 月結算，PIT 日曆） | 三輪（L-FOMC 1min RL、event_news 記錄件、well_gen7 A+ 臂與分層）皆無預測力，旗標入 HGB 只稀釋；唯一事實 = FOMC D−1..D0 為 W1 劣勢窗（regime 掛鉤）；**用戶裁決 09-07 收口**，不再開探針 | [wg7](./well_gen7/closure.md) · [record](./event_news_probe/record.md) |
| **二階 vol 狀態 label × W1 sizing / 棄權**（vs5 相對 vol 三分位、rev24/72 訊號翻轉） | 統計過 Go（A 臂）但 sizing f(P_high) 與模型棄權於 W1 皆 ≤ shuffled null；旗標 / S1 嵌入零邊際；唯一過 gate = 零模型 FOMC D−1..D0 日曆棄權（記錄件複現、升息循環掛鉤）（L-WG7-01） | [wg7](./well_gen7/closure.md) |
| **棄權 meta-label × W1 段級**（y_net 段 maker+funding 淨損益符號 / y_mag 三分位；K0 wg2 五特徵 / K1 +日線 / K2 +wg7 二階量；校準切片 τ + shuffled-keep null） | y_net 三臂全 ≤ null（段損益符號不可學）；y_mag 棄 loss 類於 W1v2 過 gate 但於 **W1v2_full 全 ≤ null** = 重做 wg2 keep；MSP top 1% 為最好段（無 R-CT01 式過度自信）；副產物：wg2 keep dev 邊際對折界 / 正則化 / seed 脆弱（L-WG8-01） | [wg8](./well_gen8/closure.md) |
| **first-passage / MAE 路徑 label × W1 段級棄權與 sizing**（sl_hit = 24h 內首觸 −1.5σ_d、4h High/Low；A 日線 vs A-path 4h 路徑；機械止損對照；基準 W1v2_full） | 統計可預測（Apath AUC 0.64、路徑家族三折 > A）但 P 頂十分位 = 損益最高段（+44～+49 bps）→ 棄權 / sizing 21/21 ≤ null、機械止損零增量、歸因線 0.18；W1 段級第二模型三種目標（vol 狀態 / 損益符號 / 不利偏移）全收口（L-WG9-01） | [wg9](./well_gen9/closure.md) |
| **path/log-signature 編碼 × 4h 橫斷面 / lead-lag 標籤**（S0 summary vs SIG level-3 vs SIG+S0；cs24 / ll24 / csrank24 / dir24 參照） | 主 label cs24 三臂全 ≤ null（0/3）、ll24 / dir24 全負（signature 高維更負）、csrank24 只有 +0.003 橫斷面動量延續且 SIG 零邊際；植入 Lévy-area 結構 SIG +0.225 ≫ S0 +0.060 = 編碼有力、觀測無訊號；價格內編碼軸對關係型標籤亦收口（L-WG10-01） | [wg10](./well_gen10/closure.md) |
| **多 horizon 符號投票 × W1**（H={72,168,336,720,1440}h；vote / ≥4 / unanimity / band / slow / ex-72 / stacked 取代 agree720，三載體） | 主臂 vote @W1v2_full Δ −0.003；unanimity +0.45 但曝險 0.27（容量換 Sharpe）；唯一過 gate 的 band(336∧720) +0.267 在鄰域 240 / 480 / 960h 全敗 = 孤立峰（選擇效應）→ agree720 已吸收多尺度一致的可變現部分（L-WG11-01）；北極星生成清單 (a)–(d) 全測畢 | [wg11](./well_gen11/closure.md) |
| **時鐘軸 × W1 / 1-min OHLC**（分鐘級相位 ±240 min、純執行延遲、事件驅動決策時鐘 vol / 成交額 / CUSUM vs 4h；onset-conditional 稀有事件方向 / 可辨識 MI） | P1 相位曲線平坦（Δ 在 CI 內、極差 < shuffled-sign 帶、翻倉延遲斜率 −0.006 bps/h）；P2 Q_B 去 vol +0.003、lead ≥ 15 全 null、Q_A 過 Go = onset 選擇機械效應；P3 事件時鐘 ≤ 更新過程 null、epoch 單位反破壞 W1 → 1-min 於方向層收口（L-WC1-01） | [wc1](./well_clock1/closure.md) |
| **免費價格外 observation 模態 × W1 段級 label**（C1 Deribit DVOL / C2 CFTC COT / C3 DefiLlama 穩定幣 / C4 blockchain.info 鏈上 / C5 Binance Vision bookDepth；K1 基線、y_net / cs24 主、vs5 報讀；同構平移 null） | 主 label 12 格 Δ 中位 −0.055 ～ +0.002、0/12 過報讀；C2 / C3 / C4 深負 −0.02 ～ −0.08 vs 噪音錨 ≈ 0 = 慢頻 regime 代理 OOS 錯配；DVOL vs5 單折 +0.017 不穩；liquidationSnapshot 不可得；植入全解 → 免費模態域兩尺度關閉（L-WG12-01） | [wg12](./well_gen12/closure.md) |
| **時段軸 × {執行成本, 極值時刻/幅度, W1 換倉相位}**（Vision bookDepth 小時化 ±1/2/5 % 累積名目 → W1 六相位 turnover 加權 bps；BTC 1-min 24 h 窗 MFE/MAE 出現時刻與幅度；offset 0–5 六個平行宇宙；全部 UTC + NY 雙報 + DST 天然實驗 + 季節匹配 placebo） | P1 六相位成本跨度 0.2552 bps < 環狀平移 null p50 0.2845（p95 0.4677）、日內簿深振幅僅 1.06×、逐幣衝擊差 73× ≫ 跨小時差；P3 極值時刻峰谷 2.30× 過 null 但 71 % 是 vol 時鐘、幅度 S 臂 mi −0.019 ≤ 自身 null（AUC 0.526、植入 0.741）；P4 六相位極差 0.240 < shuffled-sign p95 0.711 → 時段軸三尺度全關（L-WS1-01） | [ws1](./well_session1/closure.md) |
| **容量座標 × {流動性加權配置, 簿深條件化 universe}**（W1 overlay+agree × U9；AUM 0.1–100 M；EW / LW(DV^α) / CAP(clip ≤ q % N1) ＋ **CAPflat liquidity-blind 對照**；衝擊 = ws1 分段線性簿深；ΔSharpe 硬拆 alpha mix + cost；size-matched random null 200 抽） | 前緣確實外推 ~12×（EW 美元損益於 AUM ≈ 10 M 見頂 +2.58 $M/yr、100 M −479；CAP q20 於 100 M 仍升 +45.5）**但 CAPflat 給 +46.8 ＝ 逐幣簿深資訊邊際 ≈ 0**；LW Δ(alpha mix) −0.306/−0.446 落在 null 帶內（機制=集中度 top-2 0.222→0.747）；S2 剔除疊在 clip 上限之上 9/9 格為負 → 容量座標於 W1 × U9 收口（L-WC1X-01） | [wc1x](./well_cap1/closure.md) |
| **W1 之上的段內固定規則衛星 × kline_freq**（PB 回檔加/減碼、BO 突破加/減碼 × 1min–4h × k×ATR{0.5,1,2}；替身重跑 null；一般用戶 maker 2 / taker 7 bps） | 84 cells 經濟 gate 0/84；1/5min 24 格 net 全負；加碼臂 timing excess 21/21 負（回檔→續跌，W1 方向條件性）、BO+ 2–4h 淨正純漂移；減碼臂統計活 / 經濟死 → 衛星軸關閉（L-WSAT1-01） | [wsat1](./well_sat1/closure.md) |
| **funding 作方向 / W1 擁擠閘（無對沖）**（A1 pos=−sign(f̄_k−1bp) k∈{1,3,9,21}、A1x 極端分位、A2 W1×擁擠 ×0.5/×0；funding-shift null） | 0/16：funding 符號 ≈ 168h 動量符號，做空正費率=逆勢（k≥9 價格腿 −36～−38%/yr 吃光 +12% funding）；A2 ΔSharpe ≤ null；IC pooled ≈ 0 → 關閉（L-CR1-01） | [wcr1](./well_carry1/closure.md) |
| **時段方向漂移 × 可交易性 + Coinbase premium 方向特徵**（UTC 四時段 / NY 時鐘 / 週間週末；旋轉時鐘 + vol 時鐘 null；E1 只持 US 時段、E2 W1×US；premium 1h/4h/24h/W1 段級 IC，shift null） | S1 0/2（US 漂移 CI 含 0、LATE 20–24 UTC 最高、NY 版差落 null）、S2 0/6（每日兩腿 maker 4 bps 殺死時段策略）、S3 0/13（prem→r1h IC +0.023 五年同號但 < 0.03）→ 時段軸四尺度關閉（L-SD1-01） | [sd1](./session_drift1/closure.md) |
| **價格內規則庫 × 4h / 1D / 1W 作為 W1 之外的獨立來源**（20 臂：zz / TSMOM / TSMOM 多頭 / Donchian / sr / 雙頂底 / K 線四族 / 1-bar 反轉 / Bollinger × U9；倉位 shift null 400、家族層 α、W1 獨立 gate = corr < 0.5 ∧ 最差 5% 日共現 < 2×、孤立峰規則） | econ 21/60（趨勢 / 突破於 4h–1D 活，Sharpe 0.9–2.2）但 4h/1D 全數與 W1 同載體（corr 0.29–0.76、尾部共現 3.5–11×）、反轉 0/18、1W 兩格孤立峰 → 立案 0/60（L-RL1-01） | [rl1](./rulelib_htf1/closure.md) |
| **regime × 橫斷面排名（「上漲做多最強幣、下跌做空最弱幣」）× 4h / 1D**（臂 A 文章規則 / B 純橫斷面市場中性 / C regime-only / D 對 C 的 β 中性腿 × L_reg{168,720}h × L_cs{168,336,720}h × k{2,3}；indep gate 從嚴 corr(W1) < 0.3 ∧ 最差 5% 日共現 < 2×） | econ 21/64、立案 0/64：corr(A,C) 0.81–0.90 → 文章規則八成是 regime 腿（W1 載體、共現 5.7–11.2×），corr(D,B) 0.81–0.93 → 殘差就是純橫斷面；B 市場中性成本殺不死（taker 1.37–1.53）但共現 2.6–5.5× 冗餘；唯一過 gate 格為門檻噪音（L-RL1-04） | [rl1](./rulelib_htf1/closure.md) |
| **成交量作為輸入 / 調變 × 趨勢載體 × 4h / 1D**（VOL_KERNEL：obv_slope / mfi_50 / cmf / vwap_dist / vw_mom × {168,336,720}h + 常規 bar 參數；VOL_MOD：tsmom(168h) 的 volume-z gate hi/lo 與 volume-z sizing；純價格 REF） | econ 10/32、indep 0/32（corr 0.3 與 0.5 兩口徑）、立案 0/34：成交量核隨 L 單調變好 = P3 高原另一寫法，共現 5.9–13.2× 全冗餘；預測外的高成交量條件性（Δ gross +0.73 兩 TF、非 vol 代理）不可變現且不過家族修正 → open thread（L-RL1-05） | [rl1](./rulelib_htf1/closure.md) |
| **成交量狀態作為趨勢載體的條件變數 / 加權 × 4h / 1D**（5 載體 = 矩形核 tsmom 168/336/720h + EMA 差核 macd→168h + 遲滯核 donch20；條件分半 volume_z 對 |1-bar 報酬| z / 已實現波動 z / 落後 30 bar placebo；always-in 加權 lin03 / lin05 / bin；遮罩 shift null 與權重 shift null 各 400 抽） | Δ>0 10/10、中位數 +0.846 但 p<0.005 僅 2/10（未達預註冊 ≥4/10）；機制 = 賠率不對稱（命中率 +0.23pp）；加權 2/30 過 α_H 但 Δtaker 全負、1D 全 null → 立案 0/70（L-RL1-06） | [rl1](./rulelib_htf1/closure.md) |
| **S6 15min 規則臂 × maker 執行模型**（訊號收盤價掛限價、1-min 穿越判定成交 2 bps、τ∈{15,60} 未成交市價退路 / 進場取消） | 0/20：成交率 87–91% 但逆選擇 K 線 −4 bps、趨勢 −7～−8 bps → 有效成本 7–10 bps ≈ taker，十臂 Sharpe 在 ±0.2 內不動；L-S6-01 於 maker 座標維持、費率等級重開條件用盡（L-S6M-01） | [s6m](./s6_maker1/closure.md) |
| **W1 段級 × 1-min 殘差觀測 C6**（決策時刻 rv_1h/24h、rv_30m/24h、方向化 1h/4h 動量、範圍/vol、OFI 代理、量爆、跳躍數；wg12 骨架、label-roll + 同構平移 null、N0 噪音錨、植入控制） | y_net Δ −0.006 / cs24 −0.002 / vs5 −0.010（folds_pass 0/9），三 label 皆低於六欄高斯噪音錨；控制過 → 配置層關閉（L-W1R1-01） | [w1r1](./w1_resid1/closure.md) |
| **波段物件標籤 × 對稱 bracket 載體 × 波段狀態 / 位置消融（4h，c = 14 bps，t∈{4…336}h × n∈{1,2,3,5,8}）**（25 頭 HGB、替身 300、噪音錨、LOSO、1-min 複核） | 主軌標籤退化（14 bps ≪ 4h range）、區塊 P hazard 全平坦、臂 F 0/15 / 臂 H 不過 → 整口井 GateFail；補充軌 u8=112 bps 三格 BTC/ETH 形式獨立但疊加 CI 含 0、2023 集中 → open thread 不立案（L-WSW1-01） | [wsw1](./well_swing1/closure.md) |
| **短視界 vol 前線 × 短 vol 反向 bracket 載體 × 預測 / 狀態 / HAR 三 gate（4h 主臂 + 1h 時鐘臂 H1 / H1n；k∈{0.5,1,1.5} × t∈{1,4,24}h × q∈{0.7,0.8,0.9}）**（HAR-RV × slide_window 五檔、HGB 金字塔 + 1-min / ivrv 子臂、DVOL 隱含對照、1-min OCO 引擎、替身 200 + 偏誤校正、隨機 null 300、N0 錨、paired bootstrap） | P0 vol 可預測（L2+1m > HAR > L0 > DVOL；HAR w=20 最佳、越長越差）但 P1 21/21 格無條件淨負（虧損 = 成本幾何：TP 11–35%、到期 taker 50–84%）、P2 0/45（預測 gate ≈ N0 ≈ 隨機、**狀態 gate 劣於隨機** = 低 trailing vol 反選擇）→ 短 vol 反向 bracket 載體收口（L-WV1-01） | [wv1](./well_vol1/closure.md) |
| **168h 趨勢方向已知下的段內順勢規則交易 × 冷 / 熱時段（15min donch / zz 觸發、he_W60 / he_W300 / tp1 / tp2 出場、mfe_W300 天花板、volume-defined hot / cold 8/8/8、時段內順勢持有 sess_open；T168 / Tagree；taker gate）**（U9 1-min 2020–24；N1 趨勢 placebo shift 400、N2 時段標籤旋轉 400、W1 ts+1 日獨立性） | econ 0/36、indep 0/36（taker −0.9～−4.0、maker ≤ +0.05）；順勢 − 逆勢 Δ gross +1.1～+1.5（p ≤ 0.015）但來自逆勢 −13 bps/筆、順勢 gross ≈ 0；hot − cold Δ taker 18/18 落 N2、cold > hot 只在 gross（he_W60 +3～+4.5 bps = 每腿兩平 < maker）；tp 劣於 he 16/16；sess_open < all-day 4h ；P2 標籤層：6b 好壞觸發 Δbad 過 α 165/540 但僅 −0.4～−1.9 pp、只動成本條件、engulf 0/180 → 方向已知的段內時段軸關閉（L-WTS1-01） | [wts1](./well_trendsess1/closure.md) |
| **6b 教材 BC 注入的三個旋鈕（episode 起點 / obs = raw vs v5 / bc_weight）**（demo he_d1W60_n3_c40 F3；flag-gated `run.random_episode_start` 3M 步一次；`s6b_transition_timing --train-windows --shift-null`；三口徑並列） | 起點隨機化後轉換層 recall@3 / chance train 10 窗 0.78–1.06、valid ≈ 1×、固定起點前 50k ρ 25.8 → 0.6–1.7 ＝ 克隆率是起點記憶；obs 換 raw 對 Y_6b 零增量（P1）；bc_weight 已由 audit1 證 clip 空轉 ⇒ 6b 教材 BC 不再投訓練算力；**儀器建議預設（記錄、未改 yaml）：6b / S5 家族任何後續 BC / DQfD 訓練開 `--run.random_episode_start true --run.min_episode_len 50000`**——固定起點下 π 學 π(a|t)（L-S6B-03）；開啟後新臂與舊 G3 臂不再逐 bit 可比（起點分佈不同，跨 campaign 比較須重跑對照）、eval / valid env 不受影響（smoke 已證）（L-WBR1-01） | [wbr1](./well_bcretest1/closure.md) |
| **raw OHLCV 視窗 vs v5 工程特徵 × 成本倍數（6b 好 / 壞觸發）標籤**（12 臂 × 4 折 × GBDT / 1D-conv / COMB / VOL / RAWSUM + 補 vol 標量 + 種植標籤） | I(Y_6b ; φ(X)) ≈ I(Y_6b ; X) ≈ I(Y_6b ; ATR15)（FEAT − VOL +0.003）；φ 對絕對 vol 水位 / 3 根實體 / 15 根影線有損 0.09–0.13 AUC 但丟掉的形狀與 Y_6b 無關；COMB 無互補 ⇒ 觀測層對此標籤收口（L-WBR1-01） | [wbr1](./well_bcretest1/closure.md) |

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
| L-TWX01~09 | TW 日頻橫斷面 selector：隔夜段真訊號（AUC .68、hit 2.6×、4/4 過 null）但每折輸贏由 regime 決定、輸 0050 24h；universe 偏誤=高估 selector 低估池；13:00 鎖漲停須在池層剔除；交易所漲幅榜 label 不可預測（不可交易半句已撤回，見 L-TWX10）；beta 對沖與抗過擬合皆無效；TEST 面花掉後同跨度新 label 仍 in-sample | [tw_stock_xsec_daily](./tw_stock_xsec_daily/closure.md) |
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
| L-S5-03 | Stage 5 G3 三臂 PPO+BC 裁決（he_d1W300_n3/he_d1W60_n3/mfe_d1W300_n3 × F3，gate 全敗）：**「教得會＋付得起≠找得到」三分離終局**——克隆 99%+ 三臂皆成；容錯 buffer 兌現（最稀疏臂破產迴路切斷=L-S4-04 死因解除、best 觸零）；定位失敗（交集 hit≤null 兌現 G2 天花板；例外=mfe_d1W300 首見超 null +4~7pp 且超 G2 監督天花板=BC 行為先驗定位貢獻首個非零讀數，capture −0.03 不足變現）；**經濟排序跟隨 demo 段密度（換手）單調非 G1 retention**（**⚠ 2026-09-10 audit1 修訂：僅於 `bps/day` 尺度成立**——16 個獨立 S5 臂的**總損益近乎常數**（ladder-median −15,380 ± 638，CV 0.041），`bps/day` 有 95.7–99.8 % 由 `1/cover_days` 解釋、密度只解釋 27–76 %，ρ(density, cover) −0.80～−0.84 ⇒ 密度排的是**破產速度**不是每段成本；任何密度→經濟宣稱必須同時報總損益，見 L-AU1-01）（510段→−29觸零/1058→−58/2796→−210+全破產）——buffer 每段固定 (n−1)×cost、段密攤薄；完備性：餘 33 臂 (retention,密度) 皆劣於已測→注入軸關閉；容錯 demo 設計正資產=破產迴路可工程切斷 | [stage5_g3](./btcusdt_1min_mcts_oracle/reports/stage5_g3.md) |
| L-S6-01 | Stage 6 TA 理論 demo 普查+G0'+G1' 離線裁決（observable-defined 雙軌，spec 預註冊 5ad2211）：**Track A 8/8 可執行 base 臂 G0' 全滅**（TA 五卡普查成臂 13：star/dtb 死於頻帶、cap→15min 主場）——趨勢/突破族 gross 本身負（donch_N20 −30k bps whipsaw）、反轉族 gross 正但<成本（hammer +4.7k vs legs×7bp≈10.3k）=統計活/經濟死；空邊 8/8 全負；**observable 進場消滅定位缺口但不創造 edge**（與根因 A 不同層：非 obs 缺訊號而是規則無 net edge）；**Track B 0/36**——κ·B 尺度段內逆行約束（構造保證 n(1−2κ)>1 綁定容忍 6.3–21bp）把 300min 單調段全滅（密度 ≤0.75 段/fold、mask 0.88–0.99）=「移除傾角磨損」與「保留教材量」在此參數化不可兼得；帶內僅（短段×最寬κ）角落又死 K1' retention 0.34–0.43=L-S5-01 容錯=段長逐字複現；唯二存活=future_exit 教材臂（engulf/hammer_mfx，60min 深延遲轉負=教材價值集中事件後30min）；未來出場資訊價值 mfx−base gross Δ+12k~+43k bps（L-XO01 同構）；P-S6-1/5 皆反預測；方法學：普查零事件異常=廉價儀器 bug 攔截點（sr_breakout 前收參考） | [stage6_g0g1](./btcusdt_1min_mcts_oracle/reports/stage6_g0g1.md) |
| L-S6-02 | Stage 6 G2' MI 期望反轉+配對鑑別（10+3 臂方法學讀數，無 kill）：**MI 期望反轉族分裂**——nowcast 狀態族成立（donch_N20 mi_nat +0.347 超 oracle gate、Δ vs S5 對照 +0.32 4/4；zz +0.14）、事件錨定族反預測（K 線全族 MI_LB 深負：15min 幾何=1min v5 結構性 obs 缺口；donch_N55 825min 超特徵記憶同死）→「obs 函數標籤」可預測的充分條件=可由既有特徵集重建；**終局雙面圖：「找得到但不值錢（TA nowcast，MI 0.35 無 edge）vs 值錢但找不到（oracle demo MI≤0.065）」=根因 A 完整形狀；oracle-MI gate 裁決力限「標籤攜帶未來資訊」假說**（標籤=obs 確定函數時高 MI 量重建難度非資訊優勢）；配對鑑別 kept vs masked 四配置全可分（AUC 0.69-0.80）→教 0 有統計基礎（caveat：或載於 vol-regime）；方法學：circular-roll null 對長 run 標籤失鑑別力（超 null 恆真，量級比較才有意義）、capture 負/負=正比值禁經濟解讀、配對 probe 方向欄必由 base 標籤回收防洩漏 | [stage6_g2](./btcusdt_1min_mcts_oracle/reports/stage6_g2_mi.md) |
| L-S6B-01 | Stage 6b 混合臂（可觀測進場×κ潔淨度教0×L_min=9 構造容錯；144 臂 spec 27c660b）G0–G2 收口：存活 123/144（kill 全在密度 gate：demo d1W60 18 臂 >1200「太密」=κ×R 寬容忍下 S6「太疏」死因側翻轉；G1 全深度 ±j 零 kill）；**統計面四象限**——進場可定位（donch/zz 8/8 hit 超 null 4/4、3–10×）但教材標籤不可重建（mi_nat≈0，base 0.347 被未來驗證分派稀釋歸零=「找得到觸發≠找得到標籤」）且**好/壞觸發於進場點不可分（12/14 臂 AUC 0.50–0.59）——κ×R 尺度自由比率拿掉 vol-regime 捷徑後 G2' 可分性（0.69–0.80）消失=「教 0 統計基礎」載體確認為 vol-regime 非壞觸發預知，G3 通道 B 可學性前提不成立**；經濟基準 ATR 閘可執行變體 18/18 負且閘不 binding；正資產=通道 A 離線量尺（donch/zz he 36/36 臂提前側 r_m4>1，1.06–1.38=觸發滯後於機會）；方法學：wall-clock 雙報必配決策格容錯（d1 wc60m 全轉負=L-S5-01 三度複現）、TSV verdict 欄 "null" 字串 pandas 須 keep_default_na=False；P-S6b-5 雙臂對照完全反向（預測假設「可分性=觸發可重建性」錯誤） | [g0g1](./btcusdt_1min_mcts_oracle/reports/stage6b_g0g1.md) · [g2](./btcusdt_1min_mcts_oracle/reports/stage6b_g2_mi.md) |
| L-S6B-02 | Stage 6b G3 四臂 PPO+BC 裁決（假設載體制最小集；addendum f427a68）：0/300 econ gate＋train 段全負（L-S2-04 (c) 四度）；統一機制=虧損∝活躍度（net-flat corr 0.93–0.98），BC 退火/弱錨相位非有效座標（字面 2/2 分裂）；通道 A r_m4>1 紙上量尺零兌現（oracle-實得落差家族）；通道 B=全量棄權非選擇性否決（engulf final 0 trades）；demo 密度 1898 破產（EARLY_STOP 72/75）=L-S5-03 密度單調三度復現；方法學：agreement 儀器對 flat 0.98+ 稀教材無鑑別力（克隆率不可判）、active-0 教 0 成功內容=教會棄權；G3 注入軸關閉、6b 收口=「教什麼會什麼，除了賺錢」；**§9.5 增臂條款已於 2026-09-09 行使並用盡（well_cap1 Track I，addendum `PROMPT_stage6b_g3b_density.md`）：唯一落帶格點 `demo_he_n8_c40`（密度 940，單變因 n:3→8）（**⚠ audit1 修訂：非單變因**——`bc_weight` 降權係數 w0 在 n=3 錨臂 = 1.000（clip 上界 binding、公式退化成全 1）、在 n=8 臂 = 0.365，`n` 由 3 走到 8 跨過該 clip 邊界）**EARLY_STOP 75/75（錨 72/75）、best valid net −231.16、train −67.03、gate 0/75** ⇒ 填洞既不切斷破產迴路也不翻正；**密度單調律不可跨家族外推**（L-S5-03 內插於 940 段給 −45～−52，實得 −231 = 4.8×；κ 濾波+active-0 把成本曲線整體上移一個量級）；本臂 agreement 有鑑別力（0.978 vs 獨立基線 0.336）＝克隆率首次可判（**⚠ audit1 修訂**：0.978 在 22 臂 mid 相位 agreement 分佈中排第 11、池中位 0.960 / 最高 0.998，**可判性完全來自獨立基線 0.336 是全池最低**，agreement 絕對值不特別）；虧損通道 = **曝險時間非換手成本**（corr(net, flat_share) 與 corr(net, n_trades) 同時為正 +0.615/+0.655）（**⚠ audit1 修訂：存活混淆**——ρ(net, cover_days) 在 21/21 臂皆 ≥ +0.90、中位 +0.973；控制 cover 後 Track I 的 flat_share 偏相關 **+0.756→−0.452**、n_trades **+0.680→−0.126**，與其餘 20 臂同號 ⇒ 「更常空手就更不糟」是「活得久就少虧」的投影，不是獨立虧損通道）；argmax 落第一顆 ckpt、±1 鄰點 −388.6 ⇒ L-S2-04 (b) 不成立、該 best 為選擇假象**；**⚠ 2026-09-10 修正（L-LH1-01）：「約 1.76× 改善」撤回**——「−406」是 Best-artifact 而「−231.16」是 ladder-argmax，口徑混用；三個一致口徑無一給出改善（Best-artifact 少虧 4.3 % / median 多虧 0.7 % / ladder-argmax **惡化 3.6×**），且 n=3 的 ladder-argmax 是 **−63.8、唯一未破產、覆蓋整段 180 天**；「6b 家族整條上移一個量級」與「密度單調」皆為**口徑相依**宣稱，median 口徑下五臂中四臂共線（CV 0.08）、只有 n=8 臂離群 2.1× | [stage6b_g3](./btcusdt_1min_mcts_oracle/reports/stage6b_g3.md) |
| L-S6B-03 | Stage 6b G3 post-hoc 轉換時點精度（2026-09-18，記錄件；demo 臂 final / best@983k，train 前 200k bars + valid 全段；`s6b_transition_timing.py`）：**(a) 「克隆率 0.99」是 episode 固定起點的記憶不是克隆**——一致率按 2,700-bar 區塊：train 前 6–13 天 0.97–0.997、第 20 塊後中位 0.38–0.42 ≈ 獨立基線；`reset()` 固定從 slide_window 起步 + 高破產率 episode ⇒ 訓練分佈塌縮到段首，而 `demo_agreement.py` 只量前 2,700 bars ⇒ **L-S5-03 / L-S6B-02 的「教得會」需重讀為「起點可背」，「付不起」不受影響**；**(b) 買賣點轉換精度**（六類 F→L/F→S/L→S/S→L/L→F/S→F 無多空不對稱）：train 139 天 recall@0/1/2/3 = 3.7/7.0/8.8/10.5 %（final）/ 6.7/14.2/18.6/21.4 %（best）、precision@3 6–10 %、配對延遟提前 23–32 % / 準時 32–35 % / 延後 36–42 %；valid recall@3 3.3 %、precision 1.2–1.5 %、逐 bar 一致率 0.39–0.40 ≈ 隨機；**(c) net < 0 的算術 = 轉換 2×、漲幅只抓 13–28 %**（demo 18.5 次/日賺 1,860 bps；模型 34–45 次/日 gross 243–522 train / −46～−332 valid，92–98 % 轉換與 demo ±3 bar 對不上、段外 gross 負）；方法學：克隆率須在 train 隨機多窗量測並排除固定起點前 N 天、轉換層 recall/precision@n 取代逐 bar 一致率、重測 BC 須隨機起點 reset（flag-gated 新 spec） | [g3 §9](./btcusdt_1min_mcts_oracle/reports/stage6b_g3.md) · [tsv](./btcusdt_1min_mcts_oracle/reports/stage6b_transition_timing.tsv) |
| L-S6C-01 | 七類軸不經訓練關閉：狀態條件化審計揭 entry 高 AUC=觸發偵測（規則=價格確定性函數，構造可觀測非資訊）、good/bad ctrl 複現 Part C null、he exit 構造死（run 恆 W）；G2 pooled mi≈0 部分為邊際化稀釋 artifact 但要緊成分真缺席；區間標籤下「不可重建」結論必先狀態條件化分解 | [stage6c](./btcusdt_1min_mcts_oracle/reports/stage6c_read.md) |
| L-S6C-02 | 出場可預測性首次非退化量測（mfe run 可變）：persistence 超額浮出 null 但完整塌縮 vol-clock hazard（sign Δ 精確 0、vol+dur 追平）＝L-XO01 vol-matched null 同構；d15W300 超額歸零/轉負=S5 mfe 大窗 pedigree 於出場可觀測性不獲支持；good/bad 三口徑（he/κ×R/mfe 淨損益）一致不可分 | [stage6c_b](./btcusdt_1min_mcts_oracle/reports/stage6c_b_read.md) |
| L-S6C-03 | B3 blind-vs-directional 塌縮判準有粒度依賴：d15 粒度 timing 變難而規則自帶方向仍可讀→gap 假開（sign=規則重算非新訊號）；正確 control=rule-recompute baseline（規則狀態 proxy 預測方向） | [stage6c_c](./btcusdt_1min_mcts_oracle/reports/stage6c_c_read.md) |
| L-S6C-04 | B3′ rule-recompute control 兩課：(1) proxy 幾何須取規則實態（近似幾何產假殘留，exact rule-state replay 全翻正）；(2) event-anchored 源（engulf）entry 語境預期不可被型態/通道幾何重算（8/8 真殘留=obs-gap 鏡像）但經濟面不受影響（ctrl null＋base 負）；exit 面 65/65 歸因淨盡（duration/vol-clock/規則重算）＋ctrl 可執行口徑 saga 首測 null=出場軸與 good/bad 門終局關閉 | [stage6c_d](./btcusdt_1min_mcts_oracle/reports/stage6c_d_read.md) |
| L-RX01 | 規則出場參數 sweep（35 格點×F1–F4，零訓練，spec 958fadc）＋S1 regime 分層＋B regime×TSMOM：**pooled valid net@taker 35/35 負、4/4 折正 0/70（含 maker）**；通道族出場放寬（donch M↑/zz kz↑）單調不那麼負＝legs −67% 的成本緩解（donch gross 仍負、zz gross 正但 <cost）；**K 線族縮短 W_exit 反而更負**——問答輪「短單贏」的短單 97–99% 是翻倉單非 timeout，事後 ρ(len,net) 不可經出場參數變現；zz 純出場 overlay 三格全劣於 base（砍長尾贏家）；S1：ρ 符號跨 vol regime 130/130 不變、K 線 high-vol 正 median 於 pooled valid 不穩（invham −20.4）；B：vol 三分位/trend 象限 premium 超 shuffled null ≥3/4 折 0/7（BullHigh 2/4 為牛市 trend 自身），regime gate 軸對 TSMOM 4H 關閉（dev<2022；**09-04 裁決擴窗 <2024-12-11 復現 0/7**，BullHigh 含 2022 熊市折轉負=牛市假象，終局）；**出場參數軸收口（09-04 裁決）**；方法學：出場參數 sweep 前必先讀碼定位提前出場機制（翻倉 vs timeout）、donch M≥N 退化純翻倉 | [sweep](./btcusdt_1min_mcts_oracle/reports/rule_exit_sweep.md) · [S1](./btcusdt_1min_mcts_oracle/reports/pnl_runlen_regime.md) · [B](./crypto_universal/reports/regime_tsmom_gate.md) |
| L-XDA01 | 跨標的 token attention（9 幣+9 可交易 macro 載體+FRED conditioning，日線配置層，spec ec82a98）NoGo：三臂（A 自身/A+ 串接/C token-Transformer 凍結→同 HGB 讀出）× 8 預登記標籤 × 2h **24 格點 median MI ≤ null p95、Go 0 成立**；A+ ≤ A（串接稀釋）；5d/drop_wkd 網格同判；C 臂 T 5/20/60、去 macro、打亂 token 三消融零增量（encoder val CE ≈ ln3）；**P2 合成跨資產×跨時間正控制訓練於 P2/patience 12 時 fold1 +0.375、fold2 +0.089 → 架構有力，死因=觀測無訊號**（L-CAA09/L-MG01 推廣到橫向 token 集合）；方法學：MI-LB 讀出器在 regime 翻轉下必做時序切片 temperature 校準（否則 fold0 −0.74 校準稅）、凍結表徵探針的序列正控制必讓編碼器直接訓練於合成標籤且 patience ≥12、刪週末列產生不可交易 gS 偽像、日線序列模型最小 train 窗 ≈750 日 | [closure](./xasset_daily_attention/closure.md) |
| L-WG6-01 | 真 PIT universe 軸（S3 名錄 860 USDT-M 永續含下市、fapi 4h 全歷史，spec f7aeec6）：W1 載體於 PIT_top9 Sharpe_maker 0.98 vs U9 1.33——**U9 帳面含 ~25% 倖存者成分且全在 2021**，edge 本身為真（4/4 折、超 pooled roll null）；廣度 N 20→134 Sharpe 平坦 0.92（sign）/1.06（causal vol-sizing）、B_eff 3.4–4.3 = **容量延伸非 Sharpe 提升**；下市前 30 日 short 腿正 ≈ +1.7%/yr；PIT_tail/young corr_U9 0.75–0.78 且未脫 null → **不成新井**；rolled-sign null p95 0.45–0.89（帶 crypto 多頭 beta）= TSMOM 池宣稱的正確零點；候選 PIT_top40×overlay 用戶裁決入觀察清單；**封存窗 2024-12-11→2026-06-11 一次性讀取（已消費）：全 PIT 池 ≤ null p95、PIT_top9≈U9（倖存者屬 2021 獲 OOS 佐證）、top40×overlay +0.05 最差且 N 非單調 → 用戶裁決（09-04）由觀察清單降為記錄件**；PIT 軸定性=W1 家族容量/誠實度延伸非新井，收口 | [wg6](./well_gen6/reports/wg6_pit.md) · [sealed](./well_gen6/reports/wg6_sealed_read.md) · [closure](./well_gen6/closure.md) |
| L-SSL01 | 自監督預訓練探針（4h PIT 語料 333 標的 1.62M bars，S1 masked recon / S2 contrastive / S3 multi-horizon aux，逐折截斷、凍結 → 同 HGB 讀出日線 r5/cs5/pool5，spec e853b0a）GateFail：**15 格點 Go 0、folds_pass 0**；S1/S2 ≈ null ±0.005、C from-scratch 同級 → 預訓練不改變凍結探針結論；**P3 植入 regime 可學性 S1 +0.415 / S2 +0.364 / S3 +0.583 全過 → 死因=觀測無訊號非樣本量/初始化**；**S3 方向回歸 aux 轉移時「自信地錯」**（r5 −0.14 / pool5 −0.20 深負，cs5 不受影響）= 4h 方向不轉移到 5 日方向且方向型目標把偽方向硬編進嵌入；與 L-XDA01 合併：日線 crypto 方向類標籤上 from-scratch / 跨標的 attention / 自監督三種表徵皆無增量，**價格內表徵層對此標籤家族收口**；方法學：凍結探針必配植入結構可學性控制 | [closure](./ssl_pretrain_probe/closure.md) · [p1](./ssl_pretrain_probe/reports/p1_ssl_probe.md) |
| L-WG7-01 | vol 狀態 label 井（vs5 = log(RV_fwd5/RV_60) 三分位、rev24/72 = W1 sign(r_168h) 翻轉；A 自身 / A+ 旗標 / S ssl-S1 三臂同 HGB 讀出，spec b261ee0）GateFail@P2：**統計面過 Go**（A：vs5 +0.015 2/3 折、rev24 +0.046、rev72 +0.079 3/3 折）但 **A+ ≤ A**（20 個 PIT 日曆旗標只稀釋，fomc_in 分層 vs5 MI ≈ 0）、**S ≤ A**（L-SSL01 推廣到非方向標籤）；經濟面 W1 sizing f(P_high) Δ −0.047 / 疊 W1v2 −0.018、模型棄權 P(rev)>τ Δ −0.149 / −0.027 皆 ≤ shuffled-multiplier null → **vs5 是相對量、與絕對 \|報酬\| 相關 −0.008，W1v2 的 σ*/σ 已是 vol sizing 全部；翻轉可預測 = \|r_168h\| 幅度（訊號可靠度），棄權誤殺正 carry 段**（統計可預測 ≠ 經濟可變現，與 L-AS01 同構）；唯一過 gate = 零模型 FOMC D−1..D0 日曆棄權 Δ +0.431（> null 0.086、ex-2021 +0.191 > 0.113、3/4 年、hike 段 −123 bps）= event_news_probe 記錄件同資料複現，regime 掛鉤、frozen 已消費 → live-forward 候選非 edge；方法學：植入式可學性控制對「相對 vol」label 需 ≥2.5× 尺度才脫離自然 vol 離散（0.6/1.6 植入 fold0 僅 +0.017） | [closure](./well_gen7/closure.md) · [p1](./well_gen7/reports/wg7_p1_probe.md) · [p2](./well_gen7/reports/wg7_p2_econ.md) |
| L-WG8-01 | 棄權 meta-label 一般化井（W1 段級第二模型：y_net = 段 maker+funding 淨損益符號 / y_mag = sig·seg_fwd 三分位；K0 wg2 五段特徵 / K1 +14 日線 + vol_size / K2 +wg7 OOS P(vs5)/P(rev)；同 HGB+temperature 讀出、τ 取校準切片分位、shuffled-keep null 300 + ex-2021 null，spec e800990）GateFail@P2：**y_net 三臂全 ≤ null**（K0 −0.003、0/3 折、AUC 0.53；P3 弱植入 +0.03 三折可讀 → 無訊號非讀不到）、K1/K2 邊際 ≤ 0、唯一 > null 分層 = \|r_168h\| 高三分位（反 P-5：可分的是過度延伸段非弱趨勢段）；y_mag 棄 loss 類於 W1v2 Δ +0.24～+0.35 過 gate（5 seed 5/5，≈ wg2 keep +0.27）但於 **W1v2_full（agree+keep）全 ≤ null**（−0.14，5 seed 0/5；歸因 = 高 vol / 強動量 / 剛延伸段，被 vol_size + agree + keep 任一吸收）→ **一般化 = 重做 keep，不立案；校準+棄權井不推廣到 W1 段級**；MSP top 1% 段 +97 bps、正確率 0.64 = 最好的段（W1 無 R-CT01 式過度自信錯，棄之反傷）；**副產物：wg2 meta-keep dev 邊際脆弱**——同五特徵同 label，年度 WF → K=3 折 +0.27 → +0.05（≤ null），正則化+校準讀出 ≈ 0，年度 WF 換 HGB seed +0.05～+0.32（gate 3/5）→ keep 的 +0.27 / frozen +0.351 為 seed 0 × 年度折的一次實現，live 建議並列 keep vs no-keep shadow；**補記（09-07）：HGB 讀出器 seed 只經 early-stopping（擬合 > 10,000 筆）生效——P2「5 seed」實為 fold 2 單折的隨機驗證切分變異（fold 0/1 逐 bit 相同），5/5 與 0/5 結論不變但不可解讀為模型層穩健性；wg2 keep 的 seed 離散同源** | [closure](./well_gen8/closure.md) · [p1](./well_gen8/reports/wg8_p1_probe.md) · [p2](./well_gen8/reports/wg8_p2_econ.md) |
| L-WG9-01 | 止損柵欄 first-passage meta-label 井（W1 段級路徑型第二模型：label sl_hit = 自決策時刻 24h 內以 4h High/Low 首觸 −1.5σ_d，只設下柵欄 + 時間柵欄、不設止盈；σ_d = W1v2 EWMA σ·√6；臂 A = 14 日線 + 段入場量 vs A-path = A + 4h 路徑特徵；P2 含機械止損零模型對照；基準 W1v2_full，spec 87fa19a）GateFail@P2：**P1 統計過 Go**——Apath +0.0061（2/3 折、AUC 0.64）、Apath − A 三折 +0.014 / +0.004 / +0.009（植入 vol regime 只有路徑臂可解 +0.090 vs A −0.038）、訊號集中 \|r_168h\| 高三分位（+0.018，wg8 同層）、路徑資訊 = **weekend + hl_ratio（vol timing）**，MAE/MFE 歷史與前段觸柵零貢獻；**P2 21/21 格 ≤ null**——Apath 棄權 q0.8 @w1v2 −0.404 / @nokeep −0.271 / @full −0.496（0/4 年）、sizing −0.19、mae24 回歸 sizing −0.16、交集 r168_hi −0.51、A 臂同號；機械止損 @nokeep −0.110 / @full −0.023 / @w1v2 +0.144 但 ex-2021 −0.003（L-XO01 於段級複現）；歸因線 worst-5% 落 P 頂十分位僅 0.18–0.21 ≪ 0.50；**機制：P(sl_hit) 校準良好（頂十分位命中率 0.216 = 基率 2×）但該十分位 mf +44～+49 bps = W1 損益最高段**——corr(P, sig·fwd) −0.008、corr(P, \|fwd\|) +0.150、corr(P, vol_size) **−0.065（近正交，非被 sizing 吸收，而是 vol timing 對趨勢載體本無用）**、corr(P, agree) +0.165（高 P 段更常 agree → 對 full 傷更重）；MSP top 1%（最有把握安全）段 −4～−7 bps = 最平淡段；→ **統計可預測 ≠ 經濟可變現第三度同構（wg7 vol 狀態 / wg8 損益符號 / wg9 不利偏移），W1 段級第二模型三目標全收口；路徑 summary-stat 家族對棄權零價值，只可作 vol/range 預測**；方法學：HGB 讀出器在無子抽樣時對 seed 確定性（5 seed 讀數全同），seed 穩健性須改 bootstrap 折界或子抽樣 | [closure](./well_gen9/closure.md) · [p1](./well_gen9/reports/wg9_p1_probe.md) · [p2](./well_gen9/reports/wg9_p2_econ.md) |
| L-WG10-01 | path/log-signature 編碼井（4 通道 t / asset / BTC / vol-clock 4h 路徑、42 根 level 3 + 6 根 level 2 = 104 維，純 numpy Chen 恆等式；label 一律關係型：cs24 = 同 ts U9 全體 24h 前瞻報酬的橫斷面超額符號（主）、ll24 alt-vs-BTC、csrank24 三分位、dir24 已知 null 參照；臂 S0 summary / SIG / SIG+S0，spec bc1316a）GateFail@P1：**cs24 三臂全 ≤ null**（S0 −0.003 / SIG −0.007 / SIG+S0 −0.008，0/3 折，AUC 0.50–0.51）、ll24 全負且 BTC 衝擊層更負（−0.044，反 P-3：R2「衝擊後 alt 反向」不呈現為 24h 相對 BTC 可讀 MI）、dir24 −0.026～−0.055（104 維於無訊號 label 校準稅更重）、csrank24 S0 +0.0035（3/3）= cs_z42 橫斷面 7 日相對強弱延續、SIG 邊際 −0.001；**植入 Lévy-area 順序結構 SIG +0.225 ≫ S0 +0.060（邊際 +0.165 三折）→ 編碼有力、觀測無訊號**；→ L-XDA01（日線橫斷面無訊號）推廣到 4h 路徑順序 / 交互資訊；價格內編碼軸（from-scratch / attention / ssl / signature）對方向類**與**關係型標籤全收口；方法學：(i) 段表各幣相位不同，橫斷面須用同 ts 全體成員的自身序列前瞻報酬而非段表成員；(ii) signature 再用須 Lyndon 基底 / level 2 控維 | [closure](./well_gen10/closure.md) · [p1](./well_gen10/reports/wg10_p1_probe.md) |
| L-WG11-01 | 多尺度一致井（零模型：sig168 方向 × H={72,168,336,720,1440}h 符號投票取代 W1v2_full 的 agree720；A3 vote 主、A1 unanimity / A2 ≥4 / A4 band 336∧720 / A5 slow / A6 ex-72 / A7 stacked / A8-A9 三重 band；null = agree720 分組內置換 + 720 外 horizon 平移 30–90 段、ex-2021 專屬；spec 315b4b1）GateFail@P2：P1 統計 Go 但結構為「5/5 全體一致組獨大」（33% 段、+56 bps、Sharpe 2.14，其他組 ≤ +8 bps）而非線性單調；**A3 vote @full Δ −0.003**、A6 ex-72 −0.047、A5 +1440 +0.039、A2 / A7 邊緣（ex-2021 僅高於 null 0.01–0.03）、**A1 unanimity +0.453 但曝險 0.267 / ann% −9.5% = 容量換 Sharpe**；唯一過全 gate 的 **A4 band(336∧720) +0.267（4/4 年、7/9 幣）在鄰近 h_mid 全敗：240h +0.083 ≤ null、480h −0.139（0/4）、960h −0.201** → horizon 孤立峰 = 30 格多重比較下的選擇效應，記錄件（live shadow 並列，零倉位）不立案；P-3 反預測：dev 上 72h 單獨 agree +0.274、ex-2021 +0.40（L-UNI-03 的 72h 失效屬 2025-26 frozen，不可再驗）；→ **agree720 已吸收「多尺度一致」的可變現部分；W1 家族載體變體（agree / keep / vol_size / band）飽和；北極星 09-05 生成清單 (a)–(d) 全部測畢無新井**；方法學：(i) 取代型規則臂的 null 必須對含既有濾網的參照構造（分組內置換、只平移新增資訊），否則負 null 帶會機械過 gate；(ii) horizon 型宣稱必附鄰域平滑檢查 | [closure](./well_gen11/closure.md) · [read](./well_gen11/reports/wg11_read.md) |
| L-WC1-01 | 兩時鐘井（用戶六點裁決 2026-09-07：慢時鐘決策 / 快時鐘執行；事件採樣作觀測時鐘非標籤母體；不加權不重做段級模型；spec 3908bbb）全 null：**P1** W1 決策時刻以 1-min Close 重建後在 φ ∈ ±240 min 平移，nokeep Δ(±60) +0.09 / −0.06 在 paired 7 日 block bootstrap CI95 內、不單調、曲線極差 0.26 < shuffled-sign 參照 p95 0.56–0.68，唯一 CI 排除 0 的 φ=+5（−0.17）鄰點在 CI 內 = 孤立點，純執行延遲於 8,528 翻倉段 δ 1→240 min Δ 全在 ±1 bps（斜率 −0.006 bps/h）→ **1-min 反應速度對 W1 零經濟價值，maker 等 60–300 s 綽綽有餘**；**P2** BTC 1-min v5 事後事件（\|r_fwd,24h\| ≥ q0.90 run 首根）：事件可辨識 Q_B（去 vol 家族 + trailing-RV vol-matched 對照）main +0.0029、lead ≥ 15 min 0/18、P3b 事件時鐘樣本全負、植入 +0.24～+0.55 可解；pooled 方向 MI ≈ 0 / \|IC\| ≤ 0.08；**Q_A（已知 onset 讀方向）AUC 0.81 過 Go 但為 onset 選擇機械效應**——單邊低門檻 q0.5 / 0.7 pseudo-onset 同 AUC 0.65–0.79、lead 60 min 歸零、onset 前有號路徑在所有門檻逆向（−5～−100 bps）且隨門檻單調：run 首根定義（t−1 前瞻窗未過門檻）把未來資訊拉進 onset 前路徑，資訊只在已知 onset 時存在而 onset 不可辨識 → 「1-min 九成噪點稀釋 IC」命題不成立，是無訊號非稀釋；**P3** vol / 成交額 / CUSUM 決策時鐘（trailing-90d PIT 校準，固定 θ 跨 regime 失效 1.5–3.5×）：epoch 單位 lookback Δ −0.9～−1.4（事件時間打散 168h 動量結構）、wall 單位 T1 +0.26 < 更新過程 null p95 +0.48、θ 鄰域 ≈ 0、T4 隨機時鐘 mean +0.29 = 換倉相位運氣（T0 六個日內相位極差 0.315）→ **時鐘軸收口，1-min 於方向層收口；快時鐘合法角色 = 執行 + 日曆棄權 + 風控**；方法學：(i) onset-conditional MI / IC 必配單邊低門檻 pseudo-onset + lead 衰減 + onset 前有號路徑；(ii) 事件時鐘 θ 須 PIT trailing；(iii) 時鐘臂 null 必含換倉相位 jitter | [closure](./well_clock1/closure.md) · [p1](./well_clock1/reports/wc1_p1_phase.md) · [p2](./well_clock1/reports/wc1_p2_oracle.md) · [p3](./well_clock1/reports/wc1_p3_clock.md) |
| L-WG12-01 | 新 observation 模態 gate 井（五免費價格外模態同框單一預登記：C1 Deribit DVOL 5 特徵 / C2 CFTC TFF CME BTC+Micro 6 / C3 DefiLlama 穩定幣 5 / C4 blockchain.info 鏈上 + mempool 6 / C5 Vision bookDepth 2；對齊 W1 段決策時刻 ts+4h、PIT = DVOL bar 收盤 / COT 公佈日 Tue+3d 20:30 UTC / 日線 shift 1 日（鏈上 +4h）/ 簿深已收盤 4h bar；K1（wg8）基線、同列重擬合 K1r_x；label-roll null 20 + 各幣內平移 30–90 段同構 null 20；spec 88abcf8）GateFail@P1：**y_net / cs24 12 格（含 K1+all）Δ 中位 −0.055 ～ +0.002、0/12 過報讀（+0.005）**；vs5 只 C1 fold 2 +0.017（fold 1 −0.025）；**C2 / C3 / C4 於 y_net / vs5 深負 −0.02 ～ −0.08 而噪音錨 N0（K1 + 6 iid 高斯）Δ ≈ 0 → 慢頻 market-level 序列是「比噪音更差」的 regime 代理**（fold-train 內近常數 / 單調 → HGB 切 regime、valid 換位錯配；C2 vs5 AUC 0.597 → 0.561），與 L-XDA01 / L-RC01 同構；同構 null Δ p95 +0.01 ～ +0.05 = L-MG01 廣播膨脹在 4h 段級複現；P1_flat +0.34 ～ +0.73、P3 弱植入 +0.005 ～ +0.04 全折可讀；K1+all ≤ 單模態（P-4）；**C5 liquidationSnapshot 於 Vision daily / monthly 皆不可得**（強平事件級模態未檢驗）；→ 免費模態域於 1MIN（L-MG01）與 4h 段級兩尺度關閉；方法學：(i) 低頻模態邊際必配噪音錨（稀釋稅 ≈ 0 才能把負 Δ 判為 regime 代理而非稀釋）；(ii) 跨模態歷史起點不同時邊際須同列重擬合基線；(iii) cftc.gov 憑證鏈不在 venv CA → curl；Vision `--resolve` 仍有效 | [closure](./well_gen12/closure.md) · [p0](./well_gen12/reports/wg12_p0_audit.md) · [p1](./well_gen12/reports/wg12_p1_gate.md) |
| L-WS1-01 | 時段執行 × 密度洞井（用戶指定順序 B′→D→C→A，零 RL / 零訓練 / 零 frozen；P0 標籤重算 1152/1152 逐 bit 對帳 PASS）：**時段軸三尺度全關**——**P1 執行層** Vision bookDepth 小時化（U9 × 2023-01→2024-12、151k 列）顯示日內簿深振幅僅 **1.06×**（UTC）/ 1.08×（NY），W1 六個可行相位的 turnover 加權成本跨度 **0.2552 bps < 環狀平移 null p50 0.2845**（p95 0.4677）、< 相位 jitter p95 0.4402，實際 vs 最佳相位只省 0.176 bps；**真正陡的成本座標是標的**（$1M clip：BTC 0.47 / ETH 1.03 / TRX 34.2 bps ＝ **73×**，同幣跨小時只差 0.07–2.18）→ 升格記錄件 **R-WS1-01**（live 監測類別：per-symbol taker 退路成本 @ 目標 clip）——**用戶 2026-09-09 裁決：標記但不進入 live 監測**（不新增監測欄、不改配方、不改倉位）；用途 = 未來容量規劃的既有量測入口，資料在 `well_session1/reports/ws1_p1_per_symbol.tsv`；**P3 極值層** BTC 1-min 24 h 窗（64,040 個）極值出現時刻峰谷 2.30×、amp 1.254 ≫ 置換 null，但 vol-matched 替身重現形狀 corr **+0.712**，且極值**幅度**於開盤時段不可預測（S 臂 mi −0.019 ≤ 自身 null、AUC 0.526；vol 才讀得到 0.600；S 在 vol 之上只 +0.004；植入對照 mi +0.152 / AUC 0.741 證明儀器有力）＝**L-S6B-01「可定位但好壞不可分」在出場側複現**；**P4 記錄件** 六相位 Sharpe 極差 0.240 < shuffled-sign p95 0.711，symbol 邊際極差 1.236 ≫ phase 邊際 0.209；**P2 唯一 Keep**：demo he d1W60 的 n 外推 {8,12,16,20} → **n=8 密度 868–980 段/fold 落入 510–1200 帶**（good% 81–92 %、bad② 單調降）＝**密度洞是格點洞非結構洞**，但 L-S5-03 密度→經濟單調外推 ~900 段仍負（−29～−58）→ 具名 open thread（重開注入軸只該補 n=8）——**該 thread 已於 2026-09-09 由 well_cap1 Track I 實測關閉：n=8 實得 −231 而非外推的 −45～−52，破產迴路反而變成 75/75**；**新事實：兩個時鐘分屬不同機制**——簿深 profile 跟著**美國本地時鐘**（DST UTC lag −1 / NY lag 0、placebo 全 0）＝造市商作息，而極值時鐘**釘死 UTC**（UTC lag 0 / NY lag +1）＝交易所/永續機制；**spec 事實修正**：`reb = arange(L720, n-H, H)` 是索引步長非 wall-clock，4h 序列缺口使相位分段常數（全 dev 0–8 次換相位），bookDepth 窗內恆定且 U9 只佔 3 個 UTC 小時；方法學：(i) 起始時刻均勻構造下「絕對小時直方圖」的環狀平移 null 退化（旋轉任一邊際保留振幅）→ 改用打斷相依的置換 null；(ii) 相位臂 null 不可用任意 offset（截斷樣本使 Sharpe 爆炸 p50 1.10）也不可用同相位宇宙（H=6×4h=24h ⇒ offset r+6k 與 r 是同一組 24 h 切塊、p50 0.059 退化）→ 用 shuffled-sign 參照帶；(iii) 任何時段宣稱必附 UTC + NY 雙報**與季節匹配 placebo**；(iv) 以段數定義的密度 gate 混入 run 合併效應、對 n 非單調 | [closure](./well_session1/closure.md) · [p1](./well_session1/reports/ws1_p1_cost.md) · [p2](./well_session1/reports/ws1_p2_density.md) · [p3](./well_session1/reports/ws1_p3_extremum.md) · [p5](./well_session1/reports/ws1_p5_verdict.md) |
| L-WC1X-01 | 容量/流動性 sizing 井（well_cap1 Track S；W1 overlay+agree × U9、AUM {0.1,0.3,1,3,10,30,100} M、EW / LW(DV^α, α∈{0.5,1}) / CAP(clip ≤ q % N1, q∈{1,5,20})、衝擊 = ws1 ±1/±5 % 分段線性簿深、每個 ΔSharpe 硬拆 Δ(alpha mix)+Δ(cost)；spec 0ecb402）**容量座標於 W1 × U9 收口**：**(a) 代理雙 gate 半過**——cross-symbol Kendall τ(DV, N1) **0.889** 過（規劃時已抽查、非預測），**真正未知的 within-symbol Spearman ρ 中位 0.056 ≪ 0.50 不過**（BTC −0.209 / SOL +0.685；pooled 0.804 全是跨幣 level 差）＝**成交額能排標的、追不動時點** → S1/S2 限 bookDepth 重疊窗 2023-01+（≈1.9 fold）；**(b) S1 前緣確實外推 ~12×**（AUM* 比值 ≥ 11.9；EW 年損益於 **AUM ≈ 10 M 見頂 +2.58 $M/yr**、100 M −479，CAP q20 於 100 M 仍升 +45.5、部署率 0.70 vs EW 0.84 非抱現金）**但與流動性無關**——決定性對照 **`CAPflat`（同水位、liquidity-blind 固定美元 clip 上限）給 +46.8 $M/yr / Sharpe 1.319，與 CAP 無法區分（略優）→ 逐幣簿深資訊邊際 ≈ 0**，移動前緣的是「clip 有上限」本身（2/2 fold 同號）；**(c) LW 輸等權**：Δ(alpha mix) −0.306（α0.5）/ −0.446（α1）**落在 size-matched random null 帶 [−0.68,+0.34] 內** → 機制 = **集中度**（top-2 權重 0.222 → 0.504 → 0.747）非排序錯配（Spearman(DV, 逐幣 Sharpe) = +0.05 一致）；**(d) S2 簿深條件化 universe GateFail**：3/9 過 gate 但全在 AUM=100 M 的災難區（base −8.93 Sharpe，剔除後仍 −6.6～−7.5），W1 可行區 ≤10 M 5/6 格為負，**疊在 clip 上限之上 9/9 格為負（−0.324～−0.012）＝有害非零增量**（L-UG01 於 crypto 複現）；**S3 未開**（用戶 2026-09-09 裁決先掃上限水位再決定 → **S1b**：最適上限按 AUM 線性縮放＝ **AUM 的 1.0–2.0 %**、依簿深設上限在各自最適只贏 2/5 點（+0.1 vs −1.4/−10.6/−24.1 $M/yr）、損益隨 AUM 續升但不可宣稱（超預註冊網格 + **fold 穩健性隨上限放鬆崩壞**：5000 k @100 M 兩折 −48.2/+38.2 vs 200 k 的 24.0/47.1）⇒ 待決只剩一個**無量綱純量**、與簿深與市場狀態皆無關、不需模型 → 不構成 RL 問題，S3 維持不開）；**升格記錄件 R-WC1X-01**（per-symbol clip 名目上限，部署工程類：AUM ≳ $10 M 時唯一有效的工程動作、**不需簿深資料**、固定比例 ≈ AUM 的 0.2–1 % 即可；**用戶裁決標記但不進 live 監測**，不加欄不改配方倉位，比照 R-WS1-01）；**方法學：任何「條件化於流動性/某變數」的宣稱，必須配一個保留條件強度、只移除條件資訊的 flat 對照**——CAP 家族的 size-matched random null 會同時擾動上限水位分佈（q=20 時 null p50 塌到 −0.008）而給出假 PASS；另：Sharpe 尺度不變 ⇒ 容量宣稱必須同時報美元損益與部署率，否則「拒絕部署」的配置看起來有無限容量；儀器方向保守（slip_bps 是 taker 上界套在 maker 配方上，絕對 AUM* 系統性低估、相對排序不受影響） | [wc1x](./well_cap1/closure.md) · [s1](./well_cap1/reports/wc1x_s1_capacity.md) · [s2](./well_cap1/reports/wc1x_s2_universe.md) |
| L-LH1-01 | 潔淨度（κ）標籤層診斷（label_hygiene1 Step 1；`he` d1W60 × n{2,3,5,8} × κ{30,40,50} × 4 進場源 × F1–F4，P0 逐 bit 對帳 PASS：56 S5 欄 + 672 教材欄 bitwise、672 列計數零不符、580,085 good 段零構造違反；零訓練 / 零 RL / 零 frozen 新讀取）**κ 軸於 6b demo 家族收口**：**(a)** 固定 n 之內 `good` **不是**「大段」的改寫——ρ(good,R) 由 +0.328(n2) 塌到 +0.040(n8)、good/bad 的 R 中位比 1.83→1.009（S5 構造保證 R≥B 已把 R 由下截斷），分離幾乎全在 MAE（KS 0.945）＝**高 n 的 κ 是近乎純路徑濾網**；`good` 與 vol regime 近乎正交（|r|≤0.12）⇒ L-S6B-01 的 vol-regime 捷徑在**讀出器側、不在標籤側**；**(b) 「n 高教材乾淨」＝ 100% 分母效應（首次直接量測）**——教材段絕對逆行不隨 n 改善（MAE 中位 12.8→14.4 bp 反而略升），變的只有容忍帶（κR 中位 18.1→49.9 bp）；**把帶凍結在 n=2 的絕對水位 26 bp，good% 72.5%→66.9% 不升反降**；**(c)** flag-gated `--mae-ref B`（`MAE ≤ κ′B` 絕對容忍，預設 R 行為不變且逐 bit 驗證）於同密度 940 校準 κ′=0.5207 後與凍結版 **Jaccard 0.947**、good 段 MAE p90 40.1 vs 40.2 相同 ⇒ **κ 在 Track I 工作點只剩 ~5% 自由度**；解耦全發生在低 n（n=2 Jaccard 0.746、ρ +0.33→−0.08、MAE p90 27.7→12.2）且代價＝幅度耦合換 **vol regime 耦合**（r −0.087→−0.120）；**(d) active-0 在 demo 家族小且隨 n 收縮**（act0/teach 0.28→0.12、佔總 bar 16.4%→3.0%），暴增的是 flat 背景（0.249→0.723）、±1 曝險砍 2.4× ⇒ **Track I 的 n:3→8 在標籤層是「曝險砍半」不是「active-0 加量」**（規則源才是 4–27× 形狀）；**(e) 時段軸空**——good 率逐小時 amp 2.72–3.41 pp **低於** vol-matched 替身中位 4.04–4.62（p95 7.74）、0/3 超 N2、形狀相關 0.40–0.50，DST 錨定因季節匹配 placebo lag≠0 **無解析力不可採信**（4.3k 段 vs ws1 的 64k 窗）＝ L-S6B-01 於時段軸複現；**(f) ⚠ 4.8× 的主因是儀器不是標籤**——`stage6b_g3.md` 的 n=3「−406」是 **Best-artifact**、`g3b` 的 n=8「−231.16」是 **ladder-argmax**（n=8 的 Best-artifact −388.6；n=3 的 ladder-argmax **−63.8、唯一未破產、覆蓋 180 天**），**三個一致口徑無一給出改善**（−4.3% / +0.7% / 惡化 3.6×）⇒ **L-S6B-02 的「1.76× 改善」撤回**（P-I-3 推翻的裁定不變）；且內插的兩個錨點是 W=300（段長 230–443 bar）而被內插臂是 W=60（69 bar）、`cover_days` 36–180 天不等使 bps/day 非尺度不變；**修掉口徑與跨 W 後，median 口徑下五臂中四臂躺在同一條每千段成本線（−174/−151/−142/−165，CV 0.08），只有 Track I n=8 臂離群 2.1×**；**⚠ 2026-09-10 audit1 撤回本句**——該 CV 建立在 3 個 S5 點上（凍結 TSV 實有 17 個），16 個獨立 S5 臂上同口徑 CV = **0.545**、跨度 9.9×，Track I 殘差在 105 組設定中僅 5.7 % 落 S5 bootstrap 帶外 ⇒ 「四臂共線」與「n8 離群 2.1×」皆不複現、「待解釋的 ~2×」不存在（open thread 1 關閉，見 L-AU1-01）；(f) 前半（口徑混用、1.76× 撤回、內插跨 W）維持成立 → 待解釋量 ~2× 非 ~5×，且屬訓練側離群點診斷（bc_weight / reward 幾何）；**裁決：不構成提請重開格點的條件，Step 2 不做且不建議**；**方法學：(i) 比例型容忍下的跨 n good% 不可解讀，須用絕對帶或直接報 MAE 分位；(ii) 任何跨 campaign 經濟比較必須先聲明選模口徑與 cover 正規化——同一組凍結資料在兩個口徑下給出方向相反的結論；(iii) 比率型時段讀數的 null 必用 vol-matched 替身（否則本輪 3/6 會被讀成顯著）；(iv) 密度（段數）有兩個獨立非單調機制——`runs_of` run 合併與常數容忍帶下的先升後降** | [lh1](./label_hygiene1/closure.md) · [p1](./label_hygiene1/reports/lh1_p1_collin.md) · [p2](./label_hygiene1/reports/lh1_p2_denom.md) · [p4](./label_hygiene1/reports/lh1_p4_verdict.md) |
| L-AA01 | PPO action-advantage readiness Phase 0 NoGo:以 PPO 同語義(target position {-1,0,+1}+inventory 四欄+成本後 A_H(a;p)+LCB 容量規則)重測 v5 觀測集可學性,H-D/H-S 雙敗——zero-fit 方向對齊真實(冠軍規則 gross +1.29 bps>null p95 0.85)但 maker2 已 −0.05;HGB probe D pooled mean −0.22(G1a/b/c 全 FAIL)、四折全在 shift-null p95 內、且輸 inventory-only(+3.10);D+S 相對 D 折勝僅 2/4=state 無序列決策殘差;H240 續行臂符號混沌;**關鍵機制:inv_entry_dist(入場以來報酬)已內嵌均值回歸資訊,市場特徵在其上加不出增量**;統計層活/經濟層死再現(同 L-FF01/L-AS01 結構),oracle-實得 ~50× 落差重演 L-XO01;結論=改學習語義(action advantage vs 分類)不是繞過根因 A 的路,PPO 不開訓;方法學:p⊥r 下 zero-fit oracle-vs-null 恆假(G0 需 fixed-rule 版)、v5 RSI 存 /100 尺度規則必配 scale assert | [ppo_actionadv](./btcusdt_1min_ppo_actionadv/closure.md) |
| L-AU1-01 | 22 臂密度–經濟重估 + 時鐘檢定功效稽核（audit1；零訓練 / 零 inference / 零 frozen；四道 gate PASS、C0 對帳 108/108）：**(a) 線是用 3 個點畫的**——`stage5_g3_results.tsv` 實有 17 個 S5 臂而正文只敘述 3 個；再以 zip 中央目錄 `policy.pth` CRC 掃描抓到 **`mfe_d1W300_n2` ≡ `n3`**（18 顆 ckpt 權重逐 bit 同、74 列梯逐值同，demo 卻差 1.65 % bar、含 13,054 個多空對調）⇒ 池 21（16 獨立 S5）；**(b) L-LH1-01 的「四臂共線 CV 0.08 + n8 離群 2.1×」不複現**——同口徑複現 0.0773 後放到 16 臂變 **0.545**（跨度 9.9×），Track I 殘差在 105 組（5 選模 × 3 尺度 × 7 座標）中僅 **5.7 %** 落 S5 bootstrap 帶外、主報口徑 0/7，真正離群的是幾乎不交易的 `engulf` 67.6 % / `donch` 60.0 %；**(c) 取而代之的機制＝破產下限**——16 個 S5 臂**總損益近乎常數**（CV **0.041**），`bps/day` 有 **95.7–99.8 %** 由 `1/cover_days` 解釋（ρ(density,cover) −0.80～−0.84）⇒ 「密度決定經濟」＝「密度決定破產速度」，Track I 總損益落第 **31 百分位**；`cover_norm ≡ total/180.4` 永遠同序不是獨立尺度；**(d) 兩個誤讀**：虧損通道為存活混淆、`bc_weight` 降權公式在 **18/22 臂 clip 上界 binding 而空轉**（n:3→8 跨過該邊界 ⇒ 非單變因；權重質量比 2.11× 達預測量級但對殘差 Spearman +0.097 ＝機制真實非載體，與 lh1 P1 span 同構）；**(e) Track C**——該檢定**沒有「placebo 過但功效不足」的中間帶**（placebo lag=0 本身即合格證）；三宣稱以各自 profile 形狀 + 各自 placebo 實測噪音裁定：bookDepth 餘裕 16.7×、extremum mfe 4.5× / mae 2.9× **皆過（L-WS1-01「極值釘死 UTC」不需降級，P-AU1-5 後半推翻）**，labels n3/n8 差 1.50× / 1.86× 不過；**(f) C3 標籤時鐘收口**——放大母體（train+valid × 4 源 × n{2,3,5,8}）後 64 個讀數的 `amp_excess`（實測振幅 ÷ 該 N 下平坦 profile 期望振幅）落 **0.51–1.42**、**0/64 ≥ 1.5**，且所需 N 反而**上升**（demo n8 7,946→47,731）⇒ **不是母體不夠，是沒有東西可解析**（強化 L-LH1-01 (e)）；**L1b 不觸發**（0/3 條件，且 Track I 檢查點目錄已從磁碟消失、重放須先重訓 3M 步）；**方法學**：(i) 同 campaign 的 results TSV 必做**政策同一性掃描**（zip CRC，零成本、不載入模型），否則 N 點迴歸可能是 N−1 點；(ii) `per1000seg` 型 CV **不是共線性證據**（CV(y/x) 在 x、y 各自散佈都小時自動變小），引用必配 CV(x) 與 CV(y)；(iii) bankrupt 截斷下任何 per-day 讀數必配總損益對照；(iv) **有 clip 的參數化下不存在單變因**，宣稱前須檢查探索軸是否跨過門檻；(v) 時段 / 時鐘 profile 宣稱必配**自身噪音底線**（`amp_excess`），否則「振幅」可能全是二項噪音 | [audit1](./audit1/closure.md) · [l1](./audit1/reports/au1_l1_line.md) · [l4](./audit1/reports/au1_l4_verdict.md) · [c1](./audit1/reports/au1_c1_power.md) · [c3](./audit1/reports/au1_c3_labelclock.md) |
| L-WSAT1-01 | 衛星井（W1 核心 + 段內固定規則 overlay：PB± 回檔加/減碼、BO± 突破加/減碼 × 7 TF{1m…4h} × k×ATR{0.5,1,2} = 84 cells；W1 dev 段 19,978、P0 逐 bit 對帳 19,916；零訓練 / 零 frozen）**GateFail@P1，衛星軸關閉**：(a) **1/5min 24 格 dnet_maker 全負**（成本算術實測）、TF 拉長只減腿數不生時點價值；加碼臂唯一淨正的 BO+ 2–4h（+1.3～+3.2 bps/段）excess < 0 = 純漂移曝險 ≡ 放大核心倉位（vol_size 已管）；(b) **回檔不是加碼點是段壞訊號**：PB+ timing excess 21/21 格負且 bootstrap CI 排除 0（−6～−10 bps/段 @≤30min → −0.5～−2.9 @4h；PB 60/k1 逐年 8/8 同號），方向翻轉後落 null ⇒ 對 168h 趨勢的 k×ATR 逆行預示續逆行，載體 = 入場以來損益（L-AA01 inventory / L-WG9-01 sl_hit 同構）；減碼臂 PB− 20/21、BO− 14/21 統計活但 dnet_maker ≤ +0.09、ΔSharpe 最高 +0.18（年 4/8 幣 4/9）= 統計活 / 經濟死於段內時點軸再現；(c) **方法學：同曝險 circular-shift null 不可用於路徑相依規則**——overlay 曝險份額是整段路徑函數（回檔不回升則一直掛著），E[shift null] = E[on_share_i·ΣR_i] 在鞅下亦 ≠ drift×E[曝險]，修正前產生 14/84 假 gate；正確 null = 規則重跑於段內 shuffle 替身（iid + block），並以合成 iid 漂移路徑校準 excess ≈ 0；固定相位規則（ws1 / wc1）不受影響；另 overlay 損益必乘段方向 v（做空段） | [wsat1](./well_sat1/closure.md) · [p1](./well_sat1/reports/wsat1_p1_overlay.md) · [supp](./well_sat1/reports/wsat1_p1_supp.md) |
| L-CR1-01 | funding carry / 基差井（零訓練、零 frozen；永續 4h 新抓 Vision ≤ 2024-12、現貨/永續對齊 100%、基差中位 −1～−4 bps）：**(a) funding 不能當方向**——A1 無對沖 k=1 Sharpe +0.35（價格 +11.5、funding +11.7%/yr）、k=9/21 −0.36/−0.39（價格腿 −36～−38%/yr），16 格全 ≤ funding-shift null p95 +1.6～+1.8（null＝八成時間做多的隨機對齊，牛市 dev 自帶高 Sharpe，讀數必看）；A2 W1 擁擠閘 8 格 ΔSharpe −0.21～+0.01；A3 IC ≈ 0 逐年負 ⇒ 費率符號 ≈ 動量符號、做空正費率＝逆勢；**(b) funding 能當收入且獨立於 W1**——現貨對沖 B1 τ=1.5（7 日 f̄ > 1.5 bp/8h 進、< 0.75 bp 持 ≥7 日出）年化 +12.2%（funding +12.5、基差 +0.2、成本 −0.55）、日 Sharpe 7.6、MDD −0.8%、在倉 34%、逐年 5/5 逐幣 9/9、與 W1 日相關 +0.07、尾部共現 1.36×；B0 恆在 +11.1% ≈ 預設費率底息 10.95%/yr，2022 −7.8%、最差日 2022-11-10 −409 bps（FTX 基差）⇒ **saga 首個非方向、與 W1 不相關的正載體 R-CR1-01（候選記錄件）**；**(c) 宣稱紀律**：報酬以現貨名目計、滿額抵押資本 ×2（≈6%/yr）、Sharpe 7 為類貨幣市場性質不可與方向 Sharpe 比、未模擬空腿保證金追繳與交易所對手風險、收益 regime 相依（2022–23 ≈ 0）；預測 P-1/2/5 成立、P-3 單折破 0.03、P-4 尾部共現 1.4～1.7× 未達 2× | [wcr1](./well_carry1/closure.md) · [p1](./well_carry1/reports/wcr1_p1_arms.md) · [p2](./well_carry1/reports/wcr1_p2_carry.md) |
| L-SD1-01 | 美國時段方向漂移 + Coinbase premium 前置小測（外部視野入口；零訓練、零 frozen；U9 1-min 半小時 slot 矩陣 2020–24 + Coinbase 小時 K 63,757 根）：**(a) 時段軸在方向層關閉**——US 13:30–20 UTC 每小時漂移 U9 −0.09 / BTC +0.42 bps/h，30 日 block bootstrap CI 含 0，旋轉時鐘 null p95 2.0/1.6，vol 時鐘 excess −0.88/−0.18（CI 含 0）＝ US 份額全由波動解釋；NY 時鐘版差異落 null（DST placebo 無歸因）；逐年 2/5、3/5（2020 +2～3 → 2022 −3）；**最高漂移時段是 LATE 20–24 UTC +2.5 bps/h、週末 > 週間**；與 L-WS1-01 合併＝時段軸四尺度（成本 / 極值 / 相位 / 方向）全關，美國參與改變的是流動性與波動不是方向；**(b) 時段可交易性算術**：E1 只在 US 時段做多 maker 年化 −16.7%（U9）/ −4.7%（BTC）、taker −53/−41%，E2 W1 只持 US 時段 Sharpe 1.02→0.64——每日兩腿 4 bps = 14.6%/yr 比任何時段漂移大一個量級（L-WSAT1-01 (a) 二度實測）；**(c) Coinbase premium 是次門檻但跨年一致的流量代理**：prem→r1h IC +0.023（null ±0.012、5/5 年 +0.018～+0.024）、r4h +0.026（5/5）、prem_z30d r4h +0.026（5/5）；24h 與 W1 段級落 null；期望 ≈ 1 bps/h ≪ maker 來回 4 bps → 不升格、留作小時級執行層候選特徵；儀器：NY mask 須取同曆日、shift null 對 rolling 特徵須遮 NaN | [sd1](./session_drift1/closure.md) · [p1](./session_drift1/reports/sd1_p1_session.md) · [p2](./session_drift1/reports/sd1_p2_premium.md) |
| L-RL1-01 | 規則庫高 TF replay（零訓練、零 frozen；20 臂 × 4h / 1D / 1W × U9，統計窗 2020–24）：**(a) 同一規則 15min 死、4h–1D 活是 timeframe 問題**——zz / TSMOM / Donchian 於 4h–1D maker Sharpe 0.9–2.2、年 4–5/5、幣 8–9/9、p ≤ 0.005（L-S6-01 限定 15min 正確）；**(b) 但全是 W1 同一口井**——19 格 econ 臂與 W1 對齊後 corr 0.29–0.76、**最差 5% 日共現 3.5–11×**（相關低如 tsmom_long(5)@4h corr 0.04 仍共現 3.5×）→ 冗餘；**(c) 反轉在價格內所有 TF 關閉**——sr_bounce 1D Sharpe 1.61 但 null p95 1.63（94% 多頭曝險隨機對齊水位）、K 線四族 4h/1D 淨負、1-bar 反轉每 bar 換手淨負、Bollinger 全負；**(d) 1W tsmom(5)/(20)** p 0.002 過 α 0.004、corr 0.31/0.18、13 週零重疊，形式過 indep 但鄰參數 tsmom(10) p 0.078 與鄰 TF 未過 → 孤立峰不立案（週級尾部功效低）；**立案 0/60**；**儀器：W1 段損益歸屬 ts+1 日**，標決策日把相關壓成 0.05–0.18（初跑假獨立 2/60）——「與 W1 獨立」宣稱先做 lag 掃描，尾部共現為主判準 | [rl1](./rulelib_htf1/closure.md) · [p1](./rulelib_htf1/reports/rl1_p1_replay.md) |
| L-RL1-02 | kline_freq × lookback 二維網格（rulelib P4，零訓練、預註冊；U9 1min→{1min,15m,1h,4h,1D} × {42,168,672}h + 對角線 + MACD 固定/縮放，40 cells）：**時鐘不變性由核的邊緣權重決定，不由時鐘決定**——同 168h 記憶，矩形核 sign(r_L) 於 1min gross 0.62 / legs 4992（4h 的 16×）、4h 1.39、1D 0.93（=00:00 UTC 相位，相位極差 0.5 ≈ null 帶寬）；EMA 差核縮放至 168h 於 1min→4h gross 1.27–1.33、legs 恆 99–100 逐位不變 → TSMOM「4h 甜蜜點」是核的假象、短記憶品質由抖動主導（42h 列 −0.46→0.82 單調）；固定 bar 參數跨圖 = P3 小時軸 1440× 縮放投影（對角線峰 4h、1min −2.55、1D 落 null；「MACD 以日線為主」= (12,26,9)×24h 恰落高原）；1h MACD cross(12,26,9) 形式獨立為孤立峰；立案 0/40；對 W1：4h/24h 矩形核安全，更快執行時鐘須換平滑核（well_clock1 已證無需） | [closure](./rulelib_htf1/closure.md) · [p4](./rulelib_htf1/reports/rl1_p4_freqgrid.md) |
| L-RL1-03 | 常規指標參數核假設（rulelib P5，零訓練、預註冊；RSI(14) / Bollinger(20,2) 常規 bar 參數 × {1min,15m,1h,4h,1D} + 縮放至 168h，40 cells）：**(a) 常規參數存活 = L* 落高原**——1D L* 312–432h、4h 56–76h 過 econ（maker 1.03–1.28、全冗餘），1h 以下 L* ≤ 18h 全不過；**(b) 「常規參數 = 時鐘不敏感核」推翻**——RSI（報酬 EMA）/ SMA 距離縮放至 168h 於 1min legs 4698 / 4238、gross 0.31 / 0.33 = 矩形核同級；**時鐘不變性只有兩條路：零延遲權重 ≈ 0 的核（價格 EMA 差 / MACD，w(0)/max ≈ 4e-4）或遲滯死區（布林突破縮放後五週期 1.3–1.5、legs 60–82 不變）**；修正 L-RL1-02「核邊緣」為「零延遲權重」；散戶反轉方向 0/10（1min gross +4 為微結構反轉、maker 即負；1h 以上 gross 負、corr(W1) −0.4～−0.7）；對 W1：agree720 + keep 已具遲滯，快時鐘執行優先加遲滯而非換核；立案 0/40 | [closure](./rulelib_htf1/closure.md) · [p5](./rulelib_htf1/reports/rl1_p5_retail_kernel.md) |
| L-RL1-04 | regime × 橫斷面排名（rulelib P6，零訓練、預註冊；文章規則第四條，64 cells，indep gate 從嚴 corr < 0.3）：**(a) 文章規則可完全分解**——`corr(A,C) = 0.81–0.90`、β 1.02–1.45 ⇒ 八至九成是「跟著市場方向持有」（= W1 載體，corr 0.36–0.77、最差 5% 日共現 **5.7–11.2×**），扣掉 regime 腿後 `corr(D,B) = 0.81–0.93` ⇒ 殘差就是純橫斷面動量，沒有第三成分；**(b) 橫斷面市場中性成本殺不死**（B econ 7/12、maker ≤ 1.64、**taker 仍 1.37–1.53**；legs 85–214/yr 只吃 0.4–1.1%/yr vs gross 37–73%/yr）——與 L-CA01 的 breakeven 2.5 bps 互補（差別在 universe 寬度與每腿 gross 厚度），但共現 2.6–5.5× ⇒ 分散來源不合格（同 L-PD01）；**(c) 儀器：最差 5% 日共現比在 2.0 門檻附近不可解析**——五年 dev 的 5% 尾部僅 ~90 天，同序列同 β 只換統計窗起點就從 1.98 擺到 2.82（七起點全距 0.74–2.82），唯一過 indep gate 的格（1D D 168/720/k2，共現 1.978）因此判門檻噪音，另配四條複核：孤立峰、**corr 腿對 β 中性腿是構造恆等式**（D ⊥ C 且 corr(C,W1)=0.78 ⇒ corr(D,W1)≈0 不是發現）、lag −3…+3 |corr| ≤ 0.08、可交易的 expanding-β 版共現升至 3.33；**[1.5, 2.5] 的共現讀數必須配起點掃描 + 最差 10% 日第二口徑**（P1 的 3.5–11× 遠在帶外，既有結論不受影響）；立案 0/64 | [closure](./rulelib_htf1/closure.md) · [p6](./rulelib_htf1/reports/rl1_p6_csregime.md) |
| L-RL1-05 | 成交量調變趨勢臂（rulelib P7，零訓練、預註冊；34 cells × {4h,1D}，指標軸最後一塊）：**(a) 成交量核 = 價格核的重加權**——obv_slope / vwap_dist / vw_mom 隨 L 168→720h 單調變好（1D obv 0.80→1.07→1.87、vw_mom 1.07→1.53→1.88），與 P3 的 60–800h 高原、L-RL1-02「L* 是作用變數」逐字同形；全表最高 vw_mom(720h)（4h 1.93 / 1D 1.88，遠高於純價格 REF 1.30 / 0.89）corr(W1) 0.40 / 0.31 但共現 6.8 / 8.6× → **econ 10/32、indep 0/32（corr < 0.3 與 < 0.5 兩口徑皆 0）、立案 0/34**；cmf(20)@1D corr 0.277 為全表最低卻共現 7.25×（「Pearson 低、左尾同步」第三例）；**(b) 預測外：趨勢報酬集中在高成交量 bar，且不是波動度代理**——tsmom(168h) 在成交量 z 中位數高半邊 gross Sharpe 1.406（4h）/ 0.956（1D）vs 低半邊 0.662 / 0.217（Δ +0.74 / +0.73，每單位曝險年化 gross 144%/42%、92%/17%），改用已實現波動 z 分半只給 +0.195（p 0.267）與 −0.251（p 0.630）、corr(volz, rvz) 僅 0.11–0.20；**但不可變現**（gate 後對同 warmup REF 為 −0.37 / +0.04 maker，丟半曝險且 4h 換手翻倍）且 gate-shift null p 0.030–0.033 不過家族修正 ⇒ open thread 非載體；**(c) 儀器：ΔSharpe 對照的 baseline 必須與被比較臂共用 warmup**——volume z 的 240-bar 視窗在 1D = 240 天，把 SOL/AVAX 起算推遲 8 個月，同一個「Δ vs REF」在未對齊 / 對齊下差 0.08（+0.064 vs +0.141）；**指標軸（核 × 方向 × 遲滯 × 成交量）於 4h–1D 完整收口** | [closure](./rulelib_htf1/closure.md) · [p7](./rulelib_htf1/reports/rl1_p7_volume.md) |
| L-RL1-06 | 成交量條件性的預註冊複驗（rulelib P8，零訓練；70 cells，P7 open thread 收口）：**(a) 條件性符號普遍、顯著性不足**——volume_z 中位數分半的 Δ gross Sharpe 於 5 載體 × 2 TF **10/10 為正**、中位數 **+0.846**，但**遮罩 shift null 的 p95 高達 0.54–0.78**（隨機對齊一個 50% 遮罩本身就造得出大的 Sharpe 差），只有 2/10 過預註冊 α = 0.005；落後 30 bar 的 placebo 中位數轉 **−0.350**（1/10 為正）⇒ 效果是當期的；**(b) 特異性收窄**——240-bar 已實現波動對照是乾淨 null（−0.123），但 **|1-bar 報酬| z 給 +0.546 / 8-10 為正** ⇒ L-RL1-05 的「不是波動度代理」改寫為「不是**長視窗**已實現波動的代理，但與當根 bar 的活動量高度可互換」；核形狀排序推翻（EMA 差核 1.094 > 遲滯 0.916 > 矩形 0.804）；**(c) 機制 = 賠率不對稱不是方向準確度**——高/低半邊命中率 49.3% vs 49.3%（平均差 **+0.23 pp**）、|r| 比 1.35–1.42；**Sharpe 對尺度不變 ⇒ 純幅度會抵銷**，命中率持平而 Sharpe 差 2.1× 只能由賠率解釋（趨勢族本來就靠賠率、命中率 < 50%）；**(d) 可變現性只活在 maker 成本域**——always-in `lin03` 傾斜於 4h **2/30 過 α_H = 0.00167**（tsmom336 +0.082、macd_ema168 +0.145，整欄五載體全正 p ≤ 0.010）但換手 2.2–4.5× 使 **Δtaker 五格全負（−0.057～−0.156）**、**1D 整欄 null**（p 0.16–0.41）、corr(W1) 0.40–0.68 ⇒ 立案 0/70；重開條件 = W1 成本確定落 maker 域 **且** 改 4h 決策時鐘（L-S6M-01 / L-WC1-01 皆否定）；**儀器：50% 遮罩的分半統計量必須配遮罩 shift null 與落後版 placebo**，用「Δ > 0」或「Δ > 載體 null p95」判定會把噪音當訊號 | [closure](./rulelib_htf1/closure.md) · [p8](./rulelib_htf1/reports/rl1_p8_volcond.md) |
| L-S6M-01 | S6 規則臂 maker 重放（零訓練、零 frozen；BTC 15min 10 臂 × {T, Mfb15/60, Mcx15/60}，1-min 高低價穿越成交模擬，統計窗 2020–24）：**maker 不是免費的 5 bps**——被動成交率 87–91%（τ=15）但成交分鐘價格平均已逆向：K 線反轉族 −3.7～−4.5 bps、sr 族 −5.3、donch/zz −6.7～−7.9 bps ⇒ 有效成本 7–10 bps 回到 taker 水位；十臂在五種模型下全負且 T→Mfb ΔSharpe 在 ±0.2 內（hammer −1.04→−0.89、donch_N20 −3.48→−3.55、sr_bounce −13.6→−12.6）；U9 延伸只有曝險 0.8% 的 kline_star 符合條件且 9 幣 2 正 → **gate 0/20、L-S6-01 於 maker 座標維持、費率等級重開條件用盡**；R-L201 maker 鏈能雙正是因為 W1 訊號慢可等 4h，15min 訊號等不起；方法學：短 TF 執行宣稱一律用 1-min 穿越判定模擬成交，禁止以費率常數替換 | [s6m](./s6_maker1/closure.md) · [p1](./s6_maker1/reports/s6m_p1_replay.md) |
| L-W1R1-01 | W1 段級 meta-label × 1-min 殘差 gate（零訓練、零 frozen；wg12 骨架逐字，C6 八欄 100% 覆蓋 / staleness 0）：C6 Δ 中位 y_net **−0.0057**、cs24 −0.0025、vs5 **−0.0104**（folds_pass 0/9），**三個 label 都低於六欄 iid 高斯噪音錨 N0（+0.004 / +0.000 / +0.003）**；植入控制 flat +0.30～+0.42、plant +0.007～+0.027 與 N0 同級 → 儀器有力；P-3「1-min RV 對 vs5 ≥ +0.01」反預測（K1 的 sigma_ratio / 日線 vol 已飽和，高頻 vol 只付稀釋稅）⇒ **決策時刻的 1-min 觀測對 24h 段級決策（含 vol 狀態）零邊際**，與 L-V5G01 / L-AA01 同構；配合 L-WSAT1-01（段內時點）把「W1 + 1-min 殘差」兩格全關 | [w1r1](./w1_resid1/closure.md) · [summary](./w1_resid1/reports/p1_main/summary.tsv) |
| L-WSW1-01 | 波段物件井（零訓練、零 frozen；4h U9 2020–24；標籤 S_t = t 內以 c=14 bps 為單位、反向停損前到達的最大 n，對稱 bracket 變現；P0 KM–NA hazard × 7 日 block 替身、P2 25 頭 HGB × 臂 F/H × 消融 × LOSO × 替身 300 × 1-min 複核）：**(a) 成本尺度標籤必須配時鐘**——c=14 bps 對 4h bar（中位 range 158–205 bps）是噪音：bracket 首 bar 100% 觸發、S_t 對 t 逐位不變、AUC 0.57–0.63 學的只是單 bar range，13/15 格勝替身但 BTC/ETH 全負＝「賠得比隨機少」；**(b) 波段位置無母體結構**——zigzag θ∈{2,3,5}c 運行狀態的幅度 / 時間 hazard 於 BTC/ETH × θ 六格全落替身帶（U9 27/27），+P 增量 ≯ +S ≈ 噪音錨；iid 對照示 4h leg 比無記憶短（9/9 幣）但全在 7 日 block 內（儀器：null block 必須短於 leg 尺度）；**(c) 對稱 bracket 確不帶 W1 載體**（補充軌 u8=112 bps：corr 0.04–0.08、尾部共現 ≤1.1×，與 L-RL1-01 趨勢規則 3.5–11× 對比）但可學的只有短視界 vol（t=4h AUC 0.78、t≥72h 0.52–0.55）、變現後＝順勢突破持有 7–14 天、2023 占 85–100%、疊加 ΔSharpe +0.00～+0.18 CI 含 0 → 不立案；**(d) 非預登記補充軌過 gate 只能生成 open thread**（u8 × t∈{168,336}h × n∈{5,8} 預登記複驗待裁決）；臂 H 視界選擇於 u8 三折皆勝臂 F train-選格（P-3 反預測）但同樣單年集中 | [wsw1](./well_swing1/closure.md) · [p2](./well_swing1/reports/wsw1_p2_probe.md) |
| L-WV1-01 | 短視界 vol 前線井（零訓練、零 frozen；4h / 1h 時鐘 U9 2020–24；目標 log RV_fwd（1-min）+ range ≥ trailing 中位；階梯 L0 persistence / L1 HAR-RV(w∈{20…240}) / L2 HGB 金字塔 + 子臂 +1m / +ivrv / N0 / PLANT / L3 DVOL √t；載體 = OCO 雙向限價 C(1±g)、TP 回 C、停損 2g、1-min 穿越；三 gate 同框；spec 3b67bf0）GateFail@P2：**(a) 4h vol 的可學增量在 1-min 子小時 RV**——L2+1m 對 HAR-full ΔQLIKE +0.001～+0.038 / ΔAUC +0.015～+0.033 六格全正（錨 ≤0.003），L2 金字塔本身 ≈ HAR（符號不一）、+ivrv ≤ 錨；與 L-W1R1-01 互補：1-min 觀測只對 ≤4h vol 有價值、對 24h 段級零邊際；**(b) HAR 三 lag（t / 24h / w=20 bars）是價格內 vol 預測骨幹**——slide_window 越長 QLIKE 單調越差、HAR-full ≈ 最差單 w；**(c) DVOL 隱含於 4h 輸給任何 trailing 量（AUC 0.57–0.59）、24h 相對排序 ≈ HAR（0.62–0.65）**——市場隱含無價格內之外的資訊（呼應 L-WG12-01），30 日 VRP 使 OLS 校準版更差；**(d) 短 vol 反向 bracket 不可變現**——21/21 格無條件 BTC/ETH 淨負 −3～−18 bps/筆、gross ≈ 0、虧損 = 成本幾何（TP 只 11–35%、到期 taker 腿 50–84%）、逆選擇僅 −1.4～+0.6（限價遠離 touch）、單側 fade-trend 再差 6.5 bps、真實路徑勝替身只讓虧損變小；三 gate 0/45、預測 gate ≈ N0 ≈ 隨機；**(e) 低 trailing vol 狀態是短 vol 載體的反選擇**——level-matched 狀態 gate 135 格折 78% 低於隨機中位、2% 超 p95（低 vol → g 小 → 成交多停損多 = vol 均值回升），預測 gate 勝狀態 gate（CI 排除 0 於 24/45）只是把反選擇修回隨機；1h 時鐘預測面不優（ΔAUC −0.004）、經濟面 net 更差；方法學：(i) HGB 回歸對 iid 噪音錨近乎免疫（≤0.002）→ ΔQLIKE 宣稱配 BTC/ETH × 折符號一致；(ii) 4h H/L 會計對「回到 C」限價 TP 是幻影（樂觀偏誤 −36～−237 bps），bracket 替身層須保守會計 + 真實路徑偏誤校正；(iii) trailing-vol 分位規則必配同數量隨機 null，vol 聚集 ≠ 可用；(iv) log(0) 平坦視窗先轉 NaN 否則植入控制靜默失效 | [wv1](./well_vol1/closure.md) · [p0](./well_vol1/reports/wv1_p0_audit.md) · [p2](./well_vol1/reports/wv1_p2_gate.md) |
| L-WTS1-01 | 趨勢 × 冷 / 熱時段 × 6b he / mfe 順勢井（零訓練、零 frozen；U9 1-min 2020–24；方向 = 已收盤 4h bar 的 T168 / agree720、只順勢進 15min donch / zz 觸發、he_W60 / he_W300 / k×ATR15 tp1 / tp2、mfe_W300 未來定義天花板；hot / cold = 逐幣 trailing 60 日小時成交量前 / 後 8 小時；spec d5d2a36）GateFail@P1：**(a) 趨勢方向在 1–5 h 尺度是止損不是獲利**——順勢 − 逆勢 Δ gross Sharpe +1.1～+1.5（he_W300，趨勢 placebo N1 p 0.003–0.015、12/16 he cells > 0），但差額全在逆勢子集每筆 −13 bps，順勢子集 gross −5～+2 bps/筆（he_W300）、+3～+4.5（he_W60 cold）= 每腿損益兩平 1.6–2.2 bps < maker 2；taker 後每筆 −10～−20 bps、36 cells taker Sharpe −0.9～−4.0、maker ≤ +0.05 → econ 0/36；與 wsat1 PB− / L-AA01 同構：方向已知時可辨識的是壞路徑；**(b) 冷 / 熱時段只改變波動與逆勢虧損幅度**——hot 12–17 UTC 15min 突破雙向 fade（順 −2～−3 / 逆 −1～−2 bps @1h）、cold 01–08 UTC 1h 延續 +3～+14 bps，he_W60 cold − hot gross 9/10 (src, 年) 同號、N2 旋轉 null 兩側 p 0.003–0.062，但加成本後 Δ 18/18 落 null、無 cell 因時段翻正；volume-defined cold 混入 20–23 UTC 反轉小時（−6～−9 bps）稀釋；**(c) mfe 只是天花板**——mfe_W300 146–168 bps/筆（hit 94–95%），可執行 k×ATR TP 代理 capture ≈ 0 且劣於固定時間出場 16/16（截右尾留左尾，wv1 (d) 同構）；**(d) 時段內順勢持有 sess_open** taker −2.5～−4.0 / maker −0.05～−1.0 vs all-day 4h 持有 taker +1.02 / +1.46（sd1 E2 第二次複現：拉短持有只加腿數）；corr(W1) 0.04–0.27 但最差 5% 日共現 1.8–4.2×、疊加 ΔSharpe 全負；open thread（不立案、post-hoc 選小時、maker-only）：ASIA 01–08 × donch he_W60 順勢 gross +9～+10 bps、maker Sharpe 1.14、5/5 年、8/9 幣、**taker −1.0**，重開條件 = `s6m_engine.py` 1-min maker 引擎預註冊複驗且 taker ≥ 0（L-S6M-01 預測逆選擇 −4～−8 吃掉大半）；**(e) P2 標籤層補格（用戶原設計）：6b 好 / 壞觸發標籤（① R ≥ n×14 bp、② MAE ≤ κR、③ L_min；108 arms × 5 趨勢 T168 / T336 / T720 / Tagree / Tmacd168、engulf 加回）下趨勢 gate 的 Δbad 過 α 165/540 但全在 −0.4～−1.9 pp**（bad% 基準 69–83%、N1 p05 −0.33/−0.48）、只動 ①成本不動 ②潔淨度（|Δ| ≤ 0.3）、engulf 0/180、Tagree 最強但保留率 0.31、336/720h 高原優勢不轉移到 1–5 h 過濾 ⇒ **趨勢的價值住在逆勢 −13 → 0 bps 區段，以成本倍數 B ≥ 28 bps 切好壞的標籤看不到它**——「減少壞事件」在 6b 定義下只剩 1–2 pp；儀器：(i) 趨勢過濾器的 null 用「重選子集」的 placebo 趨勢 shift（交易固定、只換選哪些），與 he 固定相位規則相容（L-WSAT1-01 (c) 例外條件成立）；(ii) 跨幣拼接流上的貪婪 claim 必加幣別位移，否則 claim 跨幣只剩第一個幣（本井首跑即中） | [wts1](./well_trendsess1/closure.md) · [p1](./well_trendsess1/reports/wts1_p1_trendsess.md) · [supp](./well_trendsess1/reports/wts1_p1_supp.md) |
| L-WBR1-01 | 修儀器重測 BC × raw-vs-feature 可分性 × break-even 篩子（well_bcretest1；零 frozen；P1 零訓練、P2 3M 步一次；spec 217d77a）：**(a) 6b 好 / 壞觸發在進場點的全部可分性 = 當下 vol 水位**——v5 139 維 vs 單一 ATR15 標量 Δ +0.003（48 cells 帶內）、σ 標準化的 raw 走勢形狀 AUC 0.50–0.51、補回 log σ₂₄₀ + ATR15 後 raw ≈ FEAT ≈ VOL、COMB 無互補；種植標籤（Y = X 的確定函數）證 φ 對位置 / 動量 / 相對 vol 無損（≥ 0.96）、對絕對 vol 水位 0.87 / 3 根實體 0.91 / 15 根影線不對稱 0.85 有損 0.09–0.13 ⇒ **φ 有損但丟的與 Y_6b 無關**（I(Y;X) ≈ I(Y;F) 與「X ⊋ F」同時成立的唯一解）；**(b) 克隆率 = 起點記憶，隨機起點後 ≈ chance**——固定起點下 π 學到 π(a|t)，前 50k ρ 25.8 / 11.4 → 隨機起點 0.6–1.7、train 10 窗 recall@3 / chance 中位 0.78–1.06（> null ≤ 2/10）、valid 0.88–1.11、配對延遲無相位；這是 (a) 的必然後果：I(Y;φ(X)) ≈ I(Y;vol) ⇒ π(a|φ(X)) 只能學 P(a|vol)；L-S5-03 / L-S6B-02「教得會」最終讀法 = **背得起、學不會**；**(c) 經濟三口徑不動**——ladder-argmax −60.6 vs ref −63.8、median 總損益 −15.0k vs −15.6k（L-AU1-01 破產下限復現）、破產 17/18 兩邊；Best-artifact 的「改善 6.7×」= ref 選到破產 ckpt 的選擇假象；eval `initial_balance` = 10,000 ⇒ Best `2955` = −70 %；**(d) 儀器**：raw 視窗以 trailing σ 正規化會拿掉唯一預測量（scale 必須當標量加回，否則誤讀「工程特徵加值」）；克隆率標準儀 = `s6b_transition_timing --train-windows --shift-null`（六類轉換 recall@n 配 chance + circular-shift null + 多窗）；`run.random_episode_start` 為 6b / S5 家族後續 BC / DQfD 訓練建議預設（見 §B）；**(e) P3 產出 P-ECON-01**（`_common.md` §3.2）：W > W\* = 2c/(μ−h)，五口短單井死因統一為型 (i) μ > 0 但 W < W\* / 型 (ii) μ ≤ h | [wbr1](./well_bcretest1/closure.md) · [p1](./well_bcretest1/reports/wbr1_p1_sep.md) · [p2](./well_bcretest1/reports/wbr1_p2_bc_retest.md) |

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
| 45 | `xasset_daily_attention` | 09-04 | 結案 GateFail@P2：L-XDA01 跨標的 attention+總經 conditioning 日線配置層全 null（24 格點）、三消融零增量；P2 正控制證明架構有力→觀測無訊號；P3/P4 未進 |
| 46 | `well_gen6` | 09-04 | 結案 PIT universe 軸：U9 倖存者成分 ~0.35 Sharpe（2021）、廣度=容量非 Sharpe、tail/young 不成井、封存窗全 ≤ null（L-WG6-01）；PIT_top40×overlay 裁決降為記錄件；W1 live 期望改以 PIT 池為準 |
| 47 | `ssl_pretrain_probe` | 09-04 | 結案 GateFail@P1：自監督預訓練（S1/S2/S3）凍結探針 15 格點全 null、C 同級、P3 可學性全過→觀測無訊號（L-SSL01）；S3 方向 aux 深負=自信錯誤轉移；價格內表徵層收口 |
| 48 | `well_gen7` | 09-07 | 結案 GateFail@P2：vol 狀態 label（vs5/rev24/rev72）統計過 Go 但 W1 sizing / 模型棄權皆 ≤ null、旗標與 S1 嵌入零邊際（L-WG7-01）；FOMC D−1..D0 日曆棄權 +0.431 過 gate = 記錄件複現（regime 掛鉤，live-forward 候選） |
| 49 | `well_gen8` | 09-07 | 結案 GateFail@P2：棄權 meta-label 一般化（y_net/y_mag × K0/K1/K2）——y_net 不可學、y_mag 棄權於 W1v2 過 gate 但 W1v2_full 全 ≤ null = 重做 keep（L-WG8-01）；MSP top 1% 為最好段；副產物 wg2 keep dev 邊際對折界 / seed 脆弱 → live keep vs no-keep 並列監測待裁決 |
| 50 | `well_gen9` | 09-07 | 結案 GateFail@P2：止損柵欄 first-passage meta-label（sl_hit 24h/−1.5σ_d × A / A-path × W1v2_full）——P1 路徑臂統計過 Go（AUC 0.64、weekend + hl_ratio）但 P 頂十分位 = 損益最高段，棄權 / sizing 21/21 ≤ null、機械止損零增量（L-WG9-01）；W1 段級第二模型三目標全收口；下一井 path-signature |
| 51 | `well_gen10` | 09-07 | 結案 GateFail@P1：path/log-signature 編碼 × 關係型標籤（cs24 / ll24 / csrank24）三臂全 ≤ null、植入 Lévy-area 結構 signature 可解（編碼有力、觀測無訊號）（L-WG10-01）；價格內編碼軸對關係型標籤收口；下一井 (d) 多尺度一致 |
| 52 | `well_gen11` | 09-07 | 結案 GateFail@P2：多 horizon 符號投票取代 agree720——vote @full −0.003、unanimity 容量換 Sharpe、band(336∧720) +0.267 過 gate 但鄰域 240/480/960 全敗 = 孤立峰不立案（L-WG11-01）；北極星生成清單 (a)–(d) 全測畢，價格內模態窮盡 → 議新 observation 模態 |
| 53 | `well_clock1` | 09-08 | 結案全 null：兩時鐘井——W1 決策時刻分鐘級相位 ±240 min 平坦、執行延遲 −0.006 bps/h、事件可辨識 ≤ null（Q_A 過 Go = onset 選擇機械效應）、事件驅動時鐘 ≤ 更新過程 null（epoch 單位反破壞 W1）→ 1-min 於方向層收口（L-WC1-01）；前進 = well_gen12 新模態 gate |
| 54 | `well_gen12` | 09-08 | 結案 GateFail@P1：五免費價格外模態（DVOL / COT / 穩定幣 / 鏈上 / Vision 簿深）於 W1 段級 y_net / cs24 12 格 0 格 ≥ +0.005、慢頻模態負邊際 regime 代理（噪音錨 ≈ 0）、強平 snapshot 不可得（L-WG12-01）；免費模態域兩尺度關閉 → 待裁決：付費事件級模態採購 / live-forward |
| 55 | `well_session1` | 09-08 | 結案：時段軸三尺度全關（L-WS1-01）——P1 W1 六相位執行成本跨度 0.2552 bps 落 null 內、日內簿深振幅僅 1.06×、逐幣衝擊差 73×（升格記錄件 R-WS1-01 容量欄）；P3 極值時刻可定位（2.30×）但 71 % 是 vol 時鐘、幅度不可分；P4 六相位極差 0.240 < shuffled-sign p95 0.711；**P2 唯一 Keep**：n=8 密度 868–980 落入 510–1200 帶 ＝ 密度洞是格點洞非結構洞（具名 open thread）；新事實：簿深時鐘跟美國、極值時鐘釘 UTC |
| 56 | `well_cap1` | 09-09 | 結案（三軌）：**R** R-WS1-01 標記不進 live（已完成，3/3 文字確認）；**I** 注入軸關閉強化版——§9.5 增臂條款用盡，唯一落帶格點 `demo_he_n8_c40`（密度 940，單變因 n:3→8）**EARLY_STOP 75/75（錨 72/75）、net −231.16、gate 0/75**，且**密度單調律不可跨家族外推**（實得 4.8× 差於內插）→ ws1 P2 open thread 關閉；**S** 容量座標收口（L-WC1X-01）——前緣外推 12× 但 **CAPflat liquidity-blind 對照給同樣結果 ⇒ 流動性資訊邊際 ≈ 0**、LW 輸等權（集中度機制）、S2 疊加為負、S3 不開 |

| 57 | `label_hygiene1` | 09-10 | 結案：潔淨度（κ）標籤層診斷（L-LH1-01）——5 個預登記預測 1 成立 4 推翻；**「n 高教材乾淨」＝100% 分母效應**（絕對 MAE 不隨 n 改善、凍結絕對帶則 good% 反降）；κ′B 變體於同密度 Jaccard 0.947 ⇒ κ 只剩 5% 自由度；active-0 佔 3% bar 且隨 n 下降（真正變的是曝險）；時段軸 0/3 超 vol 替身；**⚠ 4.8× 主因是選模口徑混用 + 內插跨 (Δ,W)，L-S6B-02 的 1.76× 撤回**；不構成重開格點條件 |
| 58 | `audit1` | 09-10 | 結案（兩軌稽核，零訓練）：**L** 22 臂密度–經濟重估（L-AU1-01）——`stage5_g3.md` 正文只敘述 3 個臂但凍結 TSV 有 17 個，且其中一對逐 bit 同政策 ⇒ 池 21；**L-LH1-01 的「四臂共線 CV 0.08 + n8 離群 2.1×」不複現**（16 臂 CV 0.545、Track I 僅 5.7 % 落帶外）；真機制＝**破產下限**（總損益 CV 0.041、bps/day 95.7–99.8 % 由 1/cover 解釋）；虧損通道為存活混淆、n:3→8 因 bc_weight clip 邊界非單變因；**C** 時鐘檢定功效稽核——placebo lag=0 即合格證，bookDepth / 極值皆過（**L-WS1-01 不需降級**）、標籤不過，且 C3 放大母體顯示 `amp_excess` 0/64 ≥ 1.5 ⇒ **標籤時鐘軸收口：沒有東西可解析** |
| 59 | `well_sat1` | 09-14 | 結案 GateFail@P1（零訓練）：W1 核心 + 段內固定規則衛星 84 cells（PB/BO ± × 1min–4h × k×ATR）經濟 gate 0/84（L-WSAT1-01）——1/5min net 全負、加碼臂 timing excess 全負（回檔→續跌，W1 方向條件性）、BO+ 2–4h 淨正純漂移、減碼臂統計活/經濟死；儀器教訓：circular-shift null 對路徑相依規則有偏（假 gate 14/84），改替身重跑 null；衛星軸關閉 |
| 60 | `well_carry1` | 09-14 | 結案（零訓練）：funding 不能當方向（A 臂 0/16，做空正費率＝逆勢）、能當收入（現貨對沖 B1 τ=1.5 +12.2%/yr、Sharpe 7.6、MDD −0.8%、與 W1 相關 +0.07）＝ saga 首個非方向獨立正載體 **R-CR1-01 候選記錄件**（yield 非 alpha；資本 ×2、保證金/對手風險未模擬；frozen 未讀；**用戶 2026-09-15 裁決：標記、暫不進 live**）（L-CR1-01） |
| 61 | `session_drift1` | 09-14 | 結案 GateFail（零訓練）：美國時段無方向漂移（US −0.09/+0.42 bps/h 落兩種 null、LATE 最高、NY 版無差）、時段策略每日兩腿殺死（E1 −17%/−5%、E2 Sharpe 1.02→0.64）、Coinbase premium→r1h IC +0.023 五年同號但 < 0.03；時段軸四尺度關閉（L-SD1-01） |
| 62 | `rulelib_htf1` | 09-15 | 結案（零訓練）：規則庫 4h/1D/1W 60 cells——趨勢/突破於 4h–1D econ 21/60 但全是 W1 同載體（尾部共現 3.5–11×）、反轉 0/18、1W 兩格孤立峰 → 立案 0/60；儀器：W1 日損益須標 ts+1 日（L-RL1-01）；**09-16 P2 補格 MACD 家族 18 cells（zero / cross / 零軸分級 gated）econ 11/18、立案 0/18、文章規則 gated 最高 1.83 但 = agree720 同構冗餘；P3 甜蜜點 56 cells：lookback 60–800h 高原、快 MACD 差因 L*=40h 落反轉區、W1 168h 在高原快側（336/720h dev +0.45，不改 L，慢載體 shadow）；P4 kline_freq×lookback 40 cells 預註冊：時鐘不變性由核邊緣權重決定（L-RL1-02），立案 0/40；P5 RSI/Bollinger 常規參數 40 cells 預註冊：落高原成立、時鐘不敏感推翻，不變性兩條路 = 零延遲權重 ≈ 0 或遲滯（L-RL1-03），立案 0/40**；**09-17 P6 regime × 橫斷面 64 cells 預註冊：文章規則 = 八成 regime 腿 + 純橫斷面殘差（corr(A,C) 0.81–0.90、corr(D,B) 0.81–0.93），B 市場中性成本殺不死但尾部共現 2.6–5.5× 冗餘，唯一過 gate 格為門檻噪音 → 尾部共現在 2.0 附近不可解析（L-RL1-04），立案 0/64**；**09-17 P7 成交量 34 cells 預註冊：成交量核 = 價格核重加權（indep 0/32），預測外的高成交量條件性 Δ gross +0.73 兩 TF 一致且非 vol 代理但不可變現 → 指標軸完整收口（L-RL1-05），立案 0/34；P 系列合計 312 cells、立案 0**；**09-17 P8 條件性預註冊複驗 70 cells：符號 10/10 但 p<0.005 僅 2/10、機制 = 賠率不對稱非方向、加權 2/30 過 α_H 但 taker 全負且 1D null → open thread 收掉（L-RL1-06），立案 0/70；P1–P8 合計 382 cells、立案 0、七次形式過 gate 全被複核駁回** |
| 63 | `s6_maker1` | 09-15 | 結案 GateFail 0/20（零訓練）：S6 15min 規則臂在 maker 成交模型下全負——成交率 87–91% 但逆選擇 4–8 bps 吃光費率節省，有效成本 ≈ taker；L-S6-01 維持、費率重開條件用盡（L-S6M-01） |
| 64 | `w1_resid1` | 09-15 | 結案 GateFail（零訓練）：W1 決策時刻 1-min 殘差八欄對 y_net / cs24 / vs5 邊際皆負且低於噪音錨（L-W1R1-01）；方案表第 7 項收口 |
| 65 | `well_swing1` | 09-15 | 結案 GateFail@P2（零訓練）：波段物件標籤（成本倍數強度 × t 期限結構）+ 對稱 bracket——主軌 c=14 bps 於 4h 退化為單 bar range、區塊 P hazard 全平坦、臂 F 0/15；補充軌 u8=112 bps 三格 BTC/ETH 形式獨立（corr <0.1）但疊加 CI 含 0、2023 集中 → open thread 不立案（L-WSW1-01） |
| 66 | `well_vol1` | 09-16 | 結案 GateFail@P2（零訓練）：短視界 vol 前線——P0 vol 可預測且增量在 1-min 子小時 RV（L2+1m > HAR > L0 > DVOL；HAR w=20 最佳）、P1 短 vol 反向 bracket 21/21 格無條件淨負（虧損 = 成本幾何）、P2 三 gate 0/45（預測 ≈ N0 ≈ 隨機、狀態 gate 劣於隨機 = 低 vol 反選擇）、1h 時鐘臂不優 → 載體收口（L-WV1-01） |
| 67 | `well_trendsess1` | 09-17 | 結案 GateFail@P1（零訓練）：168h 趨勢給方向、只順勢進 15min donch / zz、6b he / tp 出場（mfe 天花板）、volume-defined 冷 / 熱時段——econ 0/36、indep 0/36；順勢顯著優於逆勢與 placebo 趨勢（Δ gross +1.1～+1.5）但差額全在逆勢虧損、順勢 gross ≈ 0；冷熱 Δ taker 18/18 落 null、cold 1h 延續只在 gross（每腿兩平 < maker）；tp 劣於 he 16/16；sess_open < all-day 4h；open thread ASIA 01–08 he_W60 maker-only（taker −1.0）；**P2 標籤層補格（用戶原設計）：6b 好 / 壞觸發 × 5 趨勢 × 108 arms，Δbad 過 α 165/540 但全在 −0.4～−1.9 pp、只動 ①成本、engulf 0/180 → 成本倍數標籤看不到趨勢的 −13 → 0 bps 價值** → 方向已知的段內時段軸關閉（L-WTS1-01） |
| 68 | `well_bcretest1` | 09-18~21 | 結案 GateFail@P1+P2 / P3 Keep（P1 零訓練、P2 一次 3M 步）：raw-vs-feature 可分性——FEAT ≈ VOL（+0.003）、去 vol 的 raw 走勢 AUC ≈ 0.50、φ 有損（絕對 vol / 微結構 0.09–0.13）但丟的與 Y_6b 無關；隨機起點 BC 重測——轉換層 recall@3 ≈ 1× chance、起點記憶 ρ 25.8 → 1、經濟三口徑不動；P3 P-ECON-01 break-even 篩子入 `_common.md` §3.2（L-WBR1-01） |
| 45 (tw) | `tw_stock_xsec_daily` | 08-31~09-07 | 結案 NoGo：L-TWX01~09 台股日頻橫斷面 selector——訊號真（AUC .68/hit 2.6×）但 58.5 bps + 續抱 24h 曝險 + fold-2 regime 使無組態同時過 null/Q1/0050 24h；Study A′（1,189 檔）量出 universe 偏誤方向；曝險層/抗過擬合/混合池/xboard100 全無效；4 TEST 面已花，只剩前向 |
| 46 (tw) | `tw_stock_strong_move` | 09-08~09-09 | 結案 Converge（有條件）：L-TSM01~16 台股日線 H=20 動能尾部——G0 證 H=1 成本牆可靠拉長持有期攤掉、G1 雙載體 PASS（mom20 +34.4/Q1 +30.4、4/4 過雙 null、相對 0050 3/4）；G2 ML（precision 過 econ 不過）/ G2.5 棄權（24/24 反向）/ 盤中當沖普查（0/12、日內腿 −24.3 bps 且指標單調反向）三軸全關；**frozen 已花**（+117.2%/yr 過 null 但輸自己的 roll null、同期 0050 +51.8）→ 載體存活但 alpha 歸因未重現；交付 = 零參數 mom20 k=10 H=20 sticky |
| 47 (tw) | `tw_stock_board_pool` | 09-09~09-10 | 結案 NoGo：L-BP01~06 榜單當池 + 籌碼維度——recon 八個交易所實榜池無一贏 aprime（+34.4/對 null +24.2），最好的聯集 +28.8/+9.6，漲幅榜可執行率僅 0.399；新建 `chips.daily`（TWSE T86 + TPEx，3.48M 列/1,865 天/對帳 0 不符/池覆蓋 0.9950）G0 全過，但 G1 四臂預註冊 P-BP-01/04 失敗、02/03 成立——外資 +10.0 ≈ 隨機 null +10.2、投信 +1.3、籌碼×動能 +16.6 反而砍掉載體一半；死因=訊號 100% 落在 close→open 跳空（IC +0.105）而起點買不到；**未消耗任何乾淨面** |
| 48 (tw) | `tw_stock_daytrading_operator` | 09-10~09-11 | **量測完成、待前向**（L-OP01~07）：第一輪情報化——pilot 3 部 + y0000 10 部、字幕優先管線、y0000 四門檻 3/4（chunk 不變性 0.156 敗，T1 閘門）→ 不放量；帳本 35 條（未測 9 → H-OP-01/02/03、P-OP-01）。第二輪空方執行層量測（design 凍結 kill）——現沖鎖死費率有公開歷史（BFIF8U/TPEx，132k 筆、298 bps/日）；P-OP-01 鎖死率 **18.3%**（逐年 7–34%）、尾部 +600 bps、break-even 7.1% → 路線 A DEV −67 / 2025–26 −80、八年全負 **KILL**；路線 B 58.5 零滑價 +27.9/帶滑價 0/12；H-OP-02 breakdown 兩路線皆負且比隨機分鐘差 49 bps；H-OP-03 五箱全負 R29 死。順帶發現 `tw_daily.bars` 是還原價（L-OP07，`locked_at_1300` 跨軌 → aprime 池早年多剔 4–6%）。**空方兩條路線皆不可宣稱**；停放 T1 修法、43 部 ASR、chips.daily cron |
| 49 (tw) | `tw_stock_tristate` | 09-15~09-17 | **結案 NoGo（歷史面）**（L-TRI01~09）：handbook 205 部 → 帳本 94 條 → design 凍結三態決策 + 四個預註冊臂 + 11 條幅度預測。Phase 0 D1–D4 四組資料層全部落地（flags / daytrade / margin / theme，2018-11 起 + cron）；M0 時段剖面證多方日內腿九個 30 分子窗**全負**（最差 12:00–12:30，不是早盤）。**A1–A4 全死**：A1 四池臂在 58.5/38.0 兩檔皆未過 kill、狀態 S 不含選擇資訊（= L-TWX01 重述）；A2 十條線 net@43.5 全 ≤ 0（−44 ~ −64），「規則 − 續抱」+10~+20 過出場分鐘 null 但**同曝險 null 下 8/8 為負** → 紀律 = 縮短曝險；A3 三層（日層反向 11/11、路徑層無日內自相關、名字層唯一資訊 = 既有振幅池條件）；A4 `p_lock | A 轉觸發` 10.7%/11.1% > 7.1% → HB-08-11 已否證。預測記分 4 命中 / 3 部分 / 2 未測 / P-TS-09 混合。**未消耗任何乾淨面**；前向 F 未啟動；open thread = gainer-1300 跨軌重讀（L-TRI03） |
| 50 (tw) | `tw_stock_microstructure` | 09-17 | **本輪結案**（L-MIC01~03）：W001 個股期清點 GateFail（N/day 6.3–17.5、8/8 年 < 20、漂移愈負愈沒期貨；`futures.*` 三表 + cron 23:20）；W003 制度事件表 11 條只設計（E05 處置分盤 = L-TRI01 機制檢定最優先）；W002 Layer 1 地圖 267 格 / strong_test 107、鏡像結構；W004 監督式上界——日內腿 GateFail（比隨機更差、買最高波動）、隔夜腿可學但 = L-TWX01 同格子。**未消耗任何乾淨面**；open threads = W3 事件執行（E05 / E11 / E08 / E09）、隔夜 selector 38.0 檔前向 |

> 2026-09-21 整併註：`autoresearch` 與 `tw-daily` 兩線各自從 #45 起編號；tw-daily 列以 `(tw)` 標記以免混淆。本表自此凍結為歷史檔，campaign 索引改由 `campaign.yaml` 生成（見 Librarian 角色）。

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
| v5 未正規化 log σ 通道（wbr1 open thread） | 種植標籤證 φ 對**絕對 vol 水位**只保留 AUC 0.87（rolling z-score / percentile 把水位換成相對位置）、3 根實體 0.91、15 根影線 0.85；可修（保留一個未正規化 `log σ₂₄₀` 通道），但在 6b 標籤上無價值——只在找到以 vol 水位 / 微結構為載體的新 Y 時才值得開（先找水源再修漏水；L-WBR1-01） |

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
| **live 期望下修（wg6，2026-09-04）** | U9 dev 帳面含 ~0.35 Sharpe 倖存者成分（全在 2021）；live 期望以 PIT 池讀數為準：dev Sharpe_maker ≈ 0.98（sign）/1.10（overlay）、封存窗全池 ≤ null p95；PIT_top40×overlay 為記錄件非部署候選 | L-WG6-01 |
| **FOMC D−1..D0 日曆棄權 → W1 live 監測配方（shadow，2026-09-07 用戶裁決）** | dev Δ +0.431（W1v2 基準、> shuffled null p95 0.086）、ex-2021 +0.191、3/4 年、hike 段 −123 bps；記錄件同資料複現、regime 掛鉤、frozen 已消費 → **不進入 live-forward 倉位**，live 監測並列「實際 vs 若迴避」損益累積 OOS 讀數後再裁決 | L-WG7-01 |
| **meta-keep 脆弱性註記（wg8，2026-09-07）** | W1v2 配方中的 wg2 meta-keep dev Δ +0.27（w1v2 基準、mf）為年度折 × HGB seed 0 的一次實現：同程序 K=3 折 +0.05 ≤ null、正則化+校準讀出 ≈ 0、換 seed +0.05～+0.32（gate 3/5）；一般化第二模型對 W1v2_full 零增量 → **用戶裁決（2026-09-07）：live shadow 並列監測 keep vs no-keep（sig × agree × vol_size），只記錄不改倉位**，零新 frozen 讀取；校準+棄權井對 W1 段級收口 | L-WG8-01 |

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

live/paper 監測冠軍載體 → 擴 universe → 慢速第二載體（L≥720h）→ TRX 降權 → ~~point-in-time universe~~（wg6 結案：容量非 Sharpe、封存窗全 ≤ null；PIT_top40×overlay 用戶裁決 09-04 降為記錄件，L-WG6-01，[closure](./well_gen6/closure.md)）。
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

# ═══════════ edge_stack（三口井獨立性與疊加，meta-campaign，✅已收口）═══════════

> Campaign：`autoresearch/edge_stack/`（2026-08-31 一日三讀 D1/D2/D3 收口）｜跨井 meta 層，無自身 RL config。
> 井：W1=crypto_universal TSMOM、W2=cross_asset_alloc tilt、W3=R-CT01 maker-chain、W4=cross_asset_equity sleeve。
> 全程**零新 frozen 讀取**（D3 消費 L-FT01 已留存 tape）。spec：PROMPT_edge_stack.md（1434a43+8d571f5+4e04fed）。

## 一句話結論

**三井獨立性為真（ρ̄≈0、N_eff 3.08）但疊加無增益**——equal-risk 等權疊加三輪四組合（D1 W1+W2 0.241<0.298；D2 +W4 0.622<0.932；D3 +W3new −1.42<+0.29、四流同判）皆輸最佳單井；瓶頸=井的當期出水量異質（W3new 窗內 edge≈0、共同窗恰截 W1 強段），非相關性。權重法前提三輪未成立不重開；前進=北極星新井生成。

- **D1**：對帳 3/3 PASS；W3 tape 窗 2018-21 與 W1/W2 2024+ 零重疊→矩陣不可量測；W1×W2 −0.02/左尾 2.42× → [es_d1_read](./edge_stack/reports/es_d1_read.md)
- **D2**（路線 B）：對帳 7/7 PASS；**W4 與 W2 共享美股載體=非獨立井**（+0.23/+0.30、左尾 2.94×）；W4×W1 −0.09/0.78× 真去相關 → [es_d2_read](./edge_stack/reports/es_d2_read.md)
- **D3**（路線 A，用戶裁決 A+B）：對帳 16/16 PASS（trade 層錨）；三井 |ρ| 全 <0.2；**crypto-touching 對左尾一律 2.4–2.9× 超 null，equity 對乾淨**；P-ES-11/12 確認收口 → [es_d3_read](./edge_stack/reports/es_d3_read.md) · [tree](./edge_stack/research_tree.md)

## Lessons（一行一 ID；長文見 es_d3_read.md §3）

| ID | 一句話結論 | 來源 |
|----|-----------|------|
| L-ES-01 | （方法）疊加 gate 必先做載體資產去重+窗重疊審計；獨立井計數以載體資產與可量測共同窗為準，非 campaign 名稱（W4≈W2 美股 sleeve 重複計數、W3 零重疊皆為井數高估錯覺） | D1+D2 |
| L-ES-02 | （實證）體相關近零≠分散：crypto-touching 載體對左尾共現 2.4–2.9× 一律超雙 null（策略形式無關）；跨資產類別對乾淨→分散預算按資產類別配置 | D1+D3 |
| L-ES-03 | （終局）equal-risk 等權疊加在井當期出水量異質下必輸最佳單井（三輪四組合同構）；N_eff≈3 完美去相關救不了 μ≈0 的井——疊加前提=每井在共同窗自帶正 premium | D1~D3 |

## 殘值 / Open threads

W1×W4 真去相關（−0.09 體/0.78× 尾）支持 crypto-rule + equity-rule 2-sleeve live-forward 監測（cross_asset_equity closure 原判維持，非新 spec）；頻率約束由 W1 廣度承擔（17.6→18.0 次/週）。

---
---

# ═══════════ well_gen（北極星新井生成，wg1→wg5＋wf1 frozen 收口）═══════════

## well_frozen1 frozen 一次性監測讀取（2026-08-31，spec 0fca0cc，merge 6ade3a5；用戶裁決授權）——**frozen 窗 2024-12-11→2026-06-11 已消費**，live 配置定案

- **D1 換裝 W1v2**：frozen 段口徑 W1v2 +0.380（ann +20.9%、曝險 53%）> W1 overlay +0.148；2025 震盪年 −0.08 vs +0.51＝濾網防禦機制 OOS 成立（L-WF1-02）；兩臂皆遠低於 dev（1.199/1.530）＝家族衰減確認。
- **D2 R2 入觀察清單**：maker +0.569／taker +0.432；**反預測復活**（2025 +0.42、2026H1 +1.51）——事件 edge 時變劇烈，監測用事件段 rolling 非年曆 Sharpe（L-WF1-03）。
- **D3 CS 附錄腿被 OOS 否決**：dev 1.586 → frozen **−0.759**（逐段惡化 −0.16→−0.28→−2.50）、combo +0.361 < W1v2 單臂 0.528 雙判準同否決——**L-WF1-01：橫斷面 edge 的逐年遞減斜率比 pooled 水平更具預測力**（wg5 殘差 2.91→0.64 早已示警；用戶原「納入」裁決被監測讀數依凍結規則否決）。
- **此後 2024-12-11+ 對 W1/W1v2/R2/CS 家族皆屬 in-sample**；live=W1v2 單獨＋R2 觀察清單 → [wf1_read](./well_frozen1/reports/wf1_read.md)
- **funding-adjusted 補充（2026-09-01，用戶裁決 funding 先算/滑價留 live/容量不計）**：拖累不翻盤——W1v2 frozen +0.380→**+0.351**（1.66%/yr）、W1 +0.148→+0.121；R2 逆勢腿**收** funding +0.569→**+0.581**（D2 強化）；dev 含牛市段拖累 ~6%/yr → live 監測常設「淨 funding 暴露」欄；殘餘未建模=滑價/fill 率 → [wf1_funding_supp](./well_frozen1/reports/wf1_funding_supp.md)。**用戶讀後裁決（2026-09-01）：年報酬量級有底但不滿意，W 家族 live 掛載至此告一段落，前進=多模型研究。**

## well_gen5 B MOM 升格輪（2026-08-31，spec 9db1b6c，P-WG5-1..5 凍結，merge a07e7c3；用戶裁決升格）——G-O1 獨立性 FAIL（3/4 gate PASS）→ W5 不立，併入 W1 家族附錄

- **O1 FAIL（反預測）**：spread 與 W1 sign168 籃淨額 corr **0.557**（≥0.5）、左尾共現 3.85×——共享 r_168h 訊號源，spread=W1 的橫斷面集中版；「絕對方向符號」只破一半。
- **W1-CS 附錄記錄件**（supp 正交化）：β=0.41、**增量 α Sharpe 0.915（+35.6%/yr）逐年全正但遞減**（2020 2.91→2024 0.64）；50:50 疊加 1.725 > 兩單臂（1.586/1.483）。
- 穩健三臂 PASS：dynamic-19（動態進場、FTM 準下市自然退出）全窗 1.378>null 0.365、taker 1.133、早期窗 1.601 反預測更強；LOO min 1.318（無單幣依賴）；慢速兩點皆正但 48h 僅 0.23× 基線＝edge 集中 24h 快排序、容量窄。
- **衰減家族註記**：R2（2024≈0）、wg4 Cell C（2024 IC≈0）、本輪 O1 殘差/P1 寬池近三年遞減——crypto-4H 多 edge 同步變薄，live-forward 期望值一律下修。
- **已裁決（wf1 frozen 讀數，2026-08-31）**：CS 腿 frozen −0.759 被否決不納入（衰減斜率兌現）→ [wg5_read](./well_gen5/reports/wg5_read.md)

## well_gen4 「新 label／新目標框架」象限（2026-08-31，spec 8b3f2b9，P-WG4-1..5 凍結，merge 410e47e）——2/3 格出讀數（預測 2/5 命中，3 個有利向反預測）

- **A meta-label→W2 FAIL**：tilt-vs-equal 決策品質 label 學不動（Δ+0.010 ≤ null p95 +0.077、wins 1/2、36 段小樣本）；與 E2 合讀→ meta-label 機制限 crypto-4H 密集母體。
- **B crypto9 24h CS rank**：統計面 3/3 fail（CS 反轉=共同成分、demean 歸零）；**MOM（r_168h）經濟面 PASS**——top3-bottom3 dollar-neutral maker Sharpe 1.586／**taker 仍 1.396**（null p95 0.464）、逐年全正含 2022 熊市（+37.8%）、ex-2021 1.583、β=0.13、換手 0.489/段＝「絕對方向符號」假設打破的首個經濟面正讀數；⚠survivorship（2026 視角池）與 4.2y 窗未壓測。
- **C 事件條件化 label PASS（帶衰減）**：R2 事件母體（9.7%）上 24h 反轉監督鏈濃縮 2.8~4.1×（own_lag1 −0.128 最強，過 100-draw p99；own_mom168 20-draw PASS 經複讀翻面）；**2024 事件 IC≈0 與 R2 衰減同步**。
- **已裁決（用戶，2026-08-31）**：B MOM 升格→wg5 執行（結果=W1 家族附錄）；**C 降位為 R2 記錄件之佐證附件**（事件母體監督鏈濃縮=R2 機制的統計面背書，不立獨立井；衰減同步）；A 格關 → [wg4_read](./well_gen4/reports/wg4_read.md)

## well_gen3 (b) 真獨立輪（2026-08-31，spec 9008605，P-WG3-1..5 凍結）——0/4 全滅（3/4 預測命中）

- **E1/E2 美股軸移植死**：equity 120/250d 符號一致率 79% 濾網不 binding（agree 0.389≈base 0.394、連 shifted-null p95 0.765 都不及）；meta-abstain pooled Δ−0.013、wins 3/7——**wg1/wg2 兩機制屬 crypto-4H-特定非 universal**（W4 原載體 premium 不受影響）。
- **C4 sizing-forecast 軸關**：HGB 預測 24h RV 換 sizing 分母 pooled 1.129 < nowcast 1.182（wins 2/4）→ EWMA nowcast=充分統計量。
- **C5 path-signature 關**：Lévy area 方向 +0.004 深在 null；vol 面被 QV +0.147 支配（residual_vol_ic 三度複現）→ 根因 A 家族性證據 +1。
- Lessons：**L-WG3-01** 機制移植不跨資產類別免費（先量濾網 binding 率/尺度分離度）；**L-WG3-02** 24h sizing 分母 nowcast 充分；**L-WG3-03** 順序編碼不破方向天花板、vol 面必對照 QV → [wg3_read](./well_gen3/reports/wg3_read.md)

## well_gen2 升格輪（2026-08-31，spec 818be1a，P-WG2-1..5 凍結；用戶裁決 (a) 先跑）

- **四 gate 全 PASS** → 兩個記錄件（全 dev、驗證路徑=live-forward、不加冕）：
  **W1v2 dev 配方**＝`sig168 × agree(sign r_720h) × meta-keep × clip(σ*/σ)`：2021–24 Sharpe **1.530** vs W1 現行 overlay 1.199（Δ+0.33）、曝險 55%、ann 87%；agree 在完整載體存活（1.463>null 1.121）、abstain 邊際 +0.067>null +0.035（3/4 折）；次可加確認（+0.43 < Σ單項 +0.66）；臂 7（無 overlay）點估計 1.630 最高但逐年 ±互見=overlay 冗餘非拖累，依預註冊取臂 8。
  **R2 conviction lead-lag 記錄件**＝alt 反向 BTC+ETH 大動量日（|r|>1.5σ，換手砍 6×）：maker Sharpe 0.460/+16.9%、**taker 仍正** 0.370/+13.6%；逐年非純早期紅利但 **2024≈0 衰減註記**；R1 always-on 死於換手（如預測）。
  **佐證附件（wg4 Cell C，用戶裁決降位入此）**：R2 事件母體上 24h 反轉監督鏈濃縮 2.8-4.1×（own_lag1 −0.128 最強、過 100-draw p99）＝機制的統計面背書；事件 IC 2024≈0 與本記錄件衰減同步 → [wg4_read §3](../well_gen4/reports/wg4_read.md)。
- **已裁決（wf1 frozen 讀數，2026-08-31）**：W1→**W1v2 換裝**（frozen +0.380 vs +0.148）；**R2 入觀察清單**（frozen +0.569、2026H1 +1.51 復活）→ [wg2_read](./well_gen2/reports/wg2_read.md)

## well_gen1 第一輪（⛔升格已裁決：(a) 升格輪已執行、(b) 真獨立輪排後）

> Campaign：`autoresearch/well_gen1/`（2026-08-31，_common.md §★ 協定第一次落地）｜spec 9bac7a3，P-WG-1..4 凍結。
> 紀律：全讀數 dev < 2024-12-11、**零 frozen 接觸**；null ≥20 offsets 實跑；過 gate ≠ 加冕。

- **3/3 過 gate（預測 1/3）**，「單標的×方向符號×固定h×平均IC」三假設各破一次：
  **C3 ms-agree**（sign(r_168h)==sign(r_720h) 才持倉）Sharpe 0.849→**1.189** > null p95 0.867、ann +78→+93%、曝險 65%、per-exposure 亦升＝三格最強；
  **C1 meta-abstain-W1**（HGB 判「段付不付得起」棄權 18%）pooled ΔSharpe **+0.139** > null +0.057、3/4 折，S1 歸因載體=短期過熱迴避（trend_r6 −0.45）非 vol-regime＝與 W1 overlay 不重複、壞年保險結構；
  **C2 lead-lag**（BTC/ETH 滯後→alt fwd 24h）6/7 特徵 |IC|≈3×null、符號 8/8，S2 own-lag partial 後 −0.030>null 0.017 存活＝真跨標的成分，⚠經濟化未測（成本刀鋒前科）。
- 誠實邊界：全 dev 零 OOS；W1 OOS 已消費→改良變體驗證路徑只剩 live-forward；三格皆 crypto-touching（L-ES-02 同帶）＝W1 載體增強多於完全獨立新井；C4 vol-label／C5 path-signature 登記延後。
- 已裁決（用戶）：(a) 先跑（→wg2 執行）、(b) 排後（→wg3 執行）→ [wg1_read](./well_gen1/reports/wg1_read.md) · [tree](./well_gen1/research_tree.md)

---
---

# ═══════════ tw_stock / tw_stock_swing / tw_stock_daytrading ═══════════

> RL config 層（`configs/tw_stock*.yaml`）尚無 autoresearch campaign。台股**離線**研究（非 RL）已有五個 campaign
> （`tw_stock_xsec_daily` / `tw_stock_strong_move` / `tw_stock_board_pool` / `tw_stock_daytrading_operator` / `tw_stock_tristate`），
> 其飽和軸、Lesson 與時間線暫掛在上方 `btcusdt_1min` 區段的 §B（TW 各列）、§C-5（L-TWX / L-TSM / L-BP / L-OP）、§D（#45–#49）。
> 首次對 RL config 啟動 campaign 時，於此新增對應區段（§A 冠軍參數 / §B 飽和軸 / §C Lesson / §D 時間線）並把 TW 條目搬入，格式同上。
> 不同 config 資料特性不同，Lesson **不互通**。
