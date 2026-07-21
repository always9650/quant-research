# Baseline Archive — 長文外移存檔（append-only）

> 本檔為 `baseline.md` 瘦身（2026-07-21）時的**完整長文外移存檔**：以下為瘦身前
> `baseline.md` 全文逐字快照（commit b8d9060 時點），資訊零失真。
> 規則：**append-only**——未來 baseline.md 再瘦身時，被外移的長文段落續接於檔尾，
> 不修改既有內容。日常檢索走瘦身後 `baseline.md`（索引）＋各 campaign `closure.md`（細節）。

---

## 快照 1：baseline.md 瘦身前全文（2026-07-21，commit b8d9060）

# Autoresearch Baseline — Per-Config 冠軍參數 / 飽和軸 / 教訓彙整

> 被 `program.md` / `data_program.md` / `debug_program.md` 在「規劃 / 繼承」階段引用。
> **唯一事實來源**：新 campaign 的 baseline trial、debug、data Phase B 一律從本檔套用參數，
> 不再逐一翻歷史 campaign 資料夾。
>
> 歷史 campaign 資料夾（`btcusdt_1min_PPO*`、`btcusdt_1min_realtime_dataprocessor_v2*` 等）
> **保留為審計存檔**，僅作細節追溯；本檔每列附「來源」欄指回原資料夾。

---

## 如何使用本檔

| 使用者 | 動作 |
|--------|------|
| 新 `program.md` campaign | 讀對應 config「§A 冠軍參數」→ 繼承為固定背景 → 只探索自己維度（單變因原則） |
| 新 `data_program.md`（Phase B） | 讀「§A 冠軍參數」整合 PPO/Network/Feedback；低信心維度可列候選微調 |
| `debug_program.md` | 讀「§A 冠軍參數」作短訓基準配置 |
| 規劃任何 trial 前 | 讀「§B 飽和軸」避免重複探索、「§C Lesson 索引」避免踩坑 |

**維護規則**：任何 campaign 出現 `Keep` 級突破、軸飽和判定、或新 Lesson 時，
**同步更新本檔對應 config 區段**（與更新該 campaign 的 summary/research_tree 同一步）。

---
---

# ═══════════ btcusdt_1min ═══════════

> Config：`configs/btcusdt_1min.yaml`　|　最後彙整：2026-05-22（涵蓋 8 個歷史 campaign）

## ⚠️ 結構性結論（規劃任何 trial 前先讀）

> **2026-06-10 第五次修訂（cross-asset 精緻化根因 A）**：v5_bigwindow + cross_asset 兩 campaign 把「根因 A = observation
> 缺 edge」**精緻化**：單一標的 OHLCV 衍生方向 edge 結構性 NoGo（L-V5G01~06，飽和軸新增），但 **cross-sectional 跨標的
> 橫斷面是真實 idiosyncratic alpha**（L-CA01：null 過 + beta-adjusted 存活，非巧合/beta/artifact）。**修正「唯一出路=新資料
> 模態過 oracle-MI 0.1 gate」**：cross-asset alpha 雖在 0.1 gate 之下（MI 0.034）、taker sub-economic，但 **decoupled cost
> 顯示純 maker 費(2bps)+完美成交下 augmented τ0.6 net 4/4 fold robust +1.07（saga 首次穩健 net>0；L-CA03）**——edge 存在性
> 是**連續**的（不是 0.1 二元門檻）。**但 gate-robustness 確證：+1bp 逆選擇折讓即翻負（breakeven ~2.5bps，零逆選擇容忍度）→
> effectively NoGo**，不投 Phase B。**精緻化「唯一出路」**：弱 alpha 確實存在於 0.1 gate 之下，但要 tradeable 需訊號強到
> 留逆選擇緩衝 → 仍須更強訊號源（外圈 order book L2 / on-chain）。**方法學：cost 敏感度必 decouple 標籤/執行成本(L-CA02)
> + per-fold robustness + 逆選擇折讓(L-CA03)**。
>
> **2026-06-02 第四次修訂（根因確認）**：mcts_oracle 並存的兩個 root cause 已由 **OQ-34 spot 決定性實驗 disambiguate** →
> **根因 A（observation 缺方向 edge）確認，根因 B（leverage 清算尾部）非 binding**。spot（leverage=1、無清算）跑滿 3M：
> 移除清算後 CAGR 仍 −1.0、DA h30 ≈ 0.50（隨機硬幣），後期 always-hold 退化為純 BTC beta（見 **L-SPOT01** / `btcusdt_1min_spot_oq34/`）。
> **結論：降曝險 / position_ratio sizing / leverage 軸永久封死；唯一出路 = 新資料模態（先過離線 oracle-MI gate ~0.1）。**
>
> **2026-05-30 第三次修訂**：第二次修訂的「OHLC 變換觸頂同一 information ceiling」結論
> **已被 Phase 2'(a) cross-TF + 1D oracle + Phase 2'(b) MVP 限定範圍**。
>
> **問題本質升級為「取樣率問題」**（非變換能力問題）：
> - **同樣 V3 變換在 1D 上 max |IC_test| = 0.234**（4× lift vs 1MIN 0.058），
>   1D oracle 自身 MI = 0.0466（3.45× vs 1MIN 0.0135）。源頭訊號量被 1MIN 噪音淹沒。
> - **alpha 家族時間尺度分佈**（L-MO06）：1MIN→RSI；15MIN-1H→MS_BodyRatio；3H-6H→Hurst/Skew/Kurt；12H-1D→MS_Range/BB_Width。
> - **1MIN agent 經多 TF broadcast 已可量化補強**（L-MO08）：best broadcast MI 0.038（2.8× lift），
>   joint 12-feature classifier accuracy +1.18 pp vs majority。**broadcast-only 已勝 V2-only**（0.78 vs 0.58 pp）。
> - **但仍未過嚴格 0.05 Go 門檻** → 預期 Phase 2'(b) 完整整合後 RL 可能仍未達 CAGR > 0；
>   同時平行準備 [Phase 2'(c) 外部資料](./btcusdt_1min_mcts_oracle/phase2c_external_data_design.md)
>   （funding rate / OI / spot-perp basis）。
>
> **歷史修訂保留作審計**：
> - **2026-05-25 第一次修訂**：「42.5× 曝險 = liquidation ceiling」被反證；leverage 10/50 同終態 $1995-1997，
>   slow-bleed 非 cliff-drop（[p0v2](./btcusdt_1min_p0v2/diagnostic_report.md)）。
>   歸因改為「direction-prediction collapse / Win Rate 0.36 < random」。
> - **2026-05-30 第二次修訂**：歸因為「features 與 forward-optimal 訊號 MI 不足」（mcts_oracle Phase 1 NoGo，
>   features-MI 最高 0.0135）。同日 Phase 2'(a) V3 HLC3 重測仍 0.013 → 一度認為 OHLC 變換上限觸頂。
> - **2026-05-30 第三次修訂（本次）**：上述「變換上限」結論被 cross-TF v2 + 1D oracle 限定範圍——
>   是**取樣率噪音**問題，不是變換能力問題。Phase 2'(b) MVP 已驗證 broadcast 帶來 marginal 補強。

```
trade.leverage 50 × trade.position_ratio 0.85 = 有效曝險 42.5×（不再視為 ceiling）
真實瓶頸：agent 學到 direction prediction ≈ anti-signal
         Win Rate 0.36 < 0.50（random）+ 滿倉曝險 → slow grind 至 ~$1995
```

過往 6 個子專案（v2 / fix_data / tagV2_5_1 / p0v2 / longShort / Network3）一致確認：

> **現有配置下，無 PPO / Network / Feedback / Data 參數組合**能達成穩健 `CAGR > 0`。
> 但根因**已重新歸因**——不是 leverage ceiling，是 direction-prediction collapse。
> read_metrics Sharpe 仍可能因 liquidation 後稀疏報酬虛高（L-D09），決策必須交叉看
> `total_assets_max` 時序 + CAGR + Win Rate。

**破局路徑（已重新排序，2026-05-30 第三次修訂後）**：

1. **【進行中】Phase 2'(b) 完整 processor 整合**（worktree `mcts_oracle_phase2b`）：
   - 已驗證 9 個 broadcast features（1D Open_Position_vH100 / 6H Hurst_100 / 12H BB_Width_50 等）
     joint MI 對 RL 訓練有 marginal 補強
   - 設計：`modules/processors/core/multi_tf_broadcast.py` + `realtime_dataprocessor_v3_mtf.py`
     + `params.py DataConfig` + `tools/process2npy.py` + `load_data.py` + leakage 單元測試
   - 估時 3 天；完成後跑 oracle MI gate，過則啟用 Phase 2 aux head
2. **【平行】Phase 2'(c) 外部資料設計** — design 已備：
   [phase2c_external_data_design.md](./btcusdt_1min_mcts_oracle/phase2c_external_data_design.md)
   - 候選：Binance Perp funding rate（8h）/ OI（5min）/ Long-Short ratio（5min）/ spot-perp basis（1min）
   - 待 (b) 完成後若 RL 仍未達 CAGR > 0 立即啟動實作，估時 6 天
   - 外部資料需做與 Phase 2'(a/b) 同等的 cross-TF IC + oracle MI 分析
3. **【已棄】** ~~debug direction prediction / 降曝險 ablation~~ — Phase 1/2'(a) 上游診斷確認非程式 bug，非曝險問題。
4. **【備援】action 層 min-holding-period / cooldown** — 短期防護機制；
   待 (b) / (c) RL 整合結果決定是否仍需引入。

→ 沿用現有配置 + 不動上述任一，**請預期 trading-real 失敗**；
campaign 目標應設為「diagnose direction-prediction collapse」而非「正 CAGR」。

> `trade.leverage` 由用戶鎖定不可調（memory: leverage_off_limits）；本檔對 leverage
> 軸的「飽和」標註僅指**已驗證 10/50 同終態**，不代表 leverage 是瓶頸。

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

## §B 飽和軸（不要重複探索）

下表的軸已多值掃描確認飽和或最佳值唯一；新 campaign **不應**重探，除非上游 reward 訊號已改變
（見 `_common.md §11` 失效傳播）。

| 軸 | 已測值 | 結論 | 來源 |
|----|--------|------|------|
| `ppo.clip_range` | 0.10 / 0.15 / 0.20 | 0.10 唯一甜蜜點 | Network3 Trial 013/014 |
| `ppo.gae_lambda` | 0.90 / 0.95 / 0.97 | 0.95 唯一（雙向退步） | Network3 Trial 015/016 |
| `ppo.vf_coef` | 0.3 / 0.5 | 0.3 best | Network3 Trial 011；fix_data Trial 004 |
| `ppo.batch_size` | 2048 / 4096 | 4096 退步 | Network3 Trial 017；fix_data Trial 003（L-D08） |
| `ppo.ent_coef` | 0.03 / 0.04 / 0.05 / **0.15 / 0.30（上方向，entpen 2026-07-09）** | **全軸終判關閉**：下方向飽和（0.05 best）；上方向 0.15 把 entropy 平台在 ~0.5 撐過 2M 不崩、0.30 釘死 ln2 構造上限——但交易期經濟全負不變（L-EP01「entropy 是時鐘不是門」，延後崩潰=延長放血） | Network3 Trial 018/021 + entpen P1 |
| `feedback.bankruptcy_penalty` | −10 / −2.5 | **關閉**：−2.5（量級對齊 L01，terminal 佔比 30%→10%）把崩潰時點 819K→1.31–1.47M（兩 seeds 系統性位移、entropy 時鐘同步變慢 ~1.7×）但交易期 Sortino 全負、CAGR −1.0 不變、零活訊號——advantage 幅度是 entropy 時鐘的驅動項，非 edge 來源 | entpen P0（L-EP01） |
| `ppo.learning_rate` | 5e-5 / 3e-4 | 下方向飽和（5e-5 訓練癱瘓） | Network3 Trial 012 |
| `network.transformer_dropout_rate` | 0.1 / 0.2 / 0.3 | 飽和（兩端皆退步，0.2 best） | Network3 Trial 009/010 |
| `network.transformer_norm_first` | false / true | Pre-LN 退步 | Network3 Trial 022 |
| `data.clip_strategy` | hard / soft / winsorize | **soft 唯一可用**（hard/winsorize 摧毀 fat-tail） | v2 Trial 002/004 |
| `data.normalize_method` | zscore / percentile_rank | zscore 唯一（percentile_rank 破壞分布形狀） | v2 Trial 003 |
| `feedback_type` | risk_adjusted / risk_adjusted_sortino | 兩者皆無 trading-real positive（reward 形式維度飽和） | fix_data Trial 001/002（L-D07） |
| reward shaping 全軸 | bp / drawdown_weight / lock_in_bonus / return_scale / combined_alpha | **皆無法破 trap**；但 L-D12 後重新理解為「在 anti-signal policy 下 reward 改寫無效」，非 reward 維度本身飽和 | longShort Phase 1–4（L01–L18） |
| `feedback.risk_lock_in_bonus` | 0.0 / 0.2 | 0.2 default 是甜蜜點（0 全面退步 Sortino -81%） | nocost Trial 003（L-NC03） |
| `feedback.enable_risk_reward_only_on_close` | true / false | 雙向飽和於 -0.5 CAGR ceiling；false 路徑短訓偶測 0.0 break-even 但 full 3M 退回 | nocost Trial 005/008（L-NC05/L-NC08） |
| `feedback.risk_hold_decay` | 0.5 / 0.7 / 0.9 | 三點同 break-even attractor，0.7 default 局部最佳 | nocost Trial 006/007（L-NC07） |
| `trade.trading_cost` | 0.0005 / 0.0 | cost 是 L-CV2-D11 症狀放大器非 root cause，CAGR ceiling 跨 cost 穩定 | nocost Trial 001（L-NC01） |
| `trade.leverage` | 10 / 50 | 同收斂終態 $1995 → **印證 L-D12 direction-prediction bug**（非 leverage 飽和）；用戶鎖定不可調 | p0v2；memory: leverage_off_limits |
| **曝險軸（leverage × position_ratio，含 spot 端點）** | perp 42.5× / 25× / **spot 0.85×（leverage=1，無清算）** | **永久封死**：spot 端點移除清算尾部後 CAGR 仍 −1.0、DA 0.50 → 根因 B 非 binding、根因 A（缺 edge）才是；降曝險/sizing/leverage 再調只會同質 NoGo | **spot_oq34（L-SPOT01）** |
| `drop_column` 特徵剪枝 | 7 → 32 欄 | 無 FPS 亦無品質效益 | longShort Trial 017（L16） |
| Combined kline shaping | alpha 0 / 0.1 / 0.5 | 任何劑量皆有害（kline 訊號在 BTC 1MIN 無 edge） | longShort Trial 018/019（L17/L18） |
| **單一標的 OHLCV 衍生方向 edge（v5 全特徵）** | 頻域/小波/HLC3/microstructure/volume/MTF/殘差能量 × 大窗口 × 序列模型 × 容量 × regime | **結構性 NoGo**：~54% dir_hit, edge≪7bps, net **leverage-invariant**；資訊極限非容量/regime/市場多樣性 | v5_bigwindow gate 001-006a（L-V5G01~05） |
| **cross-asset 橫斷面特徵工程** | universe 大小 / beta-adjustment / per-symbol lead-lag | 三軸收斂 MI_LB lift **~+0.021**、taker net 仍負；真 alpha 但特徵工程打不破成本牆（binding=cost） | cross_asset A1/A2/A3（L-CA01） |
| **macro 跨資產 lead-lag（1h, 免費 yfinance）** | 股指(NQ/ES) / 黃金(GC) / 美元(DXY/EURUSD) | 三臂三機制全無 gross-lift（aug<base, MI_LB lift 全負）；**但 binding=樣本（11K bars/15.5 月單 regime）非特徵**，未否證假設本體 | macro_xasset mx_001~003（L-MX01） |

**仍未飽和、可探索的方向**：`network.transformer_hidden_dim`（當前 reward regime 未重搜）、
`network.pooling_mode` last/cls、`data.enable_data_volume` true、action 層 min-holding-period。
（~~`ppo.ent_coef` 上方向~~ 與 ~~`feedback.bankruptcy_penalty` 劑量~~ 已由 entpen campaign
2026-07-09 關閉（L-EP01）；~~processor `v3`~~ 已由 stable-47 ablation 2026-07-08 證實
特徵工程軸對 RL 鈍化。）
（~~`trade.position_ratio` ↓~~ 已隨曝險軸由 L-SPOT01 spot 端點**永久封死**，不再列為可探索方向。）

---

## §C Lesson 索引（進場前必讀）

跨 campaign 可重用的 meta-lesson。各 campaign 的完整 Lesson 清單見其 summary / research_tree。

### C-1 結構性 / 失敗模式

| ID | 通則 | 來源 |
|----|------|------|
| ~~L-D10~~ | ~~42.5× 曝險 → deterministic liquidation~~ **【已被 L-D12 推翻，2026-05-25】** | fix_data |
| L-D12 | **$1995 終態不是 liquidation ceiling，是 direction-prediction collapse**：leverage 10 vs 50 收斂到同一點；bankruptcy/failed trades 為 0；Min PV 落在末步（slow-bleed），不是 cliff drop。真實瓶頸 = Win Rate 0.36 < random 0.50，每筆平均虧損 × 高曝險累積至 -80% PV。對策應走 **debug**（observation / feature / reward 訊號層），不是降曝險或改 action 層。 | p0v2 診斷 |
| L-D09 | read_metrics 取 best-Sharpe step 回填全部指標，liquidation 後 Sharpe 虛高；**真實表現必須交叉看 `total_assets_max` 時序 + CAGR + DD + Win Rate** | fix_data |
| L-D06 | clean valid 下 V2+50×+Sharpe 是 universal Sharpe-trap（3/3 seeds），**非** seed sensitivity；但根因為 L-D12 而非 L-D10 | fix_data + p0v2 |
| L-D11 | reward 信號層介入（drawdown_weight↑ ↓ 雙向）會破壞 critic（value_loss 爆炸）；過去歸因為「不繞過物理上限」，**重新歸因（2026-05-25）**：reward 層強化在 anti-signal policy 下放大錯誤訊號，與 L-D12 的方向預測 bug 互相加成；**2026-05-28 nocost campaign 補測 0.5 同樣 collapse（L-NC04）→ 雙向飽和** | fix_data + nocost |
| L-NC09 | cv2/sortino + BTC 1MIN 50× CAGR ≤ 0 ceiling 跨 9 trials / 5 reward shaping 軸 + cost 0/0.0005 + 2 seed (42/123) + 2 訓練長度 (500K/3M) 全部成立——reward shaping 維度全部窮盡；瓶頸 100% 來自 L-D12 direction-prediction collapse | nocost final |
| **L-MO01** | **MCTS Oracle Phase 1（離線 DP 求 V*）證明「未來訊號存在但無法重建」**：oracle 自身 Sharpe 16.7–24.4（跨 D∈{30,60,120,240} × 3 splits），但 Layer 1 strong_test features 對 `best_target_flat` 的 MI 最高僅 0.0135（RSI_100），遠低於 Phase 2 整合所需的 0.3、亦低於 NoGo 門檻 0.1。三類決策（entry/hold-long/hold-short）MI 同為 0.003–0.004。RSI<0.3 / >0.7 規則與 oracle 開倉決策 agreement 36%（< 50% random），確認 anti-signal。**根因升級**：L-D12 的 direction-prediction collapse 不是「RL 學壞」，而是「`modules/processors/` 輸出的 feature 與 forward-optimal 訊號的 MI 本質不足」。**對策**：暫停 Phase 2 aux head / Phase 3 shaping / Phase 4 BC，pivot 到資料層升級（V3 HLC3 重測 → 多 timeframe broadcast → 外部資料源）。 | mcts_oracle Phase 1 |

### C-2 Reward / Feedback 設計

| ID | 通則 | 來源 |
|----|------|------|
| L-D07 | Sortino feedback 修訓練動態（穩定度、entropy 衰減）但**不修 trading-real CAGR**；reward 形式維度飽和 | fix_data |
| L14 | `risk_return_scale` 校錯（偏離設計值 0.05 達 4–20×）是訓練停滯主因；校回 0.05 即打破 EV 恆負 | longShort |
| L09 | tanh 雙向張力：`risk_return_scale` 太小飽和成常數、太大輸出趨零 | longShort |
| L17/L18 | Combined kline shaping = 噪音注入；kline 型態（RSI/MACD/K線）在 BTC 1MIN 無 edge；alpha 掃描非單調 | longShort |
| L01 | `bankruptcy_penalty` 強度必須與 `rollout/ep_rew_mean` 量級對齊 | longShort |
| **L-EP01** | **entropy 崩潰（→always-hold）是時鐘不是門**：崩潰時點可由 `bankruptcy_penalty` 量級（advantage 幅度通道，−10→−2.5 延後 ~1.6–1.8×）與 `ent_coef`（0.05→819K–1.5M、0.15→平台 ~0.5 推出 2M、0.30→釘死 ln2 構造上限）在 540K→∞ 全範圍精確調度，entropy 歸零時點與 eval 崩潰時點 8/8 崩潰 runs 重合；但交易期經濟（Sortino 全負、CAGR −1.0）完全不變、活訊號 4 runs × 91 evals 觸發 0 次——**延後/阻止 entropy 崩潰 = 延長放血 ≠ 打開 edge**（根因 A 再複現）。方法學：`evaluation_interval 5` × `run.n_eval_episodes 3`（flag e2c90d1）稀釋 lucky-eval + 崩潰時點解析度加倍，後續 BTC 1MIN campaign 建議沿用。報告 `autoresearch/btcusdt_1min_entpen/` | entpen campaign |

### C-3 Best-model / Metric

| ID | 通則 | 來源 |
|----|------|------|
| L-V01 | `metric_for_best_model=sortino_ratio` + 50× 下，0-trade Hold model 機械式擊敗任何 negative trading Sortino → best-model selection 結構偏 Hold-bias | tagV2_5_1 |
| L-V03 | `risk_hold_decay` 在 yaml `enable_risk_reward_only_on_close=true` 下為 **dead code**（EMA 分支永不執行） | tagV2_5_1 |

### C-4 訓練方法 / 流程

| ID | 通則 | 來源 |
|----|------|------|
| L-V04 | 短訓 EarlyStop warmup 0.1（~327K，20 PPO updates）**不適合**作 baseline / 結構性結論——full 3M 軌跡顯著不同 | tagV2_5_1 |
| L-V02 | 「Lucky-early-breakthrough」（best 必在 step 163K）在 clean split + full 3M 下**部分推翻**——seed=0 best 可在 2.29M | tagV2_5_1 |
| L-D08 | playbook 的「batch 4096 > 2048」等結論**不跨 context 轉移**；skill 推薦需在新 reward/data context 重新驗證 | fix_data |
| L-D05 | 任何 commit `< 59cc184` 的 valid_sharpe 為 leak 數字（舊 valid 100% 是 train 子集）→ 舊 V2 baseline 全須丟棄 | fix_data |

### C-5 特徵 / 資料

| ID | 通則 | 來源 |
|----|------|------|
| L16 | `drop_column` 大量特徵剪枝無 FPS 亦無品質效益；`no_power`（單變數 \|IC\|<閾值）特徵 RL 仍可能組合利用 | longShort |
| A1 | h30（30 分）是 BTC 1MIN 的 IC 訊號甜蜜點（mean\|IC\| 0.013、Train→Test 穩定度 0.57）；h1 純噪音 | longShort A1 horizon 診斷 |
| v2-F1 | V2 含 Skew/Kurt/Hurst/Regime 等 fat-tail 統計量 → `clip_strategy` 設計直接決定特徵是否可用 | v2 子專案 |
| **L-MO02** | **V2 全 14 個 strong_test features 對 oracle entry 決策 MI 全部 < 0.02**——所有「close-only OHLC 的無狀態 lossy 壓縮」(RSI/BB/MACD/Returns/Regime/Stats) 同類數學變換都觸頂同一 ceiling。突破必須來自：(1) 更深 OHLC 解析（V3 HLC3 / MultiScaleRange）、(2) 多 timeframe broadcast（1H/4H broadcast 進 1MIN）、(3) 外部資料源（funding rate / OI / spot-perp basis）。 | mcts_oracle Phase 1 §3,§7 |
| **L-MO03** | **D 對 oracle 績效影響飽和於 D=30**（30 vs 240 Sharpe 差 < 1%）；若未來 reward shaping 用 V*，D=30 足矣，更長 D 浪費算力。 | mcts_oracle Phase 1 §2 |
| **L-MO04** | Phase 2'(a) V3 HLC3 / MultiScaleRange 重測 MI **同樣 NoGo**（最高 RSI_HLC3_100 = 0.0131，略低於 V2 RSI_100 0.0135；MS_BodyRatio/MS_Range MI ≤ 0.003）。**升級 L-MO02**：不只「close-only 的無狀態壓縮」觸頂，**任何「過去 OHLC 的無狀態變換」**（含 HLC3、HL range、body ratio）皆觸頂同一 information ceiling。突破必須來自新訊息源：**(2b) 多 TF broadcast** 或 **(2c) 外部資料**。 | mcts_oracle Phase 2'(a) |
| ~~L-MO05~~ | ~~跨 TF |IC| 呈 U 形（15min–6h 谷底）~~ **【已被 L-MO05-rev 推翻，2026-05-30】** | mcts_oracle Phase 2'(a) cross-TF v1 |
| **L-MO05-rev** | Phase 2'(a) 初版用 5-feature 子集（RSI/BB/Regime_Trend）得到 U 形結論**已被全 V3 101 features 重測推翻**。真實 cross-TF |IC_test| **單調上升**：1MIN 0.058 → 1H 0.075 → 6H 0.153 → **1D 0.234**（n_test=1218，邊界可信，~**4× lift** vs 1MIN）。1MIN 的 information ceiling 是「**取樣率問題**」而非「OHLC 變換能力問題」——同樣的 V3 變換在 1D 上產生 4× 的訊號量。**Phase 2'(b) broadcast 源 = 1D / 12H / 6H 的 top features**。 | mcts_oracle Phase 2'(a) cross-TF v2 |
| **L-MO06** | V3 全特徵 cross-TF 揭示「**alpha 家族時間尺度分佈**」：(i) 動量震盪器（RSI）alpha 集中 1MIN–5MIN；(ii) 單 bar gap 結構（MS_BodyRatio / OC_Gap / MS_Return_1）alpha 集中 15MIN–1H；(iii) 統計矩 / 自相關（Kurt / Hurst / Skew）alpha 集中 3H–6H；(iv) 波動率視窗結構（MS_Range / BB_Width / Autocorr_State）alpha 集中 12H–1D。**Phase 2'(b) broadcast 應依此分佈分層選擇**，不等同對待所有 TF。 | mcts_oracle Phase 2'(a) cross-TF v2 §3 |
| **L-MO04-rev** | Phase 2'(a) 「V3 HLC3 / MultiScaleRange MI NoGo」結論**僅限 1MIN 取樣**。同 features 在 1D 取樣下：MS_Range_1440 |IC_test| = 0.234、Autocorr_State_20 = 0.176、Gap_Volatility = 0.168。**原 L-MO02/L-MO04「OHLC 無狀態變換觸頂同一 information ceiling」需限定範圍為「在 1MIN 取樣下」。** | mcts_oracle Phase 2'(a) cross-TF v2 §4 |
| **L-MO07** | **1D oracle DP + V3 features-MI 直接驗證**：1MIN baseline MI 0.0135（Phase 1）→ **1D MI 0.0466（Open_Position_vH100，~3.45× lift**；n_valid=458）。1D oracle FLAT 比例 52% → 3%（每日皆有方向，策略類型完全不同）。**1day campaign 邊際可行但 RL 收斂風險高**（n_train 僅 1,100）；**Phase 2'(b) broadcast 為主路徑**——廣播 1D top features（Open_Position_vH100, Autocorr_HLC3_State_50, BB_Width_HLC3_20）進 1MIN observation。 | mcts_oracle Phase 2'(a) 1D oracle MI |
| **L-MO08** | **Phase 2'(b) MVP broadcast MI 測試（不動 modules/processors/）**：1D/12H/6H top features broadcast 進 1MIN 後 best single MI = 0.0378（Hurst_100_6h，**2.80× vs 1MIN baseline 0.0135**）；joint GBM classifier V2+broadcast 12 features accuracy 0.5243 vs majority 0.5125 = **+1.18 pp**。**broadcast-only > V2-only**（+0.78 pp vs +0.58 pp）→ broadcast 不是 V2 訊號重編碼而是新訊號維度。8 broadcast features 個別 MI 全部 > 4 V2 features 個別 MI（top broadcast Hurst_6h 0.034 vs top V2 RSI_100 0.008）。**Conditional Go** Phase 2'(b) 完整 processor 整合（worktree）；同時平行準備 (2c) 外部資料作 fallback。 | mcts_oracle Phase 2'(b) MVP |
| **L-MO09** | **Phase 2'(b) 完整 processor 整合（V3MTF, commit ef58b86）+ Phase 1 oracle MI 驗證**：v3_mtf cache 4M×117 cols；best broadcast MI MTF_Hurst_100_6h = 0.0402（vs MVP 0.0378 略升）。**Joint GBM V3+MTF (13 feats) acc lift +1.43 pp** vs majority 51.25%（V3 alone +0.53 pp → MTF 帶來 +0.90 pp 增量）。仍未過 single MI ≥ 0.05 嚴格門檻但量化 lift 顯著。**Phase 2'(b) PASS**——啟用 Phase 2 aux head (cdec978 骨架) + v3_mtf cache 進入 RL 訓練。修補 V3.process() keep-filter bug（原寫死 known classes 會 silently drop V3MTF 的 MTF columns；改 generic fallback）。 | mcts_oracle Phase 2'(b) full integration |
| **L-MO10** | **Phase 2'(c) MVP funding rate（Binance 公開 API 無需 key，6,183 records 5.7 年完整）**：best single MI = 0.0345 (funding_rate_z_30d)，個別**超越所有 V3 baseline features**但**與 V3+MTF 完全資訊冗餘**——joint V3+MTF (13) lift +1.43 pp == V3+MTF+Funding (17) lift +1.43 pp；MTF+Funding (13) lift +0.51 pp < MTF alone +0.53 pp。**Funding 的「positioning regime」訊息已被 MTF 的 Hurst/BB_Width/Skew 完全捕捉**。Binance REST OI/LS hist 僅保留 30 天，與研究範圍不重疊已跳過。**路徑修正**：原 phase2c_external_data_design.md 把 funding 列為高優先資料源，本實驗證實不啟用。真正異性質 (2c) 候選需走 **Binance Vision OI/LS 歷史 dump** / **on-chain whale flow** / **order book L2 imbalance**。 | mcts_oracle Phase 2'(c) funding MVP |
| **L-MO11** | **Phase 2 aux value head RL 整合（commit 478dd96）結案 NoGo**。工程：`MaskablePPOWithAux` 把 V* 監督接進 `loss += λ_aux·MSE(aux_head(features), V*)`，紅線全守（V* 不進 obs、aux head 與 PPO vf_loss 分離、feedback=raw_pnl 無 shaping）；bar_idx↔oracle 以 ts 對齊算 offset=100（warmup 砍前 100 列），**4 次 run `aux_valid_frac` 全程 1.0** 證明對齊精確。**λ sweep 500K×3**：Win Rate 隨 λ 單調升（0.45/0.51/0.55）但 **PnL 在 λ=0.10 觸頂反轉**（CAGR -1.0/**-0.5**/-1.0；Sharpe -2.57/0.0/-4.02）——**Win Rate 與獲利解耦**（oracle V* 不編碼 leverage-50 清算風險，aux 推太重→更多被清算的 directional bet）。**Mid 3M @ λ=0.10**：983K 單點 lucky CAGR +2.337，隨即退化，**約 1.47M steps 後政策崩潰為 always-hold**（末 10 eval 點 Trades=0 / TotAssets 鎖初始 10000 / 全指標 0；entropy 衰減）。**根因升級**：always-hold collapse 源於 `raw_pnl` + leverage-50 = **負 EV 賽局**（ep_rew ~-11.6），長訓最優解就是不交易；aux 在方向層的監督無法觸及 strategy/leverage/cost 層的負 EV（leverage 紅線不可調）。修 make_env v3_mtf dispatch gap（漏認 v3_mtf → fall V1 → 維度 105 vs 53 crash）。**下一步**：投 (2c) 外部資料前須先正視 always-hold/負 EV 根因（reward 重構 / step_pv_loss_penalty / win-rate gate），否則外部訊號會被同一 attractor 吞噬。 | mcts_oracle Phase 2 aux head |
| **L-MO12** | **V4 dataprocessor（V3_MTF backbone + 剪 HLC3/MS_Range + 新增 signed/frequency 家族：ATR-normalized signed return / signed wick asymmetry / Ehlers 因果 DSP / rolling-FFT 頻譜描述子 / causal à-trous 小波 MRA）在 BTCUSDT 1MIN Layer-1 IC 全面 NoGo**：最強 ATRNormReturn_1440 \|IC_test\|=0.038 ≈ 既有 MS_Return_1440(0.037)、< RSI_100(0.058)；頻域家族弱到 no_power（Spectral 全 no_power，Wavelet/Ehlers ≤ 0.021）。**升級 L-MO04**：不只 OHLC 無狀態變換，**頻域（傅立葉/小波）無狀態變換在 1MIN 取樣下同樣觸頂同一 ceiling**——低通濾波 1MIN ≠ 在 1D 取樣，噪音已嵌入序列。Leakage 單元測試確認 4 群組皆 causal。報告：`feature_diag/btcusdt_1min/feature_diag_report_v4.md`。 | V4 Layer-1 gate |
| **L-MO13** | **完整跨 TF oracle-MI 曲線（D=20, valid，sklearn mutual_info_classif）**：1h 0.013 → 4h 0.024 → 6h 0.039 → 12h 0.055 → 1D 0.059，**單調上升，首次過 0.05 Go 門檻在 12h**。但 MI 與樣本量反向權衡——過門檻 TF（12h n_valid=957 / 1D n=478）樣本不足，樣本充足 TF（4h n=2873 / 6h n=1915）MI 未達標。**phase3 建議的 4H 起步 MI 僅 0.024（未達標）；6H（MI 0.039, n=1915）是 MI/樣本最佳平衡**。另：**V4 signed/frequency 家族在高 TF 復活**——1D 最強 oracle-MI 特徵為 `Wavelet_D2`(0.059)、`ATRNormReturn_5` 居第 3（印證 L-MO12「頻域受取樣率天花板限制，非本質無訊號」）。**Path B 建議從 6H 起步 + 平行 12H 多標的補樣本（OQ-31）**。工具 `tools/mcts_oracle/oracle_mi_tf.py`；報告 `reports/oracle_mi_cross_tf.md`。 | mcts_oracle Path B / OQ-29 |
| **L-MO14** | **Path B（高 TF 取樣）B1 短訓 NoGo**：6H/12H/1D × 3-seed × 500K，**全 TF/seed/eval 點 deterministic Trades=0（always-hold）**；best-model 選 0-trade hold（L-V01）。訓練期 ep reward 中位數各 TF ≈ −14（會交易但負 EV；max 隨 TF 遞減 1297→627→292）。**證偽 phase3 §6「高 TF 繞過 50× 清算尾部」**：清算尾部 **leverage 驅動非 TF 驅動**（50×→exposure 42.5×→單 bar ~2.35% 逆行即清算；BTC 6H/12H/1D 單 bar 振幅常 >2%）。OQ-29 的 MI 隨 TF 上升（0.039→0.059）為特徵層真實，但量級遠不足對抗清算尾部。**與 L-MO11/L-MO15 合流**：1MIN aux head、4H（L-MO15）與 6H/12H/1D 皆 always-hold，共同根因 = leverage-50 × 弱 edge = 負 EV，**TF / reward(L-NC09) / feature(L-MO01/04/12) 三軸皆窮盡，唯一未動槓桿 = position sizing（leverage 紅線）**。對應 phase3 §8 全局 kill。工程新增 6HOUR/12HOUR kline_freq + V4 cache + configs。報告 `reports/b1_higher_tf_campaign.md`。 | mcts_oracle Path B / B1 |
| **L-MO15** | **高 TF pivot（4H）完整複製 1MIN dichotomy**（local exp/btc-htf-pivot 線；與 L-MO14 6H/12H/1D 互補，合流為全 TF sweep NoGo）：G0 診斷 4H oracle-MI 0.0249（1.84× 1MIN、n_train ~6600 = 1D 6×、oracle FLAT 5%），曾預期 always-hold 結構性不再最優。但 **B1b（4H sortino）→ always-hold**（PPO 乾淨 EV 0.908，是 sortino L-V01「0-trade Hold best-model」artifact）；**B2（4H combined_v2 冠軍權重 w_hold_pos 0.5/w_open 1.0）打破 always-hold 但一交易就賠到近破產**（TotAssets 770、CAGR -0.5/-1.0）→ 反證**底層負 EV 為真**（非 reward artifact）。**-0.5 CAGR ceiling = L-D10 50× 清算 trap，跨 TF（1MIN/4H/6H/12H/1D）不變**；MI 1.84× + 較輕清算尾部仍不足。**附帶工程教訓**：`raw_pnl` 無界，4H×50× value_loss 爆炸（B1a）→ 高 TF/高槓桿必須 bounded reward。報告：`reports/phase3b_4h_oracle_mi.md`。 | mcts_oracle HTF pivot (4H) |
| **L-MO16** | **mcts_oracle 子專案結案：BTC perp RL 結構性 NoGo**。兩個獨立量測一致指向特徵層瓶頸：(1) oracle features-MI 完整跨 TF 曲線（L-MO13）1MIN 0.0135 → 4h 0.024 → 6h 0.039 → 12h 0.055 → 1D 0.059，**絕對值全遠 << 重建門檻 0.3**（12h 才剛過 0.05 但樣本不足）；(2) **phase2b joint GBM（V3+MTF 全特徵）= 52.68% vs majority 51.25% = 僅 +1.43pp**——連純監督方向分類器都幾乎打不贏隨機。**任何 reward 都無法萃取不存在的訊號**：reward shaping 窮盡（L-NC09）、aux head 1MIN NoGo（L-MO11）、高 TF RL 全 always-hold（L-MO14 6H/12H/1D + L-MO15 4H）、V4 頻域特徵 NoGo（L-MO12）皆為表象。**兩個 root cause**：A = observation 缺訊號（features-MI << 0.3）；B = leverage-50 清算尾部 × 弱 edge = 負 EV（L-MO14 證偽「高 TF 繞過清算」，清算尾部 leverage 驅動非 TF 驅動）。**A vs B 已由 OQ-34 spot 決定性實驗 disambiguate（2026-06-02，3M）→ 根因 A 確認、根因 B 非 binding**（spot leverage=1 移除清算後 CAGR 仍 −1.0、DA 0.50；見 L-SPOT01）。**結案後 roadmap**：Tier 1 新資料模態（order book L2 / on-chain / cross-asset，**先離線 oracle-MI gate 過 ~0.1 才進 RL**，避開 funding 冗餘 L-MO10 與 OHLC/頻域變體 L-MO04/12）；Tier 2 換賽局（spot 隔離 root cause A vs B；或 pivot tw_stock）；Tier 3 解除 leverage 紅線 或 position_ratio sizing probe。可重用資產：oracle DP / aux head（flag-gated）/ make_htf_cache（4HOUR）/ V4 processor / oracle_mi_tf.py（泛化 TF 探針）/ 6HOUR-12HOUR kline_freq。 | mcts_oracle 結案 |

| **L-MO17** | **1MIN「同序列頻域再表徵」三路全 marginal/無向/MI≈0**（驗證使用者「拉長視窗間接代替 kline_freq」假設 → 否）：(1) rFFT 視窗 W 256→2048：Spectral_Entropy 單調微升 0.0050→0.0121，最強 Spectral_Centroid_1024=0.0207 仍卡 no_power/ok 邊界、僅現於 h=240（換 W 不換 target，拿不到 resample 紅利）；(2) wavelet 層級 J=4→8：最淺 Wavelet_D1=0.0269 反最強、深層 D5–D8 衰減至 no_power（加深不解鎖低頻 alpha）；(3) 多尺度週期 daily(1440)/weekly(10080) window + 新增 flag-gated cycle-drift：最強 Spectral_Centroid_10080 @h=240=0.0162、strong_test=0/no_power=76、MI≈0.0015 → **連 1MIN 既有 ceiling 0.0577 都打不過**。全頻域皆敗給 signed 的 ATRNormReturn_1440(0.038)。**根因 = 缺方向(signed)不是缺頻率解析度**；延伸 L-MO12「噪音已嵌入序列、事後濾波救不回」至 daily/weekly 尺度+drift。報告 `feature_diag/btcusdt_1min/window_and_version_tf_ic_mi.md`。 | obs_edge 子專案 |
| **L-MO19** | **Tier 1 外部模態 gate：免費 Binance 路徑窮盡（basis + order-flow 皆 NoGo）**。能力盤點（API key 經 dotenv，值不外洩）：可免費全歷史取得 = basis/premiumIndexKlines(2019-12)、**taker 買賣失衡/klines 第9欄(spot 2017，order-flow，真 L2 最佳免費替代)**、mark/index、funding；**不可得 = OI 歷史 / 所有 long-short ratio / 真 L2 depth**（端點 retention ~30 天、`data.binance.vision` 沙箱封鎖 HTTP 000；**API key 不解鎖歷史**，簽章測試 200 但限制是端點層級）。oracle-MI gate（MI vs argmax V*，用 D120 快取，門檻 0.05 / OHLCV baseline 0.0135 / fwd-IC ceiling 0.0577）：**basis** max oracle-MI 0.0004、fwd-IC 0.040（跨 split 衰減，funding 冗餘 L-MO10 一致）→ NoGo；**taker order-flow** max oracle-MI 0.0020、fwd-IC 0.041（netflow 三 split 穩定負 IC = 流動性取用逆向，方向穩但量級不足）→ NoGo。**未啟動 RL（遵守 gate）**。突破唯一路徑 = 付費歷史檔（L2: Tardis/Kaiko/CoinAPI；OI: Glassnode/CryptoQuant/Coinglass），取得後重跑 gate ≥ ~0.1 才投 RL。報告 `btcusdt_1min_obs_edge/reports/tier1_external_modality_gate.md`（子專案 closure/research_tree 同目錄）。可重用：`binance_capability_probe.py` / collector `fetch_premium_index`·`fetch_spot_klines_taker` / `{basis,taker_flow}_oracle_gate.py`。 | obs_edge 子專案 |
| **L-MO20** | **因果價格 pre-filter（去噪輸入 → 標準 V2 特徵）在 BTC 全 TF Layer-1 NoGo；1D 頭條 lift 為小樣本假象**。11 個嚴格因果濾波器（sma/ema/zlema/kama/butter/supersmoother/median/kalman/one-sided-HP/wavelet-soft-threshold/trailing-FFT，leakage gate 全過 diff=0）× 參數 × kline_freq(1MIN slab/6H/1D)。**1MIN/6H（可部署 TF）：全 filter oracle-MI < 0.05 Go gate**（1MIN best butter_0.05 0.025 vs none 0.016；6H best ema_5 0.043 vs none 0.039）且 max|IC| 多數**下降**（低通剝除 Hurst/RSI 結構）。**1D：Stage-1 頭條 zlema_10 MI 0.104 / wavelet_4 0.101（~2× none 0.047, 似過 gate）經 Stage-2 valid+test 雙重驗證證實為 n_valid=478 小樣本 artifact**——獨立 test split 崩回 ≤ baseline（zlema_10 test 0.032 / wavelet_4 0.037 vs none test 0.040）；僅長低通(butter_0.05/hp_129600/ema_30)在雙 split 邊際穩健（test-MI 0.051-0.065, 1.3-1.6×）但**無 IC 增益**且 1D RL 本就不可交易（L-MO14）。**確認並延伸 L-MO12/L-MO17**：因果預濾波救不回缺失的方向訊號（「噪音已嵌入序列、事後濾波救不回」），訊號住 TF 軸非預處理層。未啟 RL（守 gate）。**【2026-06-05 walk-forward 升級定論】**：依方法論審查重跑——物理時間錨定 filter 參數（脫鉤 window_sizes）+ contiguous K-fold **cross-regime** OOS 於 **full-4M 1MIN（去 slab）** + 加 15min/1h TF + **per-column** IC/MI。**全 5 TF NoGo**（best MI = 1D hp_3d 0.0346±0.017, mean−std 0.018 ≪ 0.05；Stage-1 的 1D 0.10 頭條經 cross-regime K-fold 證實為單切割小樣本膨脹）。**機制性結論（per-column 揭露）**：去噪是**守恆訊號的零和重分配**——RSI/Return/BB MI↑、Regime/Autocorr/Kurt MI↓，net ΔMI≈0（每 TF −0.0000~−0.0012），**任何 filter×欄位×TF 皆不過 0.05**。window_sizes 穩健（1h NoGo 跨 [5,20,100]/[20,50,100]/[50,100,200]）。延伸:因果濾波**不能創造方向訊號,只在特徵家族間搬動守恆量**;ceiling 由取樣率（TF 軸,L-MO13/18）決定。報告 `btcusdt_1min_prefilter_ic/`（closure/tree/reports）。可重用：`prefilter.py`（11 因果濾波+leakage gate）/ `fast_stat_features.py`（向量化精確 StatisticalFeatures **50×**，Autocorr/Hurst 精確、Skew/Kurt ~99%）/ `prefilter_oracle_mi_tf.py` / `prefilter_walkforward.py` / `prefilter_percol_analysis.py` / `prefilter_stage2_1d.py`。 | prefilter_ic 子專案 |
| **L-MO18** | **Processor 版本 × resample TF 矩陣（首次補做「固定 TF 比版本」缺口；過去僅 V3-only/V4-only 掃 TF）**：max|IC| 由 **TF 軸決定、非版本軸**。**1MIN 四版本 v2=v3=v3_mtf=v4 全 0.0577、maxMI 全 0.0172**——**v3_mtf broadcast 不抬升部署 TF 的方向 ceiling**（L-MO09 joint-GBM +1.43pp 來自邊際資訊疊加，非單一特徵 IC 天花板上移）、v4 在 1MIN n_strong 反降(27→21)。版本增量只在**高 TF 的 MI/n_strong**顯現：1hour MI 0.026→0.039(broadcast 帶入 6h Hurst)；1day max|IC| v2 0.176<v3 0.234<v4 0.318（v4 最強=signed WickAsym_100，惟 warmup 截斷 n=1376 打折）。**訊號住 TF 軸不住版本軸**，與 L-MO16 收斂。工具 `tools/mcts_oracle/multi_tf_processor_version_ic.py`。 | obs_edge 子專案 |
| **L-SPOT01** | **OQ-34 spot 決定性實驗：disambiguate 根因 A（缺 edge）vs B（leverage 清算尾部）→ 根因 A 確認、根因 B 非 binding**。spot leverage 50→1 + margin_ratio 0 + 關 funding + 空 settlement（其餘=fix_data Trial 002 baseline，單一概念軸 perp→spot），跑滿 3M / 18 eval。**移除清算尾部（曝險 0.85×、P_liq=0）後 CAGR 仍 −1.0**（前期 13 eval：trade-lose，DA h30 **0.497–0.503=隨機硬幣**、WR 0.50–0.52、Trades ~1900–2194、放血至破產門檻 $2000）。訓練端 `ep_rew_mean` +3.6→+288（sortino 整形）但 eval CAGR 恆 −1.0 → **reward 與真實 EV 完全解耦**；critic 健康（EV 0.42 / value_loss 0.045）→ 失敗不在 RL 層、在訊號層。後期 5 eval（~2.29M 熵衰減相變）轉 **always-hold**：Trades=0、total_assets $39940（純 BTC beta，閉眼 buy-hold，DA 1.0 / Sortino 2.275 為退化 artifact，重現 L-MO15 dichotomy + 驗證 L-V01 best_model 陷阱）。**降曝險全曲線終點一致**：perp 42.5×($1990 清算) → PR=0.5 25×(DA 0.732/CAGR 0) → spot 0.85×(DA 0.50/CAGR −1.0) = **曝險不是 edge 來源**，與 mcts_oracle oracle-MI<<0.3 + GBM +1.43pp 監督端佐證同結論。**降曝險 / position_ratio sizing / leverage 軸永久封死**（spot 端點已證，再調只會同質 NoGo）；唯一出路 = 新資料模態（先過離線 oracle-MI gate ~0.1）。報告 `btcusdt_1min_spot_oq34/`（gate/tree/reports 同目錄）、config `configs/btcusdt_1min_spot.yaml`。 | spot_oq34 子專案 |
| **L-KR01** | **Kronos forecast-as-feature（金融 K 線 foundation model，路徑 A）通過離線 gate 仍無法修補 RL direction-prediction collapse → 三度印證根因 A**。離線 IC/MI gate（lookahead-safe rolling anchor, ctx=512, momentum null 對照, mini 4.1M / small 24.7M / base 102.3M）：**base@1min n=5000 全 horizon GateFail**（IC_edge 強 0.07–0.11 但 MI_edge 全負），唯一存活 **mini@1hour h=240**（n=5000 MI_edge +0.003 margin Keep）。Phase B materialize mini@1hour h=240 → 1min forward-fill → `KronosFeatures`（v2+kronos, 75 feats, pipeline 驗證無誤）→ RL 500K seed=42：**CAGR −1.0、dir_acc h5=0.499（≈隨機）、軌跡與無 Kronos baseline 完全一致 → GateFail-PhaseB 結案**。**機制**：IC/MI gate 驗證「特徵 vs forward-return 相關」≠「RL agent 能用此特徵做對方向」；feature edge 是必要非充分條件，collapse 根在 reward/agent 層（L-MO16/L-SPOT01 根因 A），換 learned-prior 表徵無法繞過。**方法學（重要）**：n=1500 bins=10 的 MI 估計在 \|mi_edge\|<0.015 不可信（base@1min h=5 mi_edge n=1500 +0.010 → n=5000 −0.026，符號反轉；T001 Keep 為假陽性）→ **gate 門檻判定必須 n≥5000 + bins=20**。子 lesson L-KRONOS-01~11（h=1 不可用 / 容量>context / 1hour 最佳頻率 / IC≠MI）見 closure。可重用：`process2npy_kronos.py`（rolling forecast materialize）/ `kronos_forecast_ic.py` / `kronos_ic_report.py` / `core/kronos_features.py`（flag `enable_kronos_features` 預設關）/ `feature_diagnostics/kronos_vendor/`（Kronos 100M model）。 | kronos_forecast 子專案 |
| **L-V5G01~06** | **v5 全特徵 6-gate：單一標的 OHLCV 衍生方向 edge 結構性 NoGo**。窮盡頻域/小波/HLC3/microstructure/volume/MTF/殘差能量 × 大窗口 × 序列模型 × 容量(d128 sweet-spot, d256 過擬合) × regime（否證, dir_hit 均勻 54%）→ 方向天花板 ~54% dir_hit、edge≪7bps、**net Sharpe leverage-invariant**（降 leverage/sizing 不解，印證 L-SPOT01）。gate 006a pooling 只助泛化不助 edge。**但 gate 006b cross-sectional 橫斷面 = 第一個真實新訊號**（MI_LB WF 0.0136→0.035 翻倍）→ 衍生 cross_asset campaign。`principle: P-RL-10`（edge 來源=cross-asset）。 | v5_bigwindow 結案 |
| **L-CA01** | **cross-asset 橫斷面 = 真 idiosyncratic alpha，非巧合/非 market-beta/非模型 artifact——但特徵工程飽和於成本牆下**。兩個獨立對抗測試裁決：(1) **time-shuffle null 過**（CS 與標籤時間錯位後 MI_LB lift +0.021→−0.0085 歸零）→ lift 是真實時間相依非 GBDT 自由度 artifact；(2) **beta-adjusted 殘差（rolling-beta 剔等權市場共因子）lift 完整存活**（+0.0208≈raw +0.0213）且跨 fold IQR 縮小（2.22→1.63 更穩）→ 是 beta-正交的 idiosyncratic alpha 非共因子。但 universe 擴大(A1)/beta-adj(A2)/per-symbol lead-lag(A3) **三軸特徵工程收斂於 MI_LB lift ~+0.021、taker net 仍負**——basket aggregate 已捕捉 cross-asset 方向成分，擴大=加 beta 稀釋、拆 per-symbol 稀釋 gross。**確認為真 ≠ 可交易**：MI 0.034≪0.1 gate、taker net<0、sig_p 0.33-0.47 不顯著。 | cross_asset null/A2/A1/A3 |
| **L-CA02** | **cost 敏感度必須 decouple 標籤成本與執行成本（coupled 是陷阱）**。confidence_gate / dp_solver 的 `--cost` 同時決定 oracle 標籤與評估：直接降 cost → oracle 交易更兇、FLAT 暴跌 → 換成「低成本世界的另一個 oracle」，高 τ coverage 崩到 ~0（假象「降 cost 無效」，coupled maker τ0.7 cov 0.001）。**正解 `--exec-cost`**：dp 標籤固定現實成本（0.0007 模型學的 oracle 不變），只把 economic_ceiling 的 net 評估降到 maker → 測「同一高把握 pocket 換低費率」。任何「降成本是否救活弱 edge」的測試都須這樣解耦。 | cross_asset cost |
| **L-CA03** | **cross-asset alpha = effectively NoGo（maker 刀鋒、零逆選擇容忍度）**。decoupled cost 曲線 augmented τ0.6 net **−5.55(7bps)→+1.07(2bps)**，純 maker 費+完美成交下 **4/4 fold ROBUST net>0**（cov 0.48，saga 首次穩健過 gate，baseline v5-only 在 maker 仍負 → 翻正純來自 cross-asset alpha）。**但 gate-robustness 加 +1bp 逆選擇折讓（→3bps）即把 τ0.6 從 4/4 robust 翻成 2/4 中位數負(−0.27)**。breakeven ~2.5bps、零逆選擇容忍度；1-min 方向限價單必帶逆選擇（掛訊號方向被動成交=逆選擇）→ 實務 all-in ≥3bps → sub-economic。**RL 無法改善執行成本 + saga 所有 RL 在更寬鬆假設下皆 collapse → 不投 Phase B**。**方法學**：cost gate 須跑 per-fold（n_pos_folds）+ 逆選擇折讓敏感度，median+IQR 不足判 robust。前進方向 = 更強訊號源（外圈 order book L2 / on-chain）把 edge 抬離刀鋒、留逆選擇緩衝。 | cross_asset cost gate-robustness |
| **L-FF01** | **TW 1min 分佈漂移主源 = 有號短 period 實體比例（`MS_BodyRatio_1/5` 兩特徵攜帶 domain-AUC 0.917→0.751 的崩塌，單特徵 KL 0.372），與日線主源（長視窗+絕對波動水位）不同構——穩定特徵集不跨頻率**（日線 stable49 映射 1min 無效 AUC 0.943；window-cap 軸 1min 全平勿掃；修正 dist_stable PAPER §5.6「L2 子集頻率不變」→ 僅 1DAY→5MIN 成立）。機制 = tick 粒度/zero-return 佔比隨活躍度漂移，rolling zscore 救不了分母粒度。**Frozen test：分佈穩定選擇在 1min 是決定性 OOS 改善**——full 111 特徵 h5 OOS MI **−0.069（顯著低於 20-offset null band = 漂移特徵主動誤導 OOS）** vs winner 101 特徵 **+0.072**（0.141 nat swing；h1/h60 winner 皆 ≥ full）。**但統計 GO ≠ 可交易**：MI 語意分解（activity=P(ret≠0) vs direction\|move 2-class 雙軌）證 h1 主體 = bid-ask bounce 方向（saga 11-27bps ≪ 60bps）、h5 約半 activity、h60 純 activity → **RL NoGo（瓶頸=observation edge 經濟量級，非 feature/concept drift；1min signflip=0 概念穩定，日線「方向翻轉」失效模式不存在）**。方法學：(i) 1min pooling 的 label 必須完整序列先算再 subsample；(ii) 12 檔 pilot 的 MI 排序不可靠（T001→T002 反轉），資格判定須全基底；(iii) frontier 規則（晚折 MI floor + min AUC）復用自 §5.7 可校準選集。冠軍觀測集 `msr_short_no_stat`（101，`tw_1min_featfilter/t004_sets.json`）為未來 tw 1min 工作預設；`MS_BodyRatio_1/5` 拒絕清單。工具 `family_sweep.py` / `final_mi_probe.py` 1MIN multi-set 擴充。 | tw_1min_featfilter 結案 |
| **L-UG01~04** | **TW 日線 L1 Universe Selection Gate = 非槓桿（drift-targeted 選股死、coverage 假槓桿=量測 artifact；L2 仍是唯一強槓桿）**。4-trial 全對照設計（1308 檔、test 僅 frozen 一次）：**L-UG01** drift-targeted per-symbol 選擇雙側證死——lowdrift400 與 highdrift400 的 pooled train-internal AUC 皆落 size-matched random 帶（0.813–0.822）內；per-symbol 漂移傾向 persistence 真實但弱（n-adjusted ρ 0.12–0.20）且不轉移到 pooled/OOS（pooled 漂移=全市場 regime 共同分量，§5.5 第三次證實）；**任何 L1 比較必須 size-matched random control**（池變小本身升 pooled AUC：rand 帶 n=700/400/200 → 0.808/0.816/0.836）。**L-UG02** per-symbol 相對時間折的 fold 幾何把「歷史長度」偽裝成「分佈穩定」——longhist 唯一帶外（n=200 Δ−0.057 有 dose-response）但 tail-600 calendar 對齊後**翻號**（+0.04）、固定日期 Train→Test 邊界上消失（三池 full109 AUC ±0.006）＝artifact；per-symbol KL 有 n_train confound（ρ−0.49，虛增 raw persistence 近半 0.30→0.12）→ L1 診斷必須 calendar-matched + n-decile 內 rank。**L-UG03** 層級鏡像（L-DS-M2 補完）：per-symbol 層級聯合 domain-AUC 結構性飽和（~1.0 無排序力、persistence=噪音 ρ0.017），效果量 KL 才可用——與 pooled 層級恰相反。**L-UG04** train-internal 晚折 MI 排序不可用於池資格判定：longhist200 train-internal MI 全 h 制霸（h20 唯一 +0.0104）→ frozen OOS 消失（h1/h5 反輸 rand200）；per-symbol anchor-IC floor 同樣失敗（mifloor 候選反更漂 0.833）。**Frozen 正面遺產**：stable49 免費 OOS 改善第三次複現（每池每 h ≥ full109；Train→Test AUC L2 軸 −0.21 vs L1 軸 ≤0.02）；唯一 defensible 池規則=衛生 floor（排 late-entry + coverage≥600 bars + 流動性 p25，free）；`symbol_metrics.csv`（1308 檔漂移/行為/資訊/流動性表）可重用。**RL NoGo 不變**（h1/h5 統計 GO ≈1.4% H(y) 經濟邊際、h20 NoGo、60bps 成本牆）。工具 `universe_gate.py`（metrics/sweep/ladder/align-tail）+ `final_mi_probe.py --symbols-json/--train-test-auc`。 | tw_universe_gate 結案 |
| **L-L3S01** | **TW 1min 主漂移載體 = fill 順序 pipeline artifact（非本質 tick 粒度，精修 L-FF01 機制陳述）**。`MS_BodyRatio_{p}` 零振幅窗（H−L=0）產 NaN，v3 processor「normalize（NaN 經 rolling 傳染 w 窗）→ ffill → fillna(0)」把 NaN 變成 run-length 隨活躍度漂移的 stale-fill 結構；**「先補洞再 normalize」（prefill）即 body1 KL 0.372→0.0053、full-AUC 0.917→0.746，不砍特徵到達 ff 砍特徵路線同一 frontier 點**（發現路徑=診斷工具對 deployed pipeline 的逐條目保真檢查，1.25% 對不上的條目集中處=pipeline 語意動作處）。**L2×L3 是替代品不疊加**（9-cell：prefill 下 drop_body15 多餘 Δ0.0001；兩路同撞 ~0.734–0.75 Shadow/Body 殘餘 floor，對並用免疫）→ 若 processor 實作 `fill_before_normalize` 拒絕清單可退役（stat 家族移除是唯一殘存 L2 增量 −0.012）。**日線 L3 排序在 1min 反轉**（rank270/1350 聯合 AUC 0.788 < zscore100 0.917，日線相反；長窗 zscore w≥270 在 NaN-riddled 特徵退化恆0/KL爆炸；rank 部分救回含 min_periods gap-容忍成分）——合併 L-FF01：**分佈穩定診斷每一層（L2/L3）都必須部署頻率原生執行**。**per-session 標籤協定**：h=60 bar-based label 44% 跨隔夜（稀疏標的 ≪270 bars/session），session-pure 標籤晚折 MI +70~78%（+0.0132→+0.0225，bar_within≈bar_all 證明是標籤協定非組成）；h≤5 零效應；時段分層（size-matched，L-UG01）open30 0.913>mid 0.897 且 body1 KL 均勻 → processor session-reset 不立案。**絕對量級全部仍 ~2% H(y)：RL NoGo 不變**；T004 frozen 依預登記主動放棄（邊際支配 −0.0046 AUC 不值 test 第二次接觸）。穩定 101 集維持現行預設。工具 `l3_session_sweep.py`（NaN-preserving raw cache + 事後 L3 變換 + variant×set 網格 + 4 讀出 session 量測）+ 診斷 flag `data.diag_skip_tail_fill`；raw cache 40 檔可重用。 | tw_1min_l3session 結案 |
| **L-MX01** | **macro 跨資產 lead-lag（1h, 免費 yfinance）3 臂 GateFail — 但 binding 是樣本不是訊號**。承 cross_asset（同質籃子=濾波器），測非同質 macro（股指 NQ/ES=risk-on 流 / 黃金 GC=避險輪動 / 美元 DXY/EURUSD=流動性逆向）lead-lag 能否抬 BTC 1h **gross** edge。三臂三機制全 GateFail：aug<base、MI_LB lift 全負、gross lift 每臂僅 0/3 與 1/3 fold 正；lead-lag max\|IC\| 股指 0.12(反向,~2σ)→黃金 0.016→美元 0.037 皆噪音地板。**根因結構性 2 層**：(i) **yfinance 1h 硬上限 730 天** → 共同窗口僅 **11,281 bars / 15.5 月單一 regime**，baseline BTC v5@1h 自身 MI_LB 已 **<0**（vs 1min 線 +0.013，11K bars 撐不起 probe），加任何外生維度純放大過擬合；(ii) macro→BTC 方向關係本質**低頻/事件驅動/非穩態**（呼應 FOMC macro closure），1h 連續特徵 + 單 regime 抓不到。**誠實邊界（與 cross_asset/mcts 不同）**：本 NoGo **未否證假設本體**——範圍嚴格限「Close-only 淺衍生特徵 + GBDT + 免費 1h 15.5 月」；樣本受限**無法區分**「macro 真無 edge」與「edge 在但測不出」。**方法學**：新外部模態若樣本 < ~5 萬 bar，baseline 過擬合（MI_LB<0）會使 A/B lift 失去裁決力——立 campaign 前先確認 baseline MI_LB>0。**前進**：付費長歷史 1h（Databento 補 2018-21）拉樣本後重跑同 gate，或外圈 L2/on-chain。可重用：`tools/macro_xasset/{fetch_yfinance_1h,macro_probe}.py`（session live-mask + lead-lag + WF gate + exec-cost 解耦）。未測 open thread：macro 過 v2 processor + IC top-k 深提取（mx_001b）。 | macro_xasset 結案 |
| **L-AS01** | **TW 1min sizing/vol-targeting 軸關閉（股票執行域）——統計增量真實但經濟殘值為零；與 BTC sizing 軸互補：BTC 死在統計層（vol 增量=0 於 Trailing_RV），TW 死在經濟層（成本牆 5–32×）**。統計層：穩定 101 集 stacked 於 M0′（14 個 trailing/EWMA/HAR-session 預測子 + tod/bars_left/weekday 的 GBDT）之上，per-session rv60 Δqlike_trim **−0.0254~−0.0273**（null [−0.006,+0.004]、1.7× leak-posctrl power 尺標）、act60 ΔR² **+0.051~+0.055**（≥posctrl）、rvnext 僅 −0.006——六臂（{cacheref,rank1350,prefill}×{101,111}）全複現，**BTC「零增量」教訓不複現**。經濟層（Moreira-Muir 解析 bound，全參數取 GO 有利端）：**結構矛盾=增量載體在 60min 尺度**——bar 級調倉 τ 0.4-0.8/day → cost/gain 11-32×；日調倉換手便宜但增量縮到 rvnext 的 +0.007 → 4.8-22×；唯一 net>0=指數期貨執行（範圍外、上界 +0.09%/y≈0、per-symbol 預報指數層聚合對消未測）。**方法學（水位型目標 probe 協定，可重用）**：(i) 主判準 ΔQLIKE_trim 非 tercile-MI（MI 於持續性水位目標依賴 panel 寬度，3 檔 smoke 連 posctrl 都負）；(ii) `VOL_FLOOR=1e-5`（稀疏標的零 RV 窗 −18σ 離群炸 mean QLIKE 1e5×）；(iii) **季節性歸屬紀律：intraday tod 結構屬基線不屬特徵集**（T002a→b 表面增量被吃 35%；旁證=無 tod 變異的 rvnext Δ 僅 1/6）；(iv) 增量 null=feature-block roll 與 delta 同向。H3 否證：L3 臂對 sizing 全等價 → 部署維持 cacheref×stable101 零改動；`fill_before_normalize` 不立案。T004 frozen 未跑，**post-2022 test 期完好（仍僅被 ff T004 用過一次）**。工具 `act_sizing_probe.py`（targets/increment）+ `act_sizing_bound.py`（解析 bound）。 | tw_1min_actsizing 結案 |
| **L-RC01** | **Regime-conditioning 非槓桿——資料集軸（L1/L2/L3/L4/conditioning）宣告全關；TW 日線分佈穩定可達上限 = stable49 0.807 floor**。三個因果可計算、Train-early 校準的 z 候選（市場 vol 2 態 / 市場 MA×ATR 4 象限 / per-symbol 4 象限）× 預註冊 A/B/C 三判定全死（981 檔衛生池、test 依 D 規則未接觸）：**(A)** 市場級條件化使 within-state 早/晚 AUC 不減反增（stable49 0.812→0.850/0.860，大半被 shuffled-z null 復現=切 episode 機械效應）、sym 級=純 null（+0.004 帶內）；**full109 機制 cell within-state 仍 0.997+ = 離散 regime 態吸收不了連續 vol 水位座標的漂移**——漂移不是離散定態混合，是態內連續非穩態。**(B)** 條件 MI 0/9 cell 過判準；唯一殘跡 mkt_vol2 Δ+0.0015~+0.0043 nats ≪0.005 實質門檻（h20「較不負」與 longhist h20 殘跡同構，家族第二次出現）；**global-fit ≥ state-fit = z 未解鎖全域 tabular 模型學不到的條件結構**（顯式切態只損失資料）；sym real Δ 一致**低於** shuffled null（真實態邊界=波動轉折處主動有害）。**(C)** episode run median 4–11 天 ≪20 天 gate（p25 1–2 天）、佔比年級全有/全無（VolHigh 2019=0.06→2021=0.95）=條件化在 calendar 退化為切世代，online 不可用。**方法學（可重用）**：條件化比較的正確 null = **shuffled-z（循環滾動）**——保佔比+episode run 結構、破壞對齊，天然 size-matched + calendar-episode-matched（L-UG01 的 conditioning 推廣）；最低標配另含 calendar-split 對照（L-UG02）+ full109 機制 cell。**資料事實**：raw 宇宙覆蓋斷崖——僅 ~44 檔回溯 2012，橫斷面 ≥100 檔自 2017-06 成立，市場級橫斷面量有效域=2017-06+。RL NoGo / h1/h5 經濟邊際 / h20 NoGo 不變；**saga 資料集研究線正式終局，唯一未否證前進=觀測模態外移（跨資產/order book/on-chain）**。工具 `regime_conditioning.py`（zbuild/sweep/mi）。 | tw_regime_conditioning 結案 |
| **L-3C03/04** | **v5 全聯集特徵集（139 欄）在監督端不破 v3-94 天花板——特徵表徵軸（v3→v5）監督 probe 關閉；junk-dimension 對照臂成為加特徵 probe 標配**。同 3-class label 同 HGB 同折（Date 重對齊 offset 1340 + 載入 epoch assert），V5 per-fold 配對增量 h1/5/30/60 全負或**劣於 45 維 roll/shuffle 純噪音 junk 臂**（K1 ARTIFACT：新維度稀釋 V3core > 新資訊；junk 本身 \|Δ\|≤0.006 ≈ no-op = L-KEMB-03 可執行化）；唯一正位移 h240（medΔ +0.0102）跨折 2/4 負且觀測 0.0716 距 label-roll null 帶 p95 0.068 僅 0.004。家族 permutation：V3core ~92% 訊號、MTF 唯一真小貢獻（+0.018 最佳折、跨折不穩，L-MO08/09 量級不足）、Signed/Ehlers/Spectral/Wavelet/Residual≈0。**排序基準維持 v3-94 + 3-class score**；監督端 OHLCV 單標的六軸（特徵/切分/成本標籤/標籤形態/不平衡/表徵版本）窮盡。**L-3C04**：前輪 E2 邊界格（W0/h1/c10 2/4 折正）v5 下 0/4 不複現=fold-artifact 疑似。**警示**：sic null 帶隨 h 單調升（h240 c10 p95=0.068），長 horizon IC 判讀必對 null；`mtf_broadcast_specs` 預設值在 params.py 與 DEFAULT_SPECS **兩處**須同步改。 | gbdt_3class_v5 結案 |
| **L-3C05** | **class weighting × 特徵集交互 = null 到負；不平衡處理軸終局關閉（L-3C02 第三次確認，外推至 v5）**。使用者假說「v5 細節特徵（Residual 等）被 flat 主導 loss 掩蓋、balanced weighting 解鎖 ±1 判別力」2×2（v3-94/v5-139 × W0/W1）per-fold 配對直測否證：corrected 判別力 Δint 全 5h 為 0 量級或負（唯一 GI-2 h5 邊際 +0.0020 ≈ 折間 IQR/28 不構成訊號；h240 交互顯著負 −0.0153 = flat 極少數時 weighting 主動有害）；**決定性反證 = 通道分解**：h1/h5 微小 MI 正位移集中在 M（幅度/校準鄰接）通道，D（方向）通道與 per-class AUC（rank-based 判別力直讀）全面持平或降（h1 Δauc±1 −0.010/−0.016），而 operating point 照常大動（h1 n_trades 21.4×、dose-response 隨 flat 佔比單調與 v3 前輪同構）= **weighting 只動校準與出手點、從不動判別力、與特徵集無關**；L-3C02×L-3C03 在交互項上不互救。未來 operating point 需求一律 prior correction / threshold 移動，不重訓。**方法學**：階層分解讀數（mi_lb_M/mi_lb_D/auc_ovr_±1，零額外 fit，probe `--hier-metrics`）首戰即裁決主力，reweighting 類 probe 標配；HGB 凍結 seed 重現 bit-identical（max\|Δ\|=0）→「重現補讀數欄」模式零風險；posctrl strict（test 端非退化）10/10 修復。經濟三會計第七次全負。 | gbdt_3class_w1v5 結案 |
| **L-AL01/02** | **動作型標籤軸（顯式平倉類 / r_h 量化細分）監督端關閉——出場資訊與進場同源；robust-label 效應在 3 bins 飽和**。4C/5C（ε=c/2 雙門檻量化 {−c,−c/2,+c/2,+c}，外圈 bin 與 3C 逐字同構、零洩漏零路徑依賴；方案 (a) 位置條件 ≡ (c) r_h 條件式的收斂形式，(b) DP oracle 依 MCTS NoGo 剔除）× {v3-94,v5-139} × h{1,5,30,60} × c{5,10,20} 144 cell：主 score 對 3C baseline per-fold 配對 **16/16 Q1<0**（細分稀釋不增益，v5 面最深 h1 −0.012）；argmax **從不選出場類**（close_pred_frac 15/16 <0.5%、5C 全 0）→ E2 ≡ 3C hysteresis，經濟 16/16 負 + 結構性改善 0/16 + rt_net 恆 −8~−10bps/RT（**第八次經濟死**）。**決定性證據**：ε=c/2 使 5C(c=10) 內切點 = 3C(c=5) 外切點，5CV3/h1 score_ic_full 與 3C c5 score_ic **逐折同值（f1/f2 至小數 4 位）**＝「出場資訊」= 同一 r_h 更低門檻的重推導，零新內容；h1 唯一正 mi_lb_X 由此完全解釋且跨折翻號。**r_h 單源標籤的類別工程（bins/切點/方向拆分）至此窮盡**；出場時機要成真軸需 r_h 外資訊源＝撞根因 A。**L-AL02（方法學）**：binary 通道 MI 的 label-roll null（fast-HGB）因校準不對稱給**負 p95**，「觀測負值>null 負值」不是訊號（本輪 GX 機械 16/16 全為此假象）——MI 類 gate 凍結前必查 null 帶符號，遇負帶以 rank-based AUC 交叉裁決（auc_cl 0.53-0.58=同 score 量化 bin 可分性，非獨立通道）或改同容量 null。細分標籤 probe 標配檢查：score_full 對既有低門檻 baseline 的逐折同值＝免費「資訊同源」檢驗器。 | gbdt_actionlabel 結案 |
| **L-TT01/02** | **出場時點軸關閉——路徑時點（time-to-extremum τ）含真實但不可執行的獨立成分；r_h 端點 + 路徑時點雙面窮盡，單源 OHLCV 標籤資訊軸（監督端第九軸）整體終局**。τ* = argmax/argmin_{1..W} C[t+k]（無條件雙通道、5-bin 序數反正弦近平衡、c-解耦）× {v3,v5} × W{60,240} 6 gate cells：**GT1 6/6、GT2（有號 r_W 五分位分層）6/6——saga 首次新標籤軸統計雙 gate 全過**（IC med 0.091–0.137 vs null 0.022–0.046；分層 0.063–0.072 vs 0.019–0.035）；post-hoc 三重控制：corr(τ̂, 方向score)=0.80、方向 proxy 拿走未條件 IC ~88%（L-AL01 路徑版量化），但 **partial IC（控方向score+r_W）= +0.085、20 層分層不衰減 = 獨立成分為真**。**經濟死因 = U 型條件分佈期望值收縮**：τ̂ std 2.9（p5–p95 24–34）vs τ* std 20.3（1–60），TAU 臂 ≈ MARG（固定 median 出場）每 RT 差 <0.5bps，GT3 0/2、E2 全負 rt −7.6~−10.1（**第九次經濟死**）→ IC 轉不成出場決策離散度；**未來時點/擇時 probe 統計 gate 必配 decision-dispersion 讀數，IC 單獨會給假 GO**。復活條件 = 新資訊源壓尖條件分佈或成本 <1bp/RT（皆根因 A/執行域）。**L-TT02（方法學）**：(1) oracle-exit E2 恆正 = 噪音 selection premium（E[max]~σ√(2W/π)；ORACLE−MARG ≈ +29bps/RT ≈ 全部 headroom，FIXED−MARG ≈ +1 才是真時點尺度效應）——oracle gate 只可當 kill switch（G0 模板 4min 零訓練），絕非 upside 證據；(2) **凍結 gate 前必跑 label 端零 fit 同源 corr 表**：先驗猜同源=幅度，實測 corr(τ*, 有號 r_W)=±0.70 而 |r_W|≈0（窗內漲→峰靠後 = 幾何必然）→ A1 記名修訂（Stage 1 前、收緊）把 GT2 換成有號分層，否則 6/6 GT2 = 方向洩漏假 GO——**路徑泛函的預設同源通道是方向不是幅度**；(3) L-AL02 二次複現（5-bin τ MI null 帶 6/6 全負，rank-based 主判準預先免疫）；(4) 反正弦律 = time-to-extremum 的正確 null 幾何（RW bin 邊際與 BTC 實際幾乎重合 = τ 分佈本身零資訊）。 | gbdt_tte 結案 |
| **L-TT03** | **出場時點軸二次確認（K2b，用戶指示重開 L-TT01 的否證性 probe）——期望值收縮不是標籤形態/通道結構 artifact，條件分佈本身高熵才是第一性來源；loss 幾何是有限但真實的離散度槓桿**。τ 回歸重編碼（y=τ/W、HGBRegressor、c-過濾 |r_W|>10bps、W{30,60}、dual vs single τ_u=argmax|C[t+k]−C[t]|）：**squared 臂 span ratio 0.170–0.171 = 第五輪序數期望值 0.17 精確複製**（序數 vs 回歸在均值幾何下同構；c-過濾 coverage 0.69–0.77 對壓尖無效）；**absolute（median）臂離散度 ×1.3–1.9 於 9/9 配對 cell 系統性成立**，但 quantile 診斷 predicted IQR p50=0.667 ≈ 邊際 0.700（95%）= 特徵未壓縮條件不確定性，天花板封死——18 cells 僅 v5/W60/τ₊ 貼線過 GT-D（0.414 vs 0.4）且該 cell TAU 臂照樣 −8.76 rt。**GT-D 必要非充分**。統計層第三次全活（GT1 18/18 IC 0.082–0.156；GT2 有號+|r_W| 雙分層並取 18/18）；GT3 0/8（TAU rt −8.4~−9.7、TAU−MARG |差|≤0.7bps/RT=×1.8 離散度兌換的全部，**第十次經濟死**）。**side-matching 分解（Q-E）**：ORACLE_single W60 +3.81 vs ORACLE_dual +17.89、W30 翻負（G0a fail）——**出場擇時 headroom 大宗由側配（=方向資訊，L-AL01 家族）承載，非時點資訊**；τ_u 同源翻面（corr(τ_u,|r_W|)≈+0.46、方向≈0）+ 有號編碼三候選=方向 proxy（tau_diff corr +0.79，設計層否決）。方法學：posctrl_reg 雙讀數（rank IC≥0.5 ∧ span≥0.5，證 GT-D 讀數 powered）、quantile 對=條件熵直接量測（2 fits 定案）、條件標籤滾 null 時標籤與過濾遮罩同 offset 聯動、G0 per-(structure,W) 拆組。復活條件收緊：新資訊源須實際壓縮 τ 條件 IQR（qdiag 可驗）或成本 <1bp/RT。 | gbdt_tte_reg 結案 |
| **L-HP01** | **HGB 超參數（容量/正則/boosting）軸關閉——凍結點非 artifact 來源，前六輪全部統計層結論獲容量軸免疫背書；「欠擬合側」假說反向否證**。六輪凍結點（max_depth=4/max_iter=400/lr=0.03/l2=5/leaf=40，第一輪沿襲 frozen-IC 慣例從未調過）以 random-30（seed 42 採樣器+全精度 literal 凍結+cost guard 8×）×嚴格 train 側 inner-val 選擇（343560/1440/115000 尾段切割、兩段式 fold0 全篩→top-8×4 折）直測：**fold-0 inner top-8 全部比凍結點輕**（2.5–16 有效 boosting 單位 vs 凍結 12），高 boosting/容量配置（40–371 單位）**單調墊底**（sic 0.069–0.086 vs C00 0.120）＝ 400×0.03 對 460k×94 已在高原頂部、容量向上是懸崖；winner H22（輕 4×）inner Δ+0.00627（本身在配對 Δ-null 帶 ±0.02 內）→ test 配對 Δ h60 med −0.00217/h30 −0.00408（GT-H1 0/3），inner→test 收縮 −0.0084＝winner's curse 直測；**GT-H2 fail 反向**（winner 條件 IQR ratio 0.970/0.985 > C00 0.953）＝ τ 條件熵對容量雙向不敏感（L-TT03 三次確認，tte 復活條件未觸碰）；C00 三重 bit-identical（test 8/8+qdiag 錨）；錨不換。與 TW bias-variance/L-3C03/composite ceiling 同族＝**跨市場第三例「容量非瓶頸且反向有害」**，資訊論天花板解釋鏈加固。**方法學**：train 側選擇+配對 Δ-null（20 offsets×雙真 kwargs cap 120k）取代 null-of-max＝curse 方向保守化的誠實 gate 模板；帶種子採樣器+literal 凍結+復現 assert＝random search 與預登記相容；**sklearn 陷阱：`max_leaf_nodes` 預設 31 在 depth≥6 反綁，depth 軸必同抽葉數軸**；cost_mult（∝iters×有效葉數）+50k dry-run 校準（ratio 1.33）；posctrl tied-column retry 必內建（第三輪教訓新工具重演）。 | gbdt_hgbparam 結案 |
| **L-HP02** | **超參數 × v5 特徵集交互 cell 關閉——L-3C03 獲超參數不變性背書，v5-139 監督端表徵軸雙重終局；「工作點錯配」假說否證；交互軸家族（L-3C05/L-KEMB-03 系）第三例 null**。第八輪 2×2 消費 {v3-94,v5-139}×{C00,per-pv tuned}（H01–H30 原文沿用 + S31–S36 高 l2 特化補充臂 seed 43、junk-139 完整對稱選擇協定、v3 側 0 fits 全引 TSV+讀檔 assert）：**v5 winner S36（d3/11 葉/l2 69.9）確實落高正則象限＝「v5 需不同工作點」為真，但 junk 臂純噪音 +45 維完整複現同一高 l2 偏好（S31/S36/S32 兩臂皆前五）＝維度計數效應非訊號解鎖**；GT-V2 0/4（v5_tuned−v3_C00 h60 med −0.00618/h30 −0.01244、Q1 −0.01494、**條件4：v5 tuned-gain −0.00030 < junk tuned-gain +0.00198＝表面調參增益連噪音 artifact 帶都進不去**）；GT-V1 交互項 med −0.00182（fold IQR 0.023 折間翻號）；GT-Q 未觸碰＝L-TT03 第四次確認（S36 0.964/0.996 > C00-on-v5 0.861/0.953；C00-on-v5 f0 0.8613 saga 首見 <0.90 但 post-hoc f1 0.9528 否決兩折確認形＝fold-0 特異，與 MTF 死區同折）。**方法學**：junk 臂升級為完整對稱選擇協定＝選擇端 curse 直接量測（inner +0.0045/test +0.0020 帶＝未來「加維度+調參」宣稱的預設門檻，成本僅 ~35min）；0-fit 引用面+literal 讀檔 assert（32 cells）＝跨輪配對零成本模式；跨載體配對 Δ-null 帶寬 ±0.038（同載體 ±0.02 的 ~2×，兩臂不確定性不相消）；fold-0 排序穩定性讀數（v5 +0.524 vs junk +1.000）實證 MTF 死區 caveat 為 v5 特有。監督端第 12 軸關閉；排序基準維持 v3-94+C00；錨不換。 | gbdt_hgbparam_v5 結案 |
| **L-TQ01 / R-TQ01** | **R-TQ01（記錄件）：maker 執行域可行性立案——saga 首次經濟 gate 通過，且屬 v3-94 深尾非 v5**。「排序活尾巴死」需載體限定：GT-E（v3_C00，h60，c10，maker2 RT，**部署誠實門檻**=train 視窗尾段 115k \|score\| 分位）4/4 全過——top1% per-fold net +24.10/+16.51/+5.64/+11.95（Q1 +10.37）、top5% med +3.93、f0 +13.96 > label-roll null p95 +3.09、E2 式叢集去重 med +8.05；taker10 下 med 仍 +6.23（3/4 折）、h30 4/4、maker4 不敏感。v5_C00 3/4 fail（E1 被 f1 −8.85 肥尾折壓死＝07-20 逐筆分解 session 複現；junk 載體 test top5 全正 med +2.99 佐證尾部品質屬 v3 真欄、v5 高維稀釋連深尾一起傷）。**立案≠可交易**：容量 ~每天 4–6 叢集×1–2min、滑價/maker 成交率/逆選擇全未測；不重開 RL/sizing/已關軸；後續執行域驗證對象=**v3_C00 凍結錨 top1%@maker**（訊號層零需求，瓶頸純執行層）。錨點 proba npz 入 repo（NoGo 慣例修訂：改會計免重跑）。**L-TQ01：經濟判準選擇軸（監督端第 13 軸）null 關閉 + tail-selection curse 首刻度**。inner net(top5%@maker2) 取代 score_ic 重跑七/八輪選擇協定（H01–H30+S31–S36 原文 0 新採樣）：GT-T 0/4——v5 winner H02（d8/108 葉/lr0.29，sic 後段班）inner Δ+6.80bps → test Δ**−1.38**（收縮 120%），連 junk 帶都進不去；junk 對稱協定 curse 帶 **inner +3.86 / test +1.36 bps**（vs L-HP02 score_ic 帶 +0.0045/+0.0020，相對訊號尺度寬約一個量級）＝未來 tail/經濟讀數+選擇宣稱的預設門檻。**機制**：tail 判準自由度=net 折間方差×「門檻分位數×score 分佈形狀」交互（H02 τ₅%≈0.86 vs C00 ≈0.3，in-sample 過信→極端門檻→inner 賭中窄尾，test 入選僅名目 21–46%）——score_ic 為分佈形狀不變量無此項，故 tail 帶必然更寬。**盲區真實但不可經選擇收割**（v5 兩判準 rank ρ +0.457、junk +0.003；S36 深尾四折全正含 f1 +17.54 的記錄件即盲區存在證據）；fold-0 MTF 死區最重體現（v5 top-8 f0-vs-f123 排序 ρ −0.120，S36 f0 未晉級）。**方法學**：深尾 battery 常備化（`--topq-metrics`，q{1,5,20}% 預登記、叢集去重會計、maker4 敏感度欄）；部署誠實門檻偏置方向**載體依賴**（v5 鬆 2.3×/v3 緊，「必然保守」先驗否證，tail probe 一律 train/test 分位雙報）；junk 對稱協定為 tail 類選擇紅線（~70min）。排序基準維持 v3-94+C00+score_ic；六度 bit-identical 零事故。 | gbdt_topq 結案 |
| **L-XD01 / R-XD01** | **L-XD01：operating point 部署誠實選點軸（train-tail 資訊面）關閉——in-sample 選點偏置是雙向的，方向不可先驗預測**。第十輪（execdom）對 R-TQ01 錨做絕對座標化（p_side=交易方向類機率）+ 部署誠實選點（τ*=min{τ: train-tail net@mk2≥+10bps 且 n≥500}）：GT-F **1/4 FAIL**——train-tail 是 in-sample 樣本、整條 net curve 幾乎處處 ≥+10bps（f3 網格底 0.340 即 +10.40），min-τ（容量優先，凍結理由=避開 L-TQ01 尖點 curse）滑到最寬點（覆蓋 79–99% test bar），test 單點 net ±1.5bps（Q1 −1.58/tk10 med −8.43/f0 +1.08<null p95 +3.09）；\|score\| 對照臂同型 1/4=座標無關。與 L-TQ01（in-sample 過信→過緊，test 入選僅名目 21–46%）合併：**過緊/過鬆兩方向皆已見失敗例**——未來任何「部署時如何選 τ」方案，選點段必須與 fit 樣本不重疊（walk-forward 持出段/inner-val），train-tail 讀數只可當記錄；test 側同規則 τ* 錯位 +0.15~0.30（f1 無解）=偏置量刻度。post-hoc p_side 0.650 四折全正（+20.84/+17.75/+29.30/+19.29）複核成立但屬 test 分位洩漏形，gate 永久禁用。**R-XD01（記錄件）：OHLC 執行 bracket 未決（樂觀正/悲觀負），執行風險定位到出場腿**。Phase 2 零 fit fill proxy（fallback=第九輪 q=1% 錨，叢集去重首 bar；net_all med +8.05=R-TQ01 去重 literal 零 fit 復現）：**進場端良性**——fill rate 89.5–96.5%（穿價格）/93.3–98.9%（touch 格）=maker 未成交風險非瓶頸；逆選擇直測 E[side·r\|filled]−E[side·r\|all] med **−0.48bps**（最重 f0 −2.31）=L-CA03 刀鋒未實現；filled-only（穿價+Close 出場）四折全正 med +8.59；taker next-open 退化 −0.13≈零。**出場腿=全部剩餘不確定性**：worst-of-exit-bar 計價退化 −6.3~−8.6bps/折（=bar 單邊振幅≈edge 尺度），悲觀格 Q1 −1.48 FAIL→bracket 未決（分支②）。義務產出=L2 需求規格書（優先序：出場時刻 L1 bid/ask（mid±half-spread 實測）> aggTrades 佇列/mid 漂移直測；aggTrades 免費 data.binance.vision 可先行）。**方法學**：錨點 proba npz+OHLC 直讀 v3 npy 欄1–4（raw↔v3 Δ=100）=零 fit 執行 probe 模板；battery_from_mask（t9 會計泛化任意 mask，bit-identical assert）；train-tail p 流入 npz（p_tr/r_tr/pos_tr）供未來選點研究零 fit。R-TQ01 維持立案（邊界精修）；不加冕；bit-identical 第七度零事故。 | gbdt_execdom 結案 |
| **R-TH01** | **R-TH01（記錄件/立案）：持出段選點可部署——saga 首次部署誠實選點 gate 通過（GT-F′ 4/4），L-XD01 處方有效性直接驗證**。第十一輪對 v3_C00 錨執行三面 frontier（heldout=inner-val 新 8 fits/insample=第十輪 p_tr/test=第九輪 npz；幾何紅利：inner-val ≡ train-tail 同段 bars（343,560+1,440+115,000），heldout↔insample **逐 bar 配對**、偏置量測零混淆）：**主命題答案=部署誠實經濟門檻（med≥+10bps@mk2）≈ p_side 0.600**（test 事後真值 0.620 差一格；insample 面 0.450=幻覺差 4 格）；**in-sample 偏置首個逐點刻度**（同段配對 Δ）τ0.400 +8.79 → τ0.700 +63.10 bps 隨門檻單調放大。GT-F′（τ*=min{τ: inner-val net@mk2≥+10 且 n≥200}=[0.700/0.480/0.620/0.600]）4/4：test net@mk2 [+30.62/−1.29/+14.39/+6.47] Q1 +4.53、tk10 med +2.43、n 全過、鄰點 lo/hi med +7.40/+6.87 同號→R-TQ01 operating point 升級（inner-val 選點,p_side 絕對座標）。**三個誠實邊界**：(1) 映射誤差貼線（med\|E\| 0.075 vs 折間 IQR 0.070，主源 f1：heldout 自 0.480≥+10、test 0.650 才轉正=held-out 化修 fit 重疊、修不了 fold 間 regime 差異，立案是組合層非逐折保證）；(2) **叢集去重會計僅 2/4 折正**（[+24.72/−1.45/−1.97/+3.04] Q1 −1.58=部署單位下顯著弱化，L2 範圍）；(3) f1 承諾 +11.67→實現 −1.29（MTF 死區折第五次同型）。**方法學：三面同框協定=未來任何「部署時選 τ」宣稱的標準模板**；in-sample 面永久只當偏置對照臂。npz 補 p_iv/r_iv/pos_iv 三面 p 流齊備；h30 inner score_ic 新錨（第七輪僅 h60 調參）；h60 inner 對第七輪 literal 4/4 逐位、insample/test 面 192 列對第十輪 TSV 逐位=第八度零事故。不加冕；L-XD02 未觸發；唯一前進=L2 執行裁決案（出場腿+去重單位一併裁決）或新資料模態。 | gbdt_tau_heldout 結案 |

---

## §D Campaign 時間線與資料夾地圖

| # | 資料夾 | 期間 | 範圍 | 最佳 | 狀態 |
|---|--------|------|------|------|------|
| 1 | `btcusdt_1min_PPO` | 04-15~19 | PPO Trial 003–020 | Trial 015 Sharpe 2.662 | 已被 #3 取代（combined regime） |
| 2 | `btcusdt_1min_PPO_Network` | 04-23 | Network 架構 Trial 001–015 | hidden=256 Sharpe 8.116 | ⚠ combined regime，已失效（見待解問題） |
| 3 | `btcusdt_1min_PPO_Network3` | 04-27~05-04 | Network+PPO Trial 001–023 | Trial 013 CAGR 4.185 | ⭐ **V1 線最新權威**（PPO/Network 冠軍來源） |
| 4 | `btcusdt_1min_realtime_dataprocessor_v2` | 05-05~07 | V2 data Trial 001–005 | Trial 002 | ⚠ 已失效（valid leak，L-D05） |
| 5 | `..._v2_fix_data` | 05-07~10 | V2 clean split Trial 001–006 | Trial 002（**yaml 鎖定**） | 結案：結構性失敗（L-D05~D11） |
| 6 | `btcusdt_1min_tagV2_5_1_baseline` | 05-12~13 | baseline 重建 Trial 001–010 | — | 結案：確認 #5 結論（L-V01~V04） |
| 7 | `btcusdt_1min_p0v2` | 05-14 | P0 obs fix + V2 診斷 | — | 診斷：$1995 slow-bleed |
| 8 | `btcusdt_1min_longShort` | 05-14~20 | long_short Trial 001–019 | Trial 015 Sharpe +1.1 / CAGR −1 | 結案：reward 軸窮盡（L01~L18） |
| 9 | `btcusdt_1min_nocost` | 05-27~28 | trading_cost=0 + 5 reward shaping 軸掃描 | trial 008 Sharpe 3.38 (L-D09 artifact) | 結案 STOP：cv2/sortino CAGR ≤ 0 ceiling 跨軸跨 seed 跨訓練長度確診（L-NC01~09） |
| 10 | `btcusdt_1min_mcts_oracle` | 05-30~06-02 | Phase 1 DP V* → 2'(a/b/c) 訊號層 → Phase 2 aux head → Phase 3 決策 → V4 features → Path B 高 TF RL（4H + 6H/12H/1D）| Oracle Sharpe 16.7–24.4；V3+MTF +1.43pp；cross-TF MI 1MIN 0.013→1D 0.059 | **Phase 2 + Path B 皆 NoGo**（L-MO11/14/15/16）：aux head 3M（1MIN）+ 高 TF 4H/6H/12H/1D 500K 全 always-hold collapse；雙 root cause（A=observation 缺訊號 / B=leverage-50 清算尾部），TF/reward/feature 三軸窮盡；唯一未動槓桿 = leverage（紅線）→ 全局 kill，待用戶定奪（解除 leverage / 換標的 / 結案）。見 closure.md |
| 11 | `btcusdt_1min_obs_edge` | 06-02~03 | 1MIN 同序列頻域再表徵 + 版本×TF 矩陣 + Tier 1 外部模態 gate | — | 結案 NoGo（L-MO17/18/19）：頻域再表徵/版本/免費 Binance 外部模態皆未過 gate |
| 12 | `btcusdt_1min_prefilter_ic` | 06-03~05 | 因果價格 pre-filter（11 濾波家族）× 參數 × TF(1MIN/15min/1h/6H/1D) Layer-1 IC/MI；Stage-1 單切割 → walk-forward cross-regime per-column 升級 | none 復現 ceilings；best MI 1D hp_3d 0.0346 | 結案 NoGo（L-MO20）：全 5 TF < 0.05 gate；per-column 揭露去噪=守恆訊號零和重分配（RSI↑/Regime·Autocorr↓, net ΔMI≈0）；Stage-1 1D 頭條為小樣本 artifact；window_sizes 穩健。未啟 RL。見 closure.md |
| 13 | `btcusdt_1min_spot_oq34` | 06-02~03 | OQ-34 決定性實驗：spot（leverage=1、無清算）隔離根因 A（缺 edge）vs B（清算尾部）| 前期 trade-lose CAGR −1.0/DA 0.50；後期 always-hold $39940 純 beta | 結案 PASS gate（L-SPOT01）：**根因 A 確認、根因 B 非 binding**——移除清算後仍全損；降曝險/sizing/leverage 軸永久封死。原存於 `exp/btc1m-kronos_forecast`，06-04 回填主線。見 reports/spot_001.md |
| 14 | `btcusdt_1min_kronos_forecast` | 06-02~03 | Kronos foundation model forecast-as-feature（路徑 A）：離線 IC/MI gate（mini/small/base × 1min/15min/1hour × h=5~240）→ Phase B mini@1hour h=240 RL 500K | base@1min IC_edge 0.11（MI 全負）；唯一存活 mini@1hour h=240（MI_edge +0.003）；Phase B CAGR −1.0 | 結案 GateFail-PhaseB（L-KR01）：forecast 特徵通過離線 gate 但 RL 與 baseline 無異，印證根因 A；n=1500 MI 假陽性（須 n≥5000+bins20）。最終 code+報告 06-05 整佐回 autoresearch，分支封存 `archive/kronos`。見 closure.md |
| 15 | `btcusdt_1min_mcts_v5_bigwindow` | 06-09 | v5 全特徵聯集 6-gate：單一標的 OHLCV 方向 edge（序列+大窗口+容量+regime+pooling）+ gate 006 cross-sectional 橫斷面 | 單一標的 NoGo（~54% dir_hit, edge≪7bps, net leverage-invariant）；006b cross-sectional MI_LB WF 翻倍 | 結案（L-V5G01~06）：單一標的 OHLCV 方向結構性 NoGo；**cross-sectional = 第一個真實新訊號** → 衍生 cross_asset campaign。見 closure.md |
| 16 | `btcusdt_1min_cross_asset` | 06-09~10 | cross-asset 橫斷面 edge：null/A2(beta-adj)/A1(universe)/A3(lead-lag) + cost decoupled + gate-robustness | cross-asset = 真 idiosyncratic alpha；特徵工程飽和 MI lift ~+0.021；maker τ0.6 4/4 robust +1.07 但 +1bp 逆選擇翻負 | **結案 effectively NoGo**（L-CA01~03）：真 alpha 但 net>0 僅存於 maker≤2.5bps+零逆選擇刀鋒；不投 Phase B；前進=外圈資料。見 closure.md |
| 17 | `btcusdt_1hour_macro_xasset` | 06-11 | 非加密 macro lead-lag（1h 免費 yfinance）：A1 股指 NQ/ES → A2 黃金 GC → A3 美元 DXY/EURUSD；session live-mask + WF K=3 gate | 3 臂三機制全無 gross-lift（aug<base）；lead-lag IC 0.12→0.016→0.037 噪音；baseline 自身 MI_LB<0 | **結案 effectively NoGo / §10 early-abort**（L-MX01）：3 連敗但 binding=樣本（11K bars/15.5 月）非訊號，**未否證假設本體**；A4 未跑；前進=付費長歷史補樣本。見 closure.md |
| 18 | `crypto_universal` | 06-11 | **問題重構**：頻率/成本 regime（1H/4H/1D）× breadth（universe9）× zero-shot universality；全離線 G1→G2→G3→A4→OOS | rule TSMOM 4H L=168h + vol-sizing；G1 60/66 / G2 規則 4×GBDT / G3 B_eff 2.52 / **OOS 18mo net@maker +12.6%/yr Sharpe 0.22** | **結案 G1-G3 全 PASS + OOS 不否證**（saga 首個 OOS 淨正載體）；oos/dev ratio 0.18 不加冕；不投 Phase B，走 live 監測/擴 universe。見**獨立 config 區段（下）**+ closure.md |
| 19 | `feature_diag/tw_universe_gate` | 07-04 | L1 Universe Selection Gate（TW 日線 1308 檔）：per-symbol drift/behavior/info 指標 → persistence gate → 11 候選池 × {full109, stable49} × rand/highdrift/longhist 對照 → 機制分離（ladder + calendar 對齊）→ frozen 2×2+control | longhist200 自然設計 AUC 0.7791/MI 制霸——但 calendar 對齊翻號 + frozen OOS 消失＝artifact | **結案：L1 = 非槓桿**（L-UG01~04）：drift-targeted 雙側落 random 帶；Train→Test L1 ≤0.02 vs L2 −0.21；stable49 免費改善三次複現；衛生 floor 即全部；RL NoGo 不變。見 closure.md |
| 20 | `feature_diag/tw_1min_l3session` | 07-04 | L3 normalization 1min 原生重掃（11 臂、NaN-preserving raw cache + 事後變換）+ L2×L3 交互 9-cell + per-session 效應量測（4 MI 讀出 + size-matched 時段分層）；T004 frozen 依預登記主動放棄 | prefill×msr101（0.7339/+0.0472）train-internal PICK；sess_pure h60 MI +70~78% | **結案：fill 順序 = 主漂移載體**（L-L3S01）：pipeline artifact 非本質 tick 粒度；L2×L3 替代不疊加、拒絕清單條件性可退役；日線 L3 排序 1min 反轉；h≥60 監督 probe 預設 per-session label；RL NoGo 不變。見 closure.md + PAPER.md |
| 21 | `feature_diag/tw_1min_actsizing` | 07-04~06 | h60 activity/vol-clustering 成分接 sizing/vol-targeting 軸（離線監督式）：T001 目標/基線地圖（4 per-session 目標 × 14 trailing/EWMA/HAR-session cell）→ T002a/b 增量 kill gate（+tod 季節性校正基線）→ T003 解析經濟 bound；T004 frozen 未跑（H4 kill） | 統計增量存活：rv60 Δqlike_trim −0.026（1.7× 尺標）/act60 ΔR² +0.05；經濟 bound 全股票執行格 net≤0（c/g 4.8–32×） | **結案 Saturate：sizing 軸 TW 1min 股票執行域關閉**（L-AS01）：BTC 死統計層 vs TW 死經濟層；增量載體 60min 尺度 × 30bps 結構不相容；L3 臂等價、零 pipeline 改動；test 期完好未動。見 closure.md |
| 22 | `feature_diag/tw_regime_conditioning` | 07-06 | 資料集軸終局：regime 狀態顯式條件化（3 z 候選：mkt_vol2 / mkt_quad4 / sym_quad4，Train-early 校準）× 預註冊 A/B/C 判定；shuffled-z null（8 reps）+ calendar-split 對照 + full109 機制 cell；T004 frozen 依 D 規則主動放棄 | A：mkt 條件化反銳化 within-state 漂移（0.812→0.850/0.860 ≈ null）、sym=純 null；B：0/9 cell（global-fit≥state-fit）；C：run len 4–11 天、佔比年級全有/全無 | **結案 Converge：regime-conditioning 非槓桿、資料集軸（L1/L2/L3/L4/conditioning）全關**（L-RC01）：漂移=態內連續非穩態非離散定態混合；stable49 0.807 floor=可達上限；test 期完好未動；前進=觀測模態外移。見 closure.md + PAPER.md |
| 23 | `btcusdt_1min_gbdt_3class_v5` | 07-15 | gbdt_3class 續作：特徵集 v5-139（MTF 死欄剔除後重建 cache）取代 v3-94，同 3-class label/HGB/同折（Date 重對齊）；V5 60 cell + junk 對照臂（94 真+45 假欄）20 cell；null/posctrl 於 v5 X 重校準 | V5 h30 med sic 0.1282 vs 前輪 0.1263（配對假象）；per-fold Δ h1/5/30/60 全負或劣於 junk；h240 +0.0102 貼 null 帶 0.068 | **結案 0/5 NoGo + K1 高維假象觸發**（L-3C03/04）：表徵軸監督端關閉、排序基準維持 v3-94；E2 邊界格不複現；經濟三會計全負（第六次）。見 closure.md |
| 24 | `btcusdt_1min_gbdt_3class_w1v5` | 07-16 | 使用者明示重開：class_weight（W1 balanced）× 特徵集（v3-94/v5-139）**交互項** 2×2 probe；唯一新跑 v5W1 60 cell + V5W0R 讀數補算重現 20 cell（bit-identical assert）；GI-1/2/3 交互 gate（階層分解讀數 mi_lb_M/D + per-class AUC）+ G3 | Δint 全 5h 0 量級或負（h240 −0.0153 主動有害）；h1 Δauc±1 −0.010/−0.016（判別力反降）；MI 位移集中 M 通道；n_trades 21.4× 照常大動 | **結案 0/5 NoGo + K1 觸發**（L-3C05）：weighting=純校準第三次確認、外推至 v5、不平衡軸終局關閉；經濟三會計全負（第七次）。見 closure.md |
| 25 | `btcusdt_1min_gbdt_actionlabel` | 07-16 | gbdt 第四輪：標籤形態軸延伸——動作型標籤 4C/5C（顯式平倉類，ε=c/2 四切點量化）× 特徵集（v3/v5）；probe `--label-form` flag-gated（預設 byte-identical）；144 cell（錨定 c10 64 + v3 c 面 64 + 3CV3 c20 backfill 16）+ null 36 組重校準（x_null_p95）+ posctrl ln4/ln5（99%+） | 主 score dQ1 16/16 負；close_pred_frac 15/16 <0.5%；5CV3/h1 score_ic_full ≡ 3C c5 score_ic 逐折同值；E2 16/16 負 rt_net −8~−10bps/RT | **結案 0/16 NoGo**（L-AL01/02）：出場=進場重推導、r_h 類別工程軸窮盡；GX 機械 16/16 判為 null 校準假象；經濟第八次死。見 closure.md |
| 26 | `btcusdt_1min_gbdt_tte` | 07-16 | gbdt 第五輪：出場時點軸——極值時點 τ*（路徑泛函，L-AL01 未覆蓋面）× 特徵集；無條件雙通道 5-bin 序數（c-解耦，網格砍到 32 full fits）；G0 oracle kill switch 先行（4min）；E2 四臂純擇時隔離（FIXED/MARG/TAU/ORACLE）；A1 記名修訂（stage-0 同源基線實測方向=同源通道，GT2 改有號 r_W 分層） | G0 PASS（selection premium +29bps/RT）；GT1 6/6（IC 0.091–0.137）；GT2 6/6（分層 0.063–0.072）；partial IC +0.085（三重控制）；GT3 0/2（TAU≈MARG，τ̂ std 2.9 vs τ* 20.3） | **結案 NoGo K2**（L-TT01/02）：獨立路徑時點成分真實但期望值收縮不可執行；標籤資訊軸（端點+路徑）整體終局；經濟第九次死。見 closure.md |
| 27 | `btcusdt_1min_gbdt_tte_reg` | 07-17 | gbdt 第六輪（用戶指示定向重開 L-TT01）：標籤形態（序數→回歸，loss sq/abs 雙臂=假說本體）× 通道結構（dual vs single τ_u 主導極值鐘）× c-過濾（\|r_W\|>10bps 幅度事件條件化）；GT-D span≥0.4 升正式 gate + posctrl 雙讀數 power check；判定樹 K0/K1/K2a/K2b/GO 預登記 | G0 3/4（single/W30 上界死；ORACLE_dual W60 +17.89=第五輪重合）；GT1 18/18、GT2 雙分層 18/18；GT-D 1/18（sq=0.17 精確複製第五輪、abs ×1.3–1.9、qdiag 條件≈邊際 95%）；GT3 0/8（TAU−MARG ≤0.7bps/RT） | **結案 NoGo K2b**（L-TT03）：L-TT01 不推翻、機制精修——高熵是標籤性質非讀出 artifact；loss 幾何真實但天花板封死；第十次經濟死。見 closure.md |
| 28 | `btcusdt_1min_gbdt_hgbparam` | 07-18 | gbdt 第七輪（方法學保險絲）：唯一修改軸=HGB 超參數空間；random-30（seed 42+cost guard 8×，清單隨 design 凍結）；載體 3C c10 h60 調參+h30 transfer+qdiag 翼；train 側 inner-val 兩段式選擇；配對 Δ-null 取代 null-of-max；判定樹 K-OF/K-R/GO-minor/GO-major+換錨規則預寫死 | Stage A top-8 全輕配置（C00 第 13/31，高容量單調墊底）；winner H22 inner Δ+0.0063（null 帶內）→ test Δ h60 −0.0022/h30 −0.0041（GT-H1 0/3）；GT-H2 反向 0.970/0.985 vs 0.953；C00 test 8/8+qdiag 錨 bit-identical | **結案 NoGo K-OF**（L-HP01）：容量軸關閉、凍結點=平坦高原頂部、六輪統計層結論容量免疫背書；錨不換；經濟翻譯分支未觸發。見 closure.md |
| 29 | `btcusdt_1min_gbdt_hgbparam_v5` | 07-18 | gbdt 第八輪（交互項保險絲）：唯一未測 cell=超參數×v5 交互；2×2 {v3-94,v5-139}×{C00,per-pv tuned}；H01–H30 沿用+S31–S36 高 l2 補充臂（seed 43）；junk-139 完整對稱選擇協定；v3 側 0 fits；GT-V2 四條件主 gate（冠軍對冠軍+junk 超越）+GT-V1 交互項+GT-Q（v5×τ 首測 cell）；跨載體配對 Δ-null | v5 winner S36 高 l2 象限但 junk 臂複現同偏好（維度計數效應）；GT-V2 0/4（h60 −0.0062/h30 −0.0124；v5 tuned-gain −0.0003 < junk +0.0020）；GT-V1 med −0.0018 翻號；GT-Q 未觸碰（L-TT03 四確認）；v5 C00 8/8+junk f0 2/2 bit-identical | **結案 NoGo**（L-HP02）：v5 表徵軸雙重終局、工作點錯配假說否證、交互 null 第三例；排序基準維持 v3-94+C00；錨不換。見 closure.md |
| 30 | `btcusdt_1min_gbdt_topq` | 07-20 | gbdt 第九輪（經濟尾部軸，兩階段）：Phase 1 深尾 top-q battery 降層（q{1,5,20}% 預登記、部署誠實門檻、maker2/4+taker10 三會計、叢集去重）+ GT-E 經濟 gate + 錨點 proba npz 入 repo；Phase 2 經濟判準選擇軸首測（inner net(top5%@maker2) 取代 score_ic、同 H01–H30+S31–S36 清單 0 新採樣、junk 對稱協定紅線）+ GT-T | GT-E：**v3_C00 4/4 PASS（saga 首次經濟 gate 過）**top1%@mk2 Q1 +10.37/去重 med +8.05/taker10 med +6.23；v5_C00 3/4（f1 肥尾）；GT-T 0/4：H02 inner Δ+6.80→test −1.38；junk curse 帶 inner +3.86/test +1.36 bps | **結案 Record + NoGo（R-TQ01/L-TQ01）**：maker 執行域可行性立案（僅立案；容量/滑價/成交率未測）；選擇判準軸（第 13 軸）關閉；錨與主判準不換。見 closure.md |
| 31 | `btcusdt_1min_gbdt_execdom` | 07-21 | gbdt 第十輪（執行域 bracket，R-TQ01 兩層後續；訊號層凍結、唯一 fits=v3 C00 8 重生）：Phase 1 絕對座標 operating point（p_side/\|score\| 雙座標 frontier 158τ + 部署誠實選點 min-τ 規則 + GT-F）；Phase 2 零 fit OHLC 執行 bracket（maker fill proxy touch/穿價雙格、worst-exit、逆選擇直測、taker stress） | GT-F 1/4 FAIL：τ* 塌網格底（in-sample 過鬆），test 單點 ±1.5bps、Q1 −1.58；bracket：fill rate 89–99%、逆選擇 med −0.48bps、穿價+Close 出場四折全正 med +8.59、worst-exit Q1 −1.48 | **結案雙記錄件（L-XD01/R-XD01）**：選點軸（train-tail 面）關閉——in-sample 偏置雙向（與 L-TQ01 過緊互補）；執行 bracket 未決、風險定位出場腿；進場端 OHLC 量測良性；L2 需求規格書產出；R-TQ01 維持立案。見 closure.md |
| 32 | `btcusdt_1min_gbdt_tau_heldout` | 07-21 | gbdt 第十一輪（L-XD01 處方執行；訊號層零需求、新 fits 僅 8=C00 inner 重生）：Phase 1 三面 frontier（heldout=inner-val/insample=train-tail p_tr/test=第九輪 npz，12 τ 預登記網格，同段逐 bar 配對）；Phase 2 GT-F′ 修正版選點 gate（inner-val 選點+test 單點驗證+鄰點同號穩健性） | **GT-F′ 4/4 PASS**：τ*=[0.700/0.480/0.620/0.600]→test Q1 +4.53/tk10 med +2.43；部署誠實門檻 ≈0.600（test 0.620）；in-sample 偏置刻度 +8.79→+63bps；映射誤差貼線（med\|E\| 0.075 vs IQR 0.070）；叢集去重 Q1 −1.58 | **結案 Record（R-TH01）**：持出段選點可部署立案（saga 首次）；R-TQ01 operating point 升級；三面同框協定=選 τ 標準模板；不加冕（去重弱化+出場腿屬 L2）。見 closure.md |

---

## 待解 / 開放問題

| 問題 | 說明 |
|------|------|
| Network arch 矛盾 | #2 Network 找到 `hidden=256 / ff=1024 / dropout=0.1`（combined+Sharpe regime），#3 Network3 卻用 `hidden=128 / ff=256 / dropout=0.2`（risk_adjusted+cagr regime）。reward 訊號改變使前者失效（`_common.md §11`）。**`hidden_dim` 在當前 reward regime 從未重搜**——A-2 標低信心，是合理的探索方向。 |
| only_on_close 分歧 | yaml 鎖 `enable_risk_reward_only_on_close=true`（long-only 線）；longShort Phase 3 在 long_short 線測 `false` + scale 0.05 曾打破訓練停滯（Trial 015）。long-only 線是否該重測 false 待評估。 |
| Trial 008 未評 test | tagV2_5_1 Trial 008 best model（Sortino 10.72 @ 2.29M）尚未在 test split 評估，指令見該 final_report。 |
| memory 時效 | memory `project_network3_regression.md` 描述 Network3 **Phase 1**（Trial 001–005 always-hold collapse）；Network3 後續經 reward 重設計於 Trial 013 突破，該 memory 不反映 campaign 終態。 |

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
| GBDT on OHLC-衍生特徵（4H 跨標的） | 無增量：+11.1bps 未脫 24-offset pooled null，僅規則 1/4 | uni_004（L-UNI-02） |
| 快速 lookback L=72h | 2025–26 結構性失效；L≥168h 健在 | uni_003（L-UNI-03） |
| 閾值特化（global/per-symbol τ） | 無增量（τ*=0）/ 過擬合彩票 | uni_006（L-UNI-04） |
| L=24h（短反轉區） | G1 唯一系統性失敗區 | uni_002 |

## §C Lessons

| ID | 通則 | 來源 |
|----|------|------|
| L-UNI-01 | **頻率/成本 regime 是 saga 首個證實的破牆軸**：1min breakeven ~2.5bps → 4H/1D 60–90bps（25–180×）；1min 的資訊牆/成本牆結論不外推到慢頻跨標的設定 | uni_002/003 |
| L-UNI-02 | zero-shot universality 載體=**零參數規則**（按構造完美轉移）；ML 同特徵同 grid 無增量——composite ceiling 在 4H 跨標的複現 | uni_004 |
| L-UNI-03 | momentum 衰減有 **lookback 結構**（快死慢活）；「衰減」敘事必按 lookback 分層檢驗 | uni_003 |
| L-UNI-04 | 特化僅 vol-targeting sizing 有效（+10.3pp med、8/9）；與 L-SPOT01 不衝突（前提=載體有 edge） | uni_006 |
| L-UNI-05 | （流程）`Datas/` 一層子目錄是 npy-first 搜尋根——**封存 npy 必須放 Datas/ 之外**；資料重建後必驗 shape/末日 vs 來源 DB | uni_003 |
| L-UNI-06 | （方法）probe 的 null 裁決必須 **pooled 口徑 + ≥20 offsets**；per-fold null（數百 bets）噪音 ±150bps 會誤導；G2 的 GBDT「+11bps」即被 3-offset null 誤判過、24-offset pooled 才現形 | uni_004 |

## §D Open threads

live/paper 監測冠軍載體（每月對帳）→ 擴 universe（B_eff 隨 N 升）→ 慢速第二載體（L≥720h）→ TRX 降權規則 → point-in-time universe（解 survivorship）。**Phase B RL 不建議**（OOS Sharpe 0.22 + L-KRONOS-11）。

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

- 選股（Path A k=1）/ 方向預測（B2 開放方向）：**NoGo 封死**（模型輸規則；selection valid IC 天花板 ~0.05 regime-conditional）。
- RL（PPO/policy gradient）：NoGo，RL≤supervised（edge 在 predict→tilt）。
- 特徵豐富化（V3 109=RL obs）：飽和，只增過擬合不破 valid IC 天花板。
- **input 時序表徵（snapshot vs 序列窗）：三證封死**（cae_002 特徵豐富化 / cae_015 過去 K rebalance 快照 / cae_016 連續日線時序窗 time_freq∈{5,10,20}）→ snapshot 充分、序列 RL 先驗無增量（L-CAA09）。
- vol-parity 配置：劣於 equal-weight（砍高波動 crypto 腿）。過度集中 tilt（τ<0.75）：退化成 Path A 即崩。

## §C Lessons

| ID | 教訓 | 來源 |
|---|---|---|
| L-CAA01 | 跨資產（高波動 crypto+低波動 equity）TSMOM 池 inverse-vol **反輸 equal-weight**；配置真實門檻=equal-weight（≈random-null p50）非 vol-parity | cae_alloc_000 |
| **L-CAA02** | **模型贏 equal-weight 唯一方式=分散保留下的軟權重 tilt（固定方向）**；硬選股(A)全押 regime-conditional 弱訊號→崩、開放方向(B2)模型 sign 輸規則+equity 空單腿結構虧 → 模型只在 sizing 軸加值，選股/方向軸皆輸規則 | cae_alloc 全 |
| L-CAA03 | 完整 V3 109 特徵(=env obs)重測 selection：train IC 0.47→0.82 更過擬合但 valid IC 未升 → 否證「特徵太薄」，OHLCV 衍生 valid IC 天花板 ~0.05 | cae_alloc_002 |
| L-CAA04 | selection 天花板 **model-and-paradigm agnostic**：GBDT(train IC 0.82)/policy gradient(0.14) 過擬合差 6× 但 valid IC 都 ~0.05；牆是訊號性質非學習器 | cae_alloc_004 |
| L-CAA05 | （infra）MultiTargetEnv 訓練路徑**從未端到端驗證**（obs 含 Date/raw OHLCV、price=末欄與 V3 衝突、datetime/dates 未串，需動 4 shared 檔）；**離線 RL proxy（policy gradient 直接在特徵上）=不碰 env 補 sup∥RL 對照的高投報替代** | cae_alloc_003/004 |
| L-CAA06 | （方法）判別「valid IC 低=無訊號 vs 分布偏移 vs 關係漂移」三聯診斷：domain-AUC(covariate shift)+PSI+**per-feature IC train-vs-valid 變號/相關**(concept drift)；本案根因=concept drift 非 covariate shift，valid IC 追隨「關係穩定度」非「輸入相似度」 | cae_alloc_005 |
| L-CAA07 | （方法）① 時序連續區塊 covariate shift 內生（WF 相鄰 fold AUC≈0.94），換 WF 不消除分布差、但 IC 與 AUC 解耦；② **regime-conditional 訊號 rolling window 與常規相反**：短窗過擬合單 regime(IC 轉負)、長窗(≥3y 跨 regime)才穩且 Δ 隨窗單調強化；綁定約束=regime cycle 數非樣本數 | cae_alloc_006 |
| **L-CAA08** | frozen GO=「框架內贏 benchmark」**非**「贏大盤」：2024-26 多頭 buy-and-hold(恆多等權)Sharpe 0.83 勝冠軍 tilt 0.65；momentum 擇時在多頭純減損 risk-adjusted(絕對報酬大半 beta)。**任何配置加冕須附 buy-and-hold 對照分 alpha/beta**；避險價值須含熊市才浮現(未測) | cae_alloc_014 |
| **L-CAA09** | 小資料+V3 多尺度特徵已內建時序下，顯式時序窗只增過擬合不加 edge。**雙路徑+frozen 三證**：cae_015 過去 K rebalance 快照(K=3 崩) + cae_016 連續日線窗 time_freq∈{5,10,20}(Δ 從 snapshot +0.116 掉到 +0.03~0.06 全<floor、最佳 tf=10 frozen Δ+0.094 NoGo+MaxDD 惡化)。**GBDT 2D snapshot ≡ 真實序列輸入**(表徵非天花板)，序列 RL(LSTM/Transformer 3D)先驗無增量；綁定約束=signal 天花板+regime cycle 數+小資料 | cae_alloc_015/016 |

## §D Open threads

frozen 7 folds 小樣本 + test 期良性 regime（無熊市）→ 熊市行為未測；成本壓測 + vol-parity 對照未跑；
live-forward 監測 2-sleeve+tilt book；第三 sleeve（商品/FX/債）/ point-in-time universe 解 survivorship。

---
---

# ═══════════ tw_stock / tw_stock_swing / tw_stock_daytrading ═══════════

> 尚無 autoresearch campaign。首次對該 config 啟動 campaign 時，於此新增對應區段
> （§A 冠軍參數 / §B 飽和軸 / §C Lesson / §D 時間線），格式同上。
> 不同 config 資料特性不同，Lesson **不互通**。
