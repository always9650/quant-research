# Phase 2 — Auxiliary V* Prediction Head：RL 整合與 NoGo 收尾

> 對接 design.md §2 Phase 2（aux value-prediction head）。
> 產出時間: 2026-06-01。
> 前置: Phase 2'(b) PASS（v3_mtf cache + V3+MTF joint lift +1.43pp，commit 703ebec）。
> 結論：**工程機制驗證成功，但策略層 NoGo**——3M 收斂為 always-hold collapse。

## TL;DR

| 階段 | 設定 | 關鍵結果 | 判定 |
|---|---|---|---|
| Smoke | 100K（實跑 33K） | aux_valid_frac=1.0、aux_loss 下降、無 NaN、PPO value_loss 不受擾 | ✅ wiring PASS |
| λ sweep | 500K × {0.05, 0.10, 0.20} | Win Rate 單調升（0.45/0.51/0.55）但 **PnL 在 λ=0.10 觸頂反轉**（CAGR -1.0/**-0.5**/-1.0） | λ=0.10 = PnL 甜蜜點 |
| **Mid 3M** | 3M @ λ=0.10 | **約 1.47M steps 後 always-hold collapse**（Trades=0、TotAssets 鎖 10000）；983K 單點 lucky CAGR +2.3 不可持續 | ❌ **NoGo** |

**Verdict**：aux head 把 500K 爆倉從 CAGR -100% 救到 -50%（真實邊際貢獻），但**無法把 `raw_pnl` + leverage-50 的負 EV 賽局變獲利**；長訓 3M 政策最優解收斂為「不交易」。根因是 strategy/leverage 層（紅線不可調），**非 feature/aux 層**。

---

## §1 工程交付

| 檔案 | 內容 | commit |
|---|---|---|
| `modules/buffers.py` | `AuxMaskableRolloutBuffer`：per-transition 記錄 bar_idx，與 obs 同 swap_and_flatten | 478dd96 |
| `modules/maskable_ppo_with_aux.py` | `MaskablePPOWithAux`：override `collect_rollouts`（灌 bar_idx）+ `train`（`loss += λ_aux·MSE(aux_head(features), V*)`，NaN-mask，tfevents log）| 478dd96 |
| `modules/aux_value_head.py` | OracleSignalLoader 加 ts→bar_idx offset helper + nan-aware 正規化 | 478dd96 |
| `modules/feedback/raw_pnl.py` | `RawPnlFeedback`（紅線 #4：V* aux 啟用時關閉所有 shaping） | 478dd96 |
| `modules/train.py` | `Trainer._build_aux_oracle()` 以 timestamp 對齊算 offset；`_build_model` 分派 | 478dd96 |
| `modules/make_env.py` | 修 v3_mtf processor dispatch gap（原 fall 到 V1 → 特徵維度 105 vs 53 crash） | 478dd96 |
| `configs/btcusdt_1min_v3mtf_auxhead.yaml` | 繼承 baseline §A + v3_mtf + aux + raw_pnl；λ=0.10 鎖定 | 6ac57c4 / ea4e17f |

**紅線全守**：
1. V* 只進 loss 答案端，不進 observation（obs pipeline 未碰）
2. aux head 與 PPO `value_net` 分離（共享 backbone，head 獨立），PPO `vf_loss` 未動
3. leverage 不調（沿用 baseline 50.0）
4. V* aux 啟用 → feedback = raw_pnl（無 shaping）

**bar_idx 對齊（最易錯處）**：oracle parquet bar_idx 是 raw 全表絕對索引；v3_mtf cache 因 processor warmup 砍掉前 100 列，故 env current_step = oracle bar_idx − 100。以 train_datas 首筆 ts 反查 oracle bar_idx 自動算出 offset=100（不寫死）。**全部 4 次 run 的 `aux_valid_frac` 全程 = 1.0**，證明對齊精確。

---

## §2 λ Sweep（500K × 3，單一變因）

| λ | Win Rate 軌跡 | WR 末/峰 | CAGR 末 | Sharpe 末 | MaxDD 末 | value_loss 末 |
|---|---|---|---|---|---|---|
| 0.05 | 0.25→0.34→0.45 | 0.45 / 0.45 | -1.00 | -2.57 | 0.81 | 0.977 |
| **0.10** | 0.23→0.55→0.51 | 0.51 / 0.55 | **-0.50** | **0.0** | 0.80 | 0.927 |
| 0.20 | 0.59→0.48→0.55 | 0.55 / **0.59** | -1.00 | -4.02 | 0.88 | 0.998 |

**核心發現：Win Rate 與 PnL 在 λ=0.2 解耦 → Win Rate 是誤導性 proxy。**
- Win Rate 隨 λ 單調升（aux 越重，policy 方向越貼 oracle）。
- PnL（CAGR/Sharpe）在 λ=0.10 觸頂後**反轉**：λ=0.20 把 Win Rate 推更高，代價是把 PnL 打回全爆倉。
- 機制：oracle V*(s) **不編碼 leverage-50 清算風險**。aux 推太重 → policy 更貼 oracle 方向、下更多 directional bet → 被清算（贏更多次、爆更大）；同時壓過 PPO value head 學到的保護行為。
- aux 機制全程健康（valid_frac=1.0、value_loss/entropy 正常）→ 這是 λ 對 PnL 的真實 trade-off，非訓練壞掉。

→ **λ=0.10 = PnL 甜蜜點**（commit ea4e17f 鎖入 config）。

---

## §3 Mid 3M @ λ=0.10（收斂判定）

18 個 eval 點（每 ~164K steps）：

| step | Win Rate | Sharpe | CAGR | TotAssets | Trades |
|---|---|---|---|---|---|
| 164K–819K | 0.23~0.875 振盪 | -6.6~0.0 | -1.0~-0.5 | 1976~7854 | 1.5~33.5 |
| **983K** | 0.853 | **1.814** | **+2.337** | **11227** | 11.5 | ← 單點高峰 |
| 1.15M–1.31M | 0.57 / 0.43 | -0.85 / -4.57 | -1.0 / -1.0 | 1835 / 1726 | 7 / 18.5 |
| **1.47M → 2.95M（10 點）** | **0.0** | **0.0** | **0.0** | **10000（鎖初始）** | **0** |

**診斷：**
1. **約 1.47M steps 後政策崩潰為 always-hold**：Trades=0、TotAssets 鎖在初始 10000、所有績效指標歸 0、`entropy_loss` -0.666→-0.40（熵衰減 → 政策趨單一動作）。對應 memory `project_network3_regression` 的 always-hold collapse。
2. **983K 的 CAGR +2.337 是單點 lucky**：前後 eval 點皆 -1.0，訓練繼續即退化崩潰。依 memory `short_training_pitfall` + L-V02，單點高峰不可作 baseline。
3. **`aux_loss` 在崩潰期反而上升**（0.071→0.186）：政策停止交易後 backbone 特徵分佈偏移，aux 預測 V* 更差——aux 無法阻止 collapse。

**根因（升級）**：`raw_pnl` reward + leverage-50 → **交易為負 EV**（`ep_rew_mean` 全程 ~-11.6）→ 長訓下最優政策就是「不交易」（hold reward 0 > 負的交易 reward）。aux head（λ=0.10）能微推方向，但：
- λ 太低 → 救不了負 EV（500K 仍 CAGR -50%）
- λ 太高（0.2）→ 過度壓 PPO 保護行為 → PnL 打爆
- λ=0.10 長訓 → aux 推力不足以對抗 always-hold attractor，政策崩潰

這是 **strategy / leverage / cost 層的負 EV 問題**（leverage 是紅線不可調），**aux 在方向層的監督無法觸及**。

---

## §4 Go/NoGo

| design.md §4.6 / phase2b §5.2 條件 | 實測 | 判定 |
|---|---|---|
| 3M 後 CAGR > 0 + Sharpe ≥ 1（穩定）| 僅 983K 單點瞬時達標，隨即崩潰；末 10 點全 0 | ❌ **NoGo** |

**Phase 2 結案 NoGo**。aux head 工程機制驗證成功且有真實邊際貢獻（500K 爆倉 -100%→-50%），但不足以突破負 EV 賽局；3M 收斂為 always-hold collapse。

---

## §5 下一步路徑

phase2b §5.3 原訂回退路徑為 (2c) Binance Vision OI/LS 外部資料。但本 Phase 2 揭示**根因已從「方向訊號薄弱」升級為「raw_pnl + leverage-50 負 EV」**：

| 候選 | 是否觸及本 Phase 根因？ | 備註 |
|---|---|---|
| (2c) Binance Vision OI/LS | ⚠ 部分 | 仍是「補方向訊號」，但根因是負 EV，外部方向訊號未必能讓負 EV 轉正 |
| **reward / EV 層重構** | ✅ 直接 | always-hold collapse 源於 raw_pnl 負 EV；需 step_pv_loss_penalty / win-rate gate / 交易成本-槓桿 EV 重估（memory: p0v2_lessons）|
| 更高 TF（broadcast 已證 1D MI 4× 1MIN，L-MO05-rev） | ✅ 可能 | 換取樣率而非換訊號層；1D oracle FLAT 比例 52%→3%，策略型態不同 |

**建議**：在投 (2c) 外部資料前，先正視 always-hold / 負 EV 根因——否則外部訊號也會被同一 attractor 吞噬（對照 L-MO10 funding 冗餘的教訓）。

---

## §6 Open Questions 更新

| ID | 問題 | 狀態 |
|---|---|---|
| OQ-03 | aux head λ 對主任務干擾臨界值？ | **已解**：λ=0.10 PnL 甜蜜點；λ≥0.2 過度壓 PPO 保護行為打爆 PnL（§2）|
| OQ-25 | aux head 能否把 Win Rate 從 0.36 推到 0.50+？ | **部分 yes**：λ=0.10 達 0.51、λ=0.20 達 0.55——但 Win Rate 與獲利解耦，**Win Rate↑ ≠ CAGR↑**（§2/§3）|
| OQ-28（新） | always-hold collapse 是 raw_pnl 負 EV 的必然解？換 reward（step_pv_loss_penalty）能否阻止？ | 待 Phase 3 / reward 重構驗證 |
