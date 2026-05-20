# btcusdt_1min_longShort 子專案 Summary

> 子專案路徑：`autoresearch/btcusdt_1min_longShort/`
> 起跑日：2026-05-14
> Git 起點：d2c555e（含 merge conflicts，由 5f33ed2 修復）
> 最近更新：2026-05-20（Phase 4 + A1 horizon 診斷 + B2 建議）
> 當前狀態：reward shaping 軸窮盡；015 為最佳 baseline（Sharpe +1.1 / CAGR −1）；
>   pending 用戶裁示是否進 B2（min-holding-period=30，由 A1 直接推導）

---

## 子專案動機

long-only 三段（PPO_Network / Network2 / fix_data）皆失敗於 trading-real CAGR ≤ 0，valid-set reward 分佈左偏（下行段無法產生正向 reward）。用戶假設：

> 允許 short（`trading_direction=long_short`）讓 agent 能在下跌段獲利，平衡 reward 分佈左偏。

驗證方法：以 fix_data Trial 002 配置為錨點（Sortino feedback、leverage=50、ent_coef=0.05），疊加 long_short 三件套（`network.env_mode=single_longShort`、`trade.allow_short_selling=true`、`trade.trading_direction=long_short`），探索 feedback shape 維度。

---

## 修復前置 commit

`d2c555e Merge branch 'main' into autoresearch` 留下 3 處未解 merge conflicts，無法 import。`5f33ed2 fix: resolve leftover merge conflict markers from d2c555e` 全採 main 側：

| 檔案                                            | 衝突                                                  | 採納理由                                      |
| ----------------------------------------------- | ----------------------------------------------------- | --------------------------------------------- |
| `modules/env/single_target_env.py:230`          | `current_step += 1` vs `next_step = current_step + 1` | main 配套 0a053f5 isolated bankrupt floor fix |
| `modules/env/multi_target_env.py:134`           | 多餘 `current_step += 1`                              | main 已移除（broker 端處理）                  |
| `modules/feedback/risk_adjusted_sortino.py:118` | 缺 `_complete_trade_count` / `_lock_in_hit_count`     | main 含 a0bfdbe observability counters        |

---

## Trial 概覽

| Trial | Δ                                                | sharpe (read) |       DD | **CAGR** |    WR | sortino | Decision                     |
| ----- | ------------------------------------------------ | ------------: | -------: | -------: | ----: | ------: | ---------------------------- |
| 001   | baseline（long_short + bp=-2）                   |      5.741806 | 0.998674 |      0.0 | 0.473 |   52.42 | **Crash** (EarlyKill @ 983K) |
| 002   | bp -2 → -10                                      |      6.348045 | 0.986939 | **-1.0** | 0.500 |   60.03 | **Refine**                   |
| 003   | drawdown_penalty_weight 0.1 → 0.3（保留 bp=-10） |      6.348045 | 0.986939 | **-1.0** | 0.500 |   60.03 | **Saturate**                 |

> Trial 002 與 003 read_metrics 輸出**逐位浮點相同**——關鍵發現之一。

---

## 核心發現

### F-LS-1. long_short 確實改善 training rollout reward 分佈

| 階段             | Trial 001 ep_rew_mean                 | Trial 002/003 ep_rew_mean |
| ---------------- | ------------------------------------- | ------------------------- |
| 早期（~16K~32K） | -10（bp=-2 弱）/ -18.7（dp_w=0.3 強） | -10                       |
| 中期（~999K）    | +117                                  | +1.46 / +5.98             |
| 末期（~2M）      | —（已 kill）                          | +502 / +583               |

→ 對比 long-only 基線（fix_data Trial 002 ep_rew_mean 約 +10 量級）：long_short 結構讓 agent **能從下跌段提取 alpha**，training rollout reward 顯著正向化。用戶假設在 training-side 部分證實。

### F-LS-2. valid-set 仍被 deterministic liquidation 主宰（核心失敗模式）

3 trial valid 端皆 CAGR≤0、DD≥0.987：
- 001：CAGR=0（hold-collapse 後不交易），eval_Sharpe=0 持平
- 002 / 003：CAGR=-1（full liquidation），中期 eval_Sharpe=-12.04（同數值）

→ 印證 fix_data F-FD-4：leverage=50 × position_ratio=0.85 = 42.5× 有效曝險形成物理上限。long_short 結構不改 exposure，無法破 trap。

### F-LS-3. reward-shape 在 deterministic liquidation 下逐位浮點無效（L03）

Trial 002（dp_w=0.1）與 Trial 003（dp_w=0.3）的 read_metrics 輸出：

```
sharpe       6.348045  (一致)
max_drawdown 0.986939  (一致)
cagr         -1.0      (一致)
win_rate     0.5       (一致)
sortino      60.029732 (一致)
```

不同 `drawdown_penalty_weight` 收斂到完全同一 best-model trade_log。機制：seed=42 + 固定 exposure 下 PPO 在 valid 一開盤即觸發 liquidation，best-Sharpe step 落在 post-liquidation 稀疏 returns 窗口，數值 deterministic。

→ **reward-shape 維度物理上不可能破 trap**；要破必須改 exposure（leverage / position_ratio）、seed 或 data split。

### F-LS-4. bankruptcy_penalty 與 trade-frequency 非單調

| bp 值 | trade 行為                                                 | Outcome |
| ----- | ---------------------------------------------------------- | ------- |
| -2    | hold-collapse（reward 量級 ~+100 但避免破產的策略是 hold） | CAGR=0  |
| -10   | 激進交易（bp 壓不住 ep_rew~+500）                          | CAGR=-1 |

→ bp 軸非單調，單動無法解 trap。

---

## 軸飽和狀態

| 維度                      | 已測值                                                | 狀態                                |
| ------------------------- | ----------------------------------------------------- | ----------------------------------- |
| `bankruptcy_penalty`      | -2 ❌, -10 ❌                                           | **飽和**（非單調 trade-frequency）  |
| `drawdown_penalty_weight` | 0.1（fix_data 預設），0.3                             | **飽和**（與 0.1 結果逐位浮點相同） |
| `feedback_type`           | risk_adjusted_sortino（沿用 fix_data Trial 002 勝者） | 未變更                              |
| `risk_drawdown_weight`    | 1.0                                                   | 未變更                              |
| `trade.leverage`          | 50（鎖死，用戶 2026-05-08 指示）                      | **鎖定**                            |
| `trade.position_ratio`    | 0.85                                                  | 未變更（可動軸但用戶選 D 結案）     |
| `ppo.seed`                | 42                                                    | 未變更（可動軸但用戶選 D 結案）     |

---

## 結論

| 議題                                                    | 結論                                                                                                                                                      |
| ------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **trading_direction=long_short 是否改善 reward 左偏？** | **部分是**——training rollout reward 顯著正向化（+117 → +583，相對 long-only 大幅提升）；但 valid-set 在 42.5× exposure 主宰下無法兌現為 trading-real CAGR |
| **單獨 long_short 能否破 Sharpe-trap？**                | **不能**——3 trial 全 CAGR≤0、DD≈1，與 long-only fix_data 同等失敗模式                                                                                     |
| **reward-shape 在此設定下是否還有突破空間？**           | **沒有**（L03 證據強度極高）                                                                                                                              |

---

## 學到（教訓 L01~L03）

| Lesson | 通則                                                                                                                                                                                                     |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| L01    | `bankruptcy_penalty` 強度必須與 `rollout/ep_rew_mean` 量級對齊；BTC 1MIN long_short ep_rew 可達 +500，bp=-2/-10 量級不足                                                                                 |
| L02    | bp 與 agent trade-frequency 呈非單調；單動 bp 無法解 Sharpe-trap                                                                                                                                         |
| L03    | 在 fixed seed + leverage=50 × position_ratio=0.85 的 BTC 1MIN 子專案中，reward-shape 參數對 trading-real 完全無效（不同 dp_w 收斂逐位浮點相同 trade_log）。要破 trap 必須改 exposure、seed 或 data split |

---

## 下次重啟此子專案前的前置條件

若未來想重啟 long_short 方向，依 L03 必須**先**搭配下列之一：
1. `trade.position_ratio` 0.85 → 0.5（exposure 42.5×→25×）
2. `ppo.seed` 多 seed 重跑驗證 L03 是否 seed=42 特有
3. data split 變動（影響 valid 段起始分佈）

否則任何 feedback / PPO / Network 改動都會收斂到相同 deterministic liquidation。

---
---

# Phase 2 — Reward Decoupling（Trial 004–012）

> 用戶 2026-05-15 新計畫：質疑 Phase 1「reward-shape 無效」結論是被 tanh 飽和遮蔽的假象。
> Phase 2a（Route A + P1 reward shaping，Trial 004–009）；Phase 2b（3 參數內解訓練停滯，Trial 010–012）。

## Phase 2 Trial 概覽

| Trial | Δ | timesteps | sharpe(read) | CAGR | WR | 關鍵訊號 | Decision |
|---|---|---|---:|---:|---:|---|---|
| 004 | risk_return_scale 0.05→2.5 | 500K | 0.0 | 0.0 | 0.45 | tanh 解飽和（return_max 0.68）但 Sharpe=0 | Refine |
| 005 | risk_drawdown_weight 1.0→0.3 | 500K | 0.0 | **0.0** | 0.50 | 首破 deterministic liquidation（CAGR -1→0）| Keep |
| 006 | risk_lock_in_bonus 0.2→0.5 | 500K | 0.0 | 0.0 | 0.50 | return reward 信號推高、末段 entropy collapse | Refine |
| 007 | risk_drawdown_weight 0.3→0.1 | 500K | 0.0 | 0.0 | **0.55** | Win rate 首破 0.5、Trades 不崩潰 | Keep（P2-best）|
| 008 | 3M 完整跑（007 參數）| 3M | **6.13** | -1.0 | **0.69** | Sharpe 首破 0 @2457K 但同 step 其他 eval CAGR=-1 | Keep（milestone）|
| 009 | lr 3e-4→5e-4 + vf_coef 0.5→1.0 | 500K | 0.0 | 0.0 | 0.55 | 訊號鏈三項全失敗 → 問題不在 PPO | Refine |
| 010 | risk_drawdown_weight 0.1→0.5 | 2M(48%) | 0.0 | 0.0 | 0.22 | EV 仍負；揭露 scale=2.5 tanh 輸出過小 | Refine |
| 011 | risk_return_scale 2.5→0.5 | 2M | 5.62 | 0.0 | 0.67 | return_max 1.29 又飽和、EV 仍負 | Refine |
| 012 | risk_return_scale 1.0（中間點）| 2M | 2.41 | 0.0 | 0.65 | return_max 1.50 仍飽和、EV 仍負 | Saturate |

## Phase 2 核心發現

### F-P2-1. Phase 1「reward-shape 無效」是 tanh 飽和造成的假象（部分推翻 L03）

`risk_return_scale=0.05` 在 leverage=50 下使 tanh 飽和（reward≈±1 常數、無梯度）。Trial 004 調 scale→2.5 解飽和後，Trial 005（drawdown_weight 1.0→0.3）讓 CAGR 從 deterministic -1 跳到 0 —— 證明 reward-shape **能**改善 trading-real，Phase 1 結論被飽和遮蔽。

### F-P2-2. P1 reward shaping 建立穩固 baseline（Trial 005–008）

`scale=2.5 + drawdown_weight=0.1 + lock_in_bonus=0.5 + bp=-10`：
- 完全避免 full liquidation（CAGR=0、DD<0.81）
- Win Rate 0.55→0.69（vs Phase 1 baseline 0.50）
- 訓練全程 ep_rew 穩定無爆衝（Phase 1 是 +500 爆衝→崩壞）
- Trial 008 3M 在 step 2457K 首次突破 Sharpe=6.13，但屬偶發 alpha（同 step 其他 eval CAGR=-1）

### F-P2-3. 訓練停滯：critic 無法學（L08–L11）

Trial 008 後訓練停滯：`explained_variance` 恆負、`approx_kl` 恆 <0.01、`ep_rew` 無成長。
- L08：不是 PPO 參數問題（lr↑ + vf_coef↑ 無效）
- L09：tanh 雙向張力——scale 太小飽和、太大輸出趨零
- L10：scale 兩端 EV 皆負
- L11：**結構性無解**——9 trial 橫掃 scale{2.5,1.0,0.5}×dd_w{0.1,0.5}×lock_in{0.2,0.5}×lr{3e-4,5e-4}×vf_coef{0.5,1.0}，EV 恆負

### F-P2-4. 訓練停滯的結構根因

1. **reward 雙峰稀疏**：return reward 僅平倉時計算（`enable_risk_reward_only_on_close=true`，~1-6% step）；dense 的 drawdown reward 跨 hold-step 平均≈±0.02（unrealized PnL 正負相消）。critic 無平滑可預測訊號。
2. **42.5× 曝險下結局近隨機**：episode 是否 liquidate 對 observable state 近乎隨機（2.35% 反向即爆倉）→ value function 物理上不可學。

→ 任何 scalar 權重 / scale 調整都無法讓 critic 收斂。**結構修正需把 reward 改為每-step dense**（Route B price-return / Route C PV-log-return 改碼），用戶 2026-05-15 已否決改碼。

## Phase 2 結案狀態

| 項目 | 結論 |
|---|---|
| **Phase 1「reward-shape 無效」是否成立？** | 部分推翻——是 tanh 飽和假象；解飽和後 reward-shape 能改善 trading-real |
| **Phase 2 是否找到可用策略？** | 部分——Trial 008 偶發 Sharpe=6.13 + WR 0.69，但不穩定 |
| **訓練停滯能否在 3 參數內解？** | **不能**（L11，9 trial 證據）——結構性，需改碼或降曝險 |
| **Phase 2-best 配置** | scale=2.5, drawdown_weight=0.1, lock_in_bonus=0.5, bp=-10（Trial 007/008）|

## 總結論

1. **long_short 對 reward 左偏有效，但不足以單獨破 trap**。training rollout reward 顯著正向化，valid 端仍受 42.5× 曝險的 deterministic liquidation 主宰。
2. **reward-shape 在解 tanh 飽和後確實有效**——Phase 1 的「無效」結論是飽和假象。Phase 2-best 配置已能穩定避免 liquidation、Win Rate 達 0.69。
3. **真正的天花板是訓練停滯，且為結構性**：reward 雙峰稀疏 + 42.5× 曝險下 episode 結局對 observable state 近隨機 → critic 的 value function 物理上不可學（EV 恆負）。這**不是**任何 scalar 參數能解的。
4. 因此 longShort 子專案的成果上限 = Phase 2-best 的「穩定但偶發」策略；要再上一層必須動結構。

## 重啟建議（依優先序）

訓練停滯的結構修正，建議優先序如下：

**① 降曝險（首選，不需改碼）** — `trade.position_ratio` 0.85 → 0.5（有效曝險 42.5×→25×）。
直接讓 episode 結局可預測，critic 的 value function 才有學習對象。風險最低、可立即驗證；leverage 由用戶鎖定，position_ratio 是同效但未鎖定的旋鈕。

**② 改 reward 為每-step dense（需改碼，用戶 2026-05-15 已否決）** — Route B（price-return）或 Route C（PV-log-return/leverage）。
直接解 reward 雙峰稀疏。若 ① 驗證後仍停滯，再回頭考慮。

**③ 縮短 episode / 調 slide_window**（次要）— 當前 episode 僅 ~143 step（~2.4 hr），過短可能讓 critic 學不到完整交易週期；可配合 ①/② 一併檢視。

> 沿用 Phase 2-best 配置（scale=2.5, drawdown_weight=0.1, lock_in_bonus=0.5, bp=-10）作為重啟錨點，只疊加上述結構性變更之一，控制變因。

## 學到（教訓 L04~L11）

| Lesson | 通則 |
|---|---|
| L04 | risk_return_scale 調對能解 tanh 飽和，但信號修好策略仍可能爛；瓶頸轉移到權重分配層 |
| L05 | scale=2.5 + drawdown_weight=0.3 雙修讓 CAGR 從 -1 跳到 0；Phase 1「reward-shape 無效」是飽和假象 |
| L06 | P1 三招組合（scale=2.5 + dd_w=0.1 + lock_in=0.5 + bp=-10）建立穩固 baseline：WR>0.5、活躍交易、無 liquidation |
| L07 | 3M 跑時 baseline 偶發 Sharpe=6.13 + WR 0.69，但 alpha 不穩、後段 over-train |
| L08 | 訓練停滯不是 PPO 參數問題（lr↑+vf_coef↑ 無效）|
| L09 | tanh 雙向張力：scale 太小飽和成常數、太大輸出趨零 |
| L10 | scale 兩端 EV 皆負；drawdown_nonzero_mean 恆±0.02（結構性）|
| L11 | 訓練停滯在 3 參數空間內**無解**（9 trial 證據）；結構根因 = reward 雙峰稀疏 + 42.5× 曝險下結局近隨機；需改碼或降曝險 |

---
---

# Phase 3 — Dense Reward 驗證（Trial 013，進行中）

> 用戶 2026-05-18 指示。重新檢視 F-P2-4：L11 把「reward 雙峰稀疏」歸為需改碼的結構根因，
> 但 `enable_risk_reward_only_on_close` 其實是現成參數（預設 false）。Phase 2 全程以
> `=true` 跑（return reward 僅平倉計算 ~1-6% step）；改 `=false` 即可不改碼讓 return
> reward 每 step dense 化。本 trial 先 1M 短訓驗證「only_on_close=false 是否真的非稀疏」。

## Phase 3 Trial 概覽

| Trial | Δ | timesteps | return_nonzero_ratio | Decision |
|---|---|---|---:|---|
| 013 | enable_risk_reward_only_on_close true→**false**；scale=1.0 / dd_w=0.5 / lock_in=0.5（沿用 010-012）；bp=-2 | 1M | **0.999–1.000** | Partial（驗證成功） |

## 程式碼機制確認（risk_adjusted.py `_compute_ret_reward`）

- `_gate_on_close=false`（本 trial）→ 走 `risk_adjusted.py:88-90`：**每 step** 計算
  `tanh(per_step_return / scale)` → return reward 機制上 **dense（非 sparse）**。
- `_gate_on_close=true`（Phase 2 全程）→ 走 `risk_adjusted.py:71-87`：僅 `is_complete_trade=True`
  才給 return reward，其餘 step 為 0 → 即 L11 描述的稀疏狀況。drawdown 分量兩者皆每 step 計算。

## 驗證結果（Trial 013，1M，6 次 eval）

| 指標 | 值 | 判讀 |
|---|---|---|
| `risk_return_nonzero_ratio` | 0.999–1.000 | ✅ return reward **每 step dense（非稀疏）**，假設成立 |
| `risk_return_nonzero_mean` | ±0.0007 | ❌ dense 但量級極小、平均近零（訊號太弱） |
| `risk_return_max` | 0.06–0.24 | 偶有大值但被稀釋 |
| `risk_drawdown_nonzero_ratio` | 0.000（全程） | ⚠ drawdown 分量未觸發，但 eval Max Drawdown 實際 0.83–0.96 → 待查 |
| eval CAGR / Sharpe | mean -0.5~0 / 0 | 1M 內無策略突破 |

對比 Phase 2 全程 `only_on_close=true`（return reward 僅 ~1-6% step 非零）：
**only_on_close=false 確認解除 reward 稀疏問題**。

### F-P3-1. L11「需改碼才能 dense」結論被修正

L11 把「reward 雙峰稀疏」當成需 Route B/C 改碼的結構根因，但 `enable_risk_reward_only_on_close`
是現成參數——`=false` 即不改碼讓 return reward dense（實測 nonzero_ratio≈1.0）。

### F-P3-2. 瓶頸從「稀疏」轉為「dense 但訊號過弱」

scale=1.0 下 1 分K 的微小 per-step return 經 `tanh(x/1.0)` 輸出趨零，
nonzero_mean 僅 ±0.0007。dense ≠ 有效訊號。下一步需重新校準 `risk_return_scale`
（往**小**的方向，與 L09 飽和端相反），使 per-step tanh 輸出有意義散佈於 (-1,1)。

> 教訓 L12（見 research_tree.md 教訓索引）。

## Phase 3 後續（Trial 014–016，T1+T2 修正與驗證）

### Trial 014（only_on_close 回 true + scale/dd_w/lock_in 重校，3M）

`only_on_close=true` 復活 dense drawdown 訊號（nonzero_ratio 0.000→0.84-0.87）
且量級充足（nonzero_mean ~0.30），但 EV 全程恆負、Sharpe 18 eval 全 0。當時
L13 據此誤判「reward 密度/量級皆非瓶頸、徹底坐實 L11 結構性」。**後被 015 推翻**
（見下）。

### Trial 015（only_on_close=false + scale 1.0→0.05，3M）— 訓練軸首次突破

`scale` 回 config 設計值 0.05（013 用 1.0 偏離 20×）後，**子專案首次打破訓練停滯**：
- EV 由恆負轉 **+0.142**、approx_kl 首次 >0.01、ep_rew −27→−9
- Sharpe_mean 末段轉正 0.80–1.19、Sharpe_max **4.06**
- ❌ 但 CAGR_mean 仍 −1.0（liquidation 未解）、profit_factor<1

**L14**：L11/L13 的「結構性無解」結論大幅修正——「critic EV 恆負」substantially 是
reward-scale 校錯（013/014 偏離設計值 4-20×）；scale 校回 0.05 後 critic 立即有可
學訊號。剩餘瓶頸由「reward shaping 軸」轉移到「exposure 軸」（50× 槓桿尾端風險）。

### Trial 016（015 + T1/T2 程式碼修正 commit 4e2b31d）

稽核 broker.py / account.py 發現：手續費經 `add_realized_pnl(-fee)` 已隱式進
PV→reward，risk_adjusted_sortino 不需重算；但 Mode B 開倉步把 entry fee
（leverage 50 × position_ratio 0.85 × cost 0.0005 = 2.1% PV）當 tanh 尖刺
**−0.40** 砸在 Buy 動作上 → 反交易偏置 + 信用分配錯置。修正：

- **T1**：開倉步 ret_reward=0（兩模式統一），移除 −0.40 尖刺
- **T2**：`_entry_pv` 改記 pre-fee（prev_pv），經 `_pending_entry_pv` 暫存、開倉
  次一步才提升 → 開倉步 drawdown 仍 0；持倉/平倉的 drawdown 與 realized 皆含
  round-trip fee

Outcome（vs 015）：
- ✅ Total Trades 0→13.5 變 36→40（一開始就活躍，hold-collapse 決定性解除）
- ✅ entropy 維持 −0.79（不再提前崩潰）、Mode B drawdown 復活
- ✅ CAGR −1.0 → 0.0（不再 liquidation）
- ❌ EV +0.14 → −0.21、Sharpe_mean/max 全 0

**L15**：015 的 EV+ 部分是假象（critic 學預測開倉確定性尖刺 + 熵崩潰確定性 policy）。
016 移除尖刺後 EV 退負屬正常。失敗模式由「槓桿爆倉」轉「過度交易手續費失血」
（40 筆/ep × 4.25% round-trip fee → 純費用失血 ~80%），兩者皆 ~−80% PV。
T1+T2 為正確修正應保留。

---

# Phase 4 — 特徵剪枝、Combined kline shaping、Horizon 診斷（2026-05-19~20）

> 用戶 2026-05-19 指示三件套：(a) revert T1+T2（commit d808a50）；(b) drop_column
> 特徵剪枝；(c) 改 CombinedSortino（kline shaping bootstrap + risk_adjusted）。

## Phase 4 Trial 概覽

| Trial | Δ | timesteps | FPS / EV / Sharpe_mean | Decision |
|---|---|---|---:|---|
| 017 | Fit_Model.yaml drop_column 7 → 32 欄（依 baseline.md no_power 清單，60→28 features）| 3M | 544 / +0.12 / 末 **−4.52** | **Abandoned**（無效益） |
| 018 | feedback_type → combined_sortino, alpha=0.5 | 3M | — / +0.09 / **−33~−138** | Abandoned（災難） |
| 019 | combined_alpha 0.5 → 0.1（補完掃描）| 3M | — / +0.11 / 0/−17.9/0 | **Abandoned**（軸結案） |

## Phase 4 核心發現

### F-P4-1. drop_column 無效益（L16）

依 `feature_diag/btcusdt_1min_tagV2_5_1_baseline/baseline.md` 的 no_power 清單
（n=35，扣除 V2-only Regime_VolHigh×3 = 32 欄）剪到 28 features：
- FPS 547→544（**無增益**）— FPS 瓶頸在 env 模擬非 network 輸入維度
- EV/entropy 略差、Sharpe_mean 末段退至 −4.52、行為更震盪

→ `no_power`（單變數 |IC|<閾值）特徵 RL 仍可能組合利用其微弱訊號，一次性大量剪枝
反丟邊際訊號。特徵剪枝不是有效的 lever。Fit_Model.yaml 已還原原始 7 欄。

### F-P4-2. Combined kline shaping 任何 alpha 皆有害（L17/L18）

| alpha | Total Trades | Sharpe_mean | Sharpe_max |
|---:|---:|---:|---:|
| 0（015，純 risk）| 13.5 | **+1.1** | **4.06** |
| 0.1（019）| 1–6.5（更少）| 0/−17.9/0 | 0/−5.6/0 |
| 0.5（018）| 3–10 | −33~−138 | 0 |

非單調——α=0.1 的 Total Trades 比 α=0.5 還更低、Sharpe 皆 ≤0。**任何 kline 劑量
都觸發低活動度崩潰**，只有 α=0 能活躍交易並達正 Sharpe。

TB 分量證據：risk_return 仍有效（max 0.97）；kline 各分量（rsi/macd/candlestick）
nonzero_mean 僅 ±0.02–0.09、極稀疏無結構；hold_incentive 全 0。kline 型態訊號
（RSI/MACD/K 線）在 BTC 1MIN **無預測力**（呼應 p0v2「方向<random」）→ 疊加它
等於注入噪音。alpha=0.5 把唯一有效訊號 risk_return 砍半 + 摻 50% 噪音 → 退化。

→ Combined / kline shaping 軸正式結案。原計畫的「之後 anneal」一併取消（對無 edge
訊號做 anneal 無意義）。

### F-P4-3. A1 Horizon 診斷指認訊號甜蜜點（2026-05-20）

74 features × 5 horizons × 3 splits 完整 IC 計算（`feature_diag/btcusdt_1min/`
ic_long.csv + horizon_analysis.md）：

| horizon | mean \|IC\| | n≥0.02 | n≥0.05 | Train→Test 穩定度 |
|---|---:|---:|---:|---:|
| 1 min | 0.0063 | **1** | 0 | 0.32（接近隨機） |
| 5 min | 0.0119 | 18 | 0 | 0.51 |
| **30 min** | **0.0130** | 16 | **3** | **0.57** |
| 60 min | 0.0118 | 14 | 3 | 0.50 |
| 240 min | 0.0067 | 6 | 0 | 0.41 |

- **h1 純噪音**：只 1 feature ≥0.02、Train→Test 穩定度 0.32
- **h30 訊號甜蜜點**：mean/p90/max IC、穩定度、≥0.05 數量全部最高。Top trend/regime
  特徵（RSI/Regime_Trend/Regime_Quadrant/MS_Return）皆在 h30–h60 峰值
- **經濟對齊**：50× 槓桿下 1 分 BTC ~0.05% 走勢 ≈ 2.5% PV，不到 round-trip fee
  4.25% 的一半（必虧）；30 分 走勢 ~0.3–0.6% → 15–30% PV，覆蓋手續費 3–7 倍

---

# 子專案結論（更新版）

| 議題 | 結論 |
|---|---|
| reward shaping 軸 | **徹底窮盡**：Phase 1/2b/3、T1/T2、Combined 全失敗或飽和 |
| Trial 015（純 risk_adjusted_sortino, only_on_close=false, scale=0.05） | **最佳 baseline**：Sharpe_mean +1.1 / max 4.06，但 CAGR −1 |
| Trial 016（015 + T1/T2 commit 4e2b31d，後 revert 為 d808a50） | T1/T2 修正開倉信用分配與 fee 歸因，但仍 ~−80% PV；T1/T2 仍正確、保留為設計教訓 |
| 真正瓶頸 | **alpha/訊號品質**——多軸一致證實；reward 設計已不是瓶頸 |
| 失敗模式（已釐清） | 015 槓桿爆倉 / 016 過度交易手續費失血，**兩者皆源於每分鐘交易 = h1 噪音層**（A1 證實） |

---

# 重啟建議（依優先序，2026-05-20 更新）

## ① B2 — min-holding-period（強建議，由 A1 直接推導）

**新增** `hp.trade.min_holding_bars: int = 30`，`action_masks.py` 加 Rule D：
position≠0 且 held < min_holding_bars 時 mask 平倉動作（hold 仍允許）。優先序
低於 Rule A（結算強平）。

**設計依據**（雙重證據）：
1. A1：h30 是 IC 甜蜜點（mean 0.013、max 0.058、穩定度 0.57）
2. 經濟性：30 分 BTC 走勢可覆蓋 round-trip fee 3–7 倍

**直接打中**：016 的「過度交易手續費失血」失敗模式（40 筆/ep 在 h1 噪音層交易）。
強制 30 min hold → 交易頻率上限 ~4-5 筆/小時、每筆對齊訊號最強 horizon。

**改動**：`params.py` + `action_masks.py` + `make_env.py` 三檔小修。

## ② 降曝險（次要，原 summary 已建議）

`trade.position_ratio` 0.85 → 0.5（有效曝險 42.5×→25×）。Phase 1 的舊建議；但
p0v2 報告（leverage 10 vs 50 收斂同點）顯示降曝險不解 alpha 問題，只降失血速度。
若 B2 仍不夠可再試。

## ③ 真實 microstructure 資料（重投入）

OFI / Kyle / Volume_Burst 目前皆為 OHLCV proxy；接 trade-level / order book 資料
才可能讓 IC 有質變。成本最高，視資源決定。

## ④ 結案子專案

reward / feedback 軸已徹底窮盡，alpha 限制非本子專案範圍可解。若不採 ①/②/③ 則
015 為最終 baseline，子專案收尾。

---

## 學到（教訓 L12~L18 累積）

| Lesson | 通則 |
|---|---|
| L12 | `enable_risk_reward_only_on_close=false` 即可（不需改碼）讓 return reward dense；但 dense ≠ 有效訊號（013 nonzero_mean ±0.0007 過弱） |
| L13 | drawdown_reward 依賴 `_entry_pv`，僅 only_on_close=true 分支設定它；=false 時 drawdown 恆 0（設計非 bug）。**註：L13 過早結論被 L14 推翻** |
| L14 | 015 證實 reward-scale 校錯是訓練停滯主因——scale 0.05 打破 EV 恆負（轉 +0.14）、Sharpe_mean 轉正 1.1。L11/L13「結構性無解」substantially 不成立 |
| L15 | T1+T2（commit 4e2b31d）修正開倉信用分配與 fee 歸因；hold-collapse 決定性解除（Total Trades 0→13 變 36→40）、不再 liquidation。但 015 的 EV+ 部分是假象，016 EV 退負屬正常。失敗模式由槓桿爆倉轉手續費失血 |
| L16 | drop_column 特徵剪枝（baseline.md no_power 32 欄）無 FPS 亦無品質效益；FPS 瓶頸在 env 模擬非輸入維度；no_power 特徵 RL 仍可能組合利用其微弱訊號 |
| L17 | Combined kline shaping ＝噪音注入：kline 型態訊號在 BTC 1MIN 無 edge，alpha=0.5 把 risk_return 砍半 + 摻噪音 → Sharpe 災難性退化 |
| L18 | alpha 掃描（015/019/018 = α 0/0.1/0.5）非單調——任何 kline 劑量都觸發崩潰；Combined 軸結案、anneal 計畫取消 |
