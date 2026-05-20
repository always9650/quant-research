# Research Tree — btcusdt_1min_longShort

> 子專案：探討 `trading_direction=long_short` 是否改善 reward 分佈左偏狀況
> 啟動日：2026-05-14
> Git 起點：d2c555e
> 基準錨點：configs/btcusdt_1min.yaml（fix_data Trial 002 配置） + long_short 三件套 + bankruptcy_penalty=-2

## 排除軸（沿用其他 summary 的飽和結論）

| 軸                          | 來源              | 狀態                 |
| --------------------------- | ----------------- | -------------------- |
| `trade.leverage`            | memory + fix_data | 鎖死 50（不調整）    |
| `clip_strategy`             | fix_data summary  | 飽和（soft）         |
| `normalize_method`          | fix_data summary  | zscore only          |
| Network2 pooling/norm_first | 受 leak 污染      | 重新從 yaml 預設探索 |

## 樹

```
[001 baseline (long_short)]                                       ✗ Abandoned
 │  觸發：long-only 三段皆 trading-real CAGR ≤ 0
 │  假設：long_short + bankruptcy_penalty=-2 改善 reward 左偏
 │  Action：trial=001
 │  Outcome：sharpe(read)=5.74 / DD=0.999 / CAGR=0；eval_Sharpe_max=0
 │          EarlyKill @ 983K (d_eval_sharpe_regression)
 │  廢棄理由：long_short 結構未解 Sharpe-trap；bp=-2 過弱於 ep_rew~+117
 │  學到 → L01：bankruptcy_penalty 強度需與 ep_rew_mean 量級對齊
 │
 └── [002 bp -2 → -10]                                            ✗ Abandoned
       │  觸發：001 ep_rew~+117 而 bp -2 量級無感
       │  假設：bp=-10 抑制過度開倉
       │  Action：trial=002，只動 bp -2 → -10
       │  Outcome：跑滿 3M。sharpe(read)=6.35 / DD=0.987 / **CAGR=-1**（full liquidation）
       │          中期 eval_Sharpe=-12。agent 從 hold 改激進 → 更快爆倉
       │  廢棄理由：CAGR 惡化、bp 軸連續 2 次無突破
       │  學到 → L02：bp 與 agent trade-frequency 呈非單調——bp 過弱→hold-collapse；
       │         bp 中等→激進爆倉。單動 bp 無法解 Sharpe-trap
       │
       └── [003 drawdown_penalty_weight 0.1 → 0.3]                ✗ Abandoned (Saturate)
              │  觸發：bp 軸 saturate
              │  假設：dp_w↑ 控倉位破 trap
              │  Action：trial=003，drawdown_penalty_weight 0.1 → 0.3，保留 bp=-10
              │  Outcome：**所有 metric 與 002 逐位浮點相同**（sharpe 6.348045 / DD 0.986939 / CAGR -1）
              │           feedback 維度完全飽和
              │  廢棄理由：deterministic liquidation pattern 下 reward shape 無效
              │  學到 → L03

【☐ Phase 1 結案（用戶 2026-05-15 裁示 D）】
   → 詳見 summary.md
   → Phase 1 結論：feedback shape 飽和於 deterministic liquidation

═══════════════════════════════════════════════════════════════════════════
Phase 2 — Reward Decoupling（用戶 2026-05-15 新計畫；非觸發 L03 重啟條件）
═══════════════════════════════════════════════════════════════════════════

> 新假設：Phase 1 的 deterministic liquidation 並非 exposure 物理上限，而是
> `risk_return_scale=0.05` 在 leverage=50 下造成 **tanh 飽和**——所有 raw_return
> 落在 |x| ≫ scale，tanh 趨於 ±1，reward 損失梯度資訊。
> 三路線：A 調 scale、B 改 price return、C log-PV/leverage。先 500K 短訓驗證。

[004 Route A: risk_return_scale 0.05 → 2.5]                        △ Partial
 │  Outcome（491K eval）：
 │    risk_return_max=0.68 ✅, nonzero_mean=+0.074 ✅ (tanh 飽和解除)
 │    eval Sharpe=-9.65 ❌, CAGR=-1.0 ❌
 │  發現：drawdown nonzero_ratio 0.978 vs return 0.0105
 │       → drawdown reward 主宰每 step → reward hacking
 │  決策：tanh hypothesis 部分證實，但非唯一瓶頸 → 跳 Step 3 P1
 │  學到 → L04
 │
 └── [005 P1-1: risk_drawdown_weight 1.0 → 0.3]                    ✓ Keep(partial)
       │  Outcome（491K eval）：CAGR -1.0→**0.0**（avoid liquidation ✅）
       │       Sharpe=0, Trades=10.5 → hold-collapse
       │       drawdown_max 0.50→0.04, return_max 0.68→0.21
       │  學到 → L05：drawdown_weight 1.0→0.3 是 Phase 2 第一個 trading-real
       │            正向訊號；但 agent 過保守 → 需 lock_in_bonus↑
       │
       └── [006 P1-2: risk_lock_in_bonus 0.2 → 0.5]                  △ Partial
              │  Outcome：return_max 0.21→0.78 ✅、nonzero_mean -0→+0.069 ✅
              │       Trades 中段 31.5（agent 嘗試交易）、末段 6（entropy collapse）
              │       CAGR=0 維持、Sharpe=0 仍未破
              │  決策：lock_in_bonus 信號正確但 drawdown 仍壓抑後期 → 再降 drawdown_weight
              │
              └── [007 P1-3: risk_drawdown_weight 0.3 → 0.1]          ✓ Keep (P2-best baseline)
                     │  Outcome（491K eval）：
                     │    ✅ Trades 末段 20.5（vs 005=10.5/006=6, 不再崩潰）
                     │    ✅ Win Rate 0.548（首破 0.5）
                     │    ✅ return_nonzero_mean +0.144（3.5× vs 005, 信號 strong）
                     │    ✅ CAGR=0、DD=0.81（穩定避免 liquidation）
                     │    ❌ Sharpe=0 仍未破（500K 可能太短）
                     │  學到 → L06：P1 reward shaping 三招（scale=2.5 + dd_w=0.1 + lock_in=0.5
                     │           + bp=-10）能建立穩固 baseline，Win rate > 0.5 + 持續活躍交易
                     │
                     └── [008 進 3M 完整跑]                               △ Milestone（部分成功）
                            │  Outcome：
                            │    ✅ Sharpe_max=6.13 @ 2457K（首次正 Sharpe，14 個 eval 持平 0 後突破）
                            │    ✅ Win Rate=0.6875（vs Phase 1 baseline 0.50）
                            │    ✅ 訓練全程 ep_rew~-6 穩定（vs Phase 1 +500 爆衝）
                            │    ❌ Sharpe_mean=-11.2 @ 2457K（其他 eval episode 仍爆倉）
                            │    ❌ CAGR_mean=-1.0、DD=0.98（同 step）
                            │    ❌ tanh 末段 return_max 1.20 又飽和（early 0.61）
                            │  學到 → L07：Phase 2 reward shaping 讓 agent 找到偶發 alpha
                            │            （Sharpe=6.13 episode），但不穩定；
                            │            tanh 末段重新飽和暗示 over-train
                            │
                            └── [009 PPO 訊號鏈強化: lr 3e-4→5e-4, vf_coef 0.5→1.0]   ✗ Abandoned
                                   │  Outcome（30 update）：三項全失敗
                                   │    approx_kl 0.0061<0.01 ❌、EV 0.010→-0.144<0 ❌
                                   │    ep_rew_mean -6.34→-6.74 無成長 ❌
                                   │  廢棄理由：lr↑+vf_coef↑ 後 approx_kl 幾乎沒動
                                   │           → policy gradient 本身趨零
                                   │  學到 → L08：問題不在 PPO 參數，在 reward 設計
                                   │
                                   └── 【Route B/C 改碼方向 — 用戶 2026-05-15 否決】
                                          改回三參數內探索（見下 Phase 2b）

═══════════════════════════════════════════════════════════════════════════
Phase 2b — 三參數內解訓練停滯（用戶 2026-05-15 指示；2M+ timesteps）
═══════════════════════════════════════════════════════════════════════════

> 約束：只動 risk_return_scale / risk_drawdown_weight / risk_lock_in_bonus，
> 不改程式碼；trial 用 2M+（500K 太短，1M-2M 才見趨勢）。
> 訓練停滯根因（L08）：critic 無可學 dense 訊號。dense 訊號 = drawdown_reward，
> 被 dd_w=0.1 餓死。scale=2.5 已脫離 tanh 飽和 → 提高 dd_w 應安全。

[010 dd_w 0.1 → 0.5（scale=2.5, 2M, 48% 終止）]                   ✗ Abandoned
 │  Outcome（58 update）：EV -0.10、approx_kl 0.005 訊號鏈仍死
 │       drawdown_nonzero_mean 僅 0.020（即使 dd_w=0.5）
 │  廢棄理由：dd_w 不是問題；揭露真因 = scale=2.5 讓 tanh 輸出過小
 │  學到 → L09：tanh 雙向張力——scale 太小(0.05)飽和成常數無梯度；
 │         scale 太大(2.5)近線性但輸出趨零、reward~0.02 訊號太弱。
 │         需中間 scale 讓 tanh 輸出有意義散佈於 (-1,1)
 │
 └── [011 scale 2.5 → 0.5（dd_w=0.5, 2M）]                         ✗ Abandoned
       │  Outcome（2M 跑滿）：return_max 1.29（又飽和！）、EV 0.010→-0.21
       │       approx_kl 0.0056、ep_rew 無成長、drawdown_nonzero_mean ±0.02
       │  廢棄理由：scale=0.5 swing 回飽和端；兩端 scale EV 皆負
       │  學到 → L10：scale 2.5（弱）與 0.5（飽和）EV 皆負——
       │         單調 scale 掃描無法打通訊號鏈
       │
       └── [012 scale 1.0（中間點, dd_w=0.5, 2M）]                   ✗ Abandoned（Saturate）
              │  Outcome（2M 跑滿）：EV 0.010→-0.18 仍負、return_max 1.50 仍飽和
              │       approx_kl 0.0052、ep_rew 無成長
              │  廢棄理由：三個 scale 值 EV 全負
              │  學到 → L11

【☐ Phase 2b 結案 — 訓練停滯在 3 參數空間內確認無解】
   9 trial（004-012）橫掃 scale{2.5,1.0,0.5}×dd_w{0.1,0.5}×lock_in{0.2,0.5}
   ×lr{3e-4,5e-4}×vf_coef{0.5,1.0} → EV 恆負、approx_kl 恆 <0.01vu
   結構性根因見 L11；結構修正需 Route B/C 改碼（用戶已否決）
   → 詳見 summary.md「Phase 2 結案」段
```

═══════════════════════════════════════════════════════════════════════════
Phase 3 — Dense Reward 驗證（用戶 2026-05-18 指示）
═══════════════════════════════════════════════════════════════════════════

> 新假設：L11/F-P2-4 的「reward 雙峰稀疏」結構根因，其實不需改碼即可解——
> `enable_risk_reward_only_on_close` 本身就是參數（預設 false）。Phase 2 全程
> 以 `=true`（return reward 僅平倉計算 ~1-6% step）跑，造成 critic 無 dense 訊號。
> 改為 `=false` 後 return reward 每 step 計算 `tanh(per_step_return/scale)`，理論上
> 為 dense。本 trial 先 1M 短訓驗證「only_on_close=false 是否真的非稀疏」。

```
[013 only_on_close=false dense-reward 驗證]                       △ Partial（驗證成功，揭露新瓶頸）
 │  觸發：F-P2-4 指認 reward 雙峰稀疏（only_on_close=true）為訓練停滯結構根因
 │  假設：only_on_close=false → return reward 每 step dense → critic 有可學訊號
 │  Action：trial=013
 │    enable_risk_reward_only_on_close=false（vs Phase 2 全程 true）
 │    risk_return_scale=1.0 / risk_drawdown_weight=0.5 / risk_lock_in_bonus=0.5
 │    （沿用 010-012 中段探索值）；bankruptcy_penalty=-2；total_timesteps=1M
 │  程式碼確認（risk_adjusted.py:88-90）：_gate_on_close=false 走每-step 分支，
 │    return reward 機制上 dense（非 sparse）
 │  Outcome（1M，6 次 eval）：
 │    ✅ risk_return_nonzero_ratio 0.999-1.000 → return reward 確認 dense（非稀疏）
 │       對比 Phase 2 only_on_close=true 的 ~1-6% → 稀疏問題解除
 │    ❌ risk_return_nonzero_mean ±0.0007 → dense 但量級極小、平均近零（訊號太弱）
 │       scale=1.0 對 1 分K 微小 per-step return → tanh 輸出趨零（即 L09 弱訊號端）
 │    ❌ eval CAGR mean -0.5~0 / Sharpe=0 → 1M 內無策略突破
 │    ⚠ risk_drawdown_nonzero_ratio 全程 0.000，但 eval Max Drawdown 實際 0.83-0.96
 │       → drawdown reward 分量疑似未正常觸發，待查
 │  學到 → L12
 │
 └── [014 only_on_close 回 true + 重校 scale/dd_w/lock_in]            ✗ Abandoned
        │  觸發：L12 指認 only_on_close=false 下 drawdown reward 死訊號
        │       （_entry_pv 在 false 分支從不設定，sortino L113-122 完全沒碰）
        │  程式碼確認：drawdown reward = tanh((curr_pv−_entry_pv)/scale)
        │       設計上僅在 only_on_close=true 才有 dense 額外訊號；
        │       false 模式 _entry_pv 恆 None → drawdown 恆 0（非 bug，是設計）
        │  假設：回 only_on_close=true 復活 dense drawdown 訊號，
        │       並重校 scale 脫離 L09 雙向張力（0.05 飽和 / 0.5~2.5 過弱）
        │  Action：trial=014
        │    enable_risk_reward_only_on_close=true（回 config 預設）
        │    risk_return_scale 0.05 → 0.2（取 L09 飽和端與過弱端中間）
        │    risk_drawdown_weight 1.0 → 1.5（dense 主訊號加重，餵 critic）
        │    risk_lock_in_bonus 0.2 → 0.5（L06 已驗證有效誘因）
        │    bankruptcy_penalty=-2；total_timesteps=3M（預設）
        │  Outcome（3M，18 eval）：
        │    ✅ drawdown reward 復活：nonzero_ratio 0.000(013)→0.58→0.84-0.87
        │       nonzero_mean 0.22→0.41（vs Phase 2 ±0.02，~15× 量級提升）
        │       → 證實 only_on_close=true 讓 _entry_pv 被追蹤、drawdown dense
        │    ❌ EV 全程恆負（-0.07~-0.17），approx_kl 恆 <0.01，ep_rew 無成長
        │    ❌ Sharpe/Sortino/CAGR 18 eval 全 0，無策略突破
        │    ⚠ risk_drawdown_max=1.4999（=dd_w 1.5×tanh→1）→ scale=0.2 對
        │       cumulative unrealized 過小、drawdown 分量 tanh 飽和
        │    ✅ 唯一正面：避免 liquidation（total_assets $1647-1990，無 $0）
        │  廢棄理由：dense drawdown 訊號復活且量級充足，EV 仍恆負——
        │           reward 密度/量級不是瓶頸，再次印證 L11 結構性根因
        │  學到 → L13
        │
        └── [015 回 only_on_close=false + scale 1.0→0.05]              △ Milestone（訓練軸首次突破）
               │  觸發：用戶 2026-05-18 指示回 only_on_close=false（dense per-step
               │       return 路線），透過 TB log 重校 scale
               │  TB 證據：Training_13（013, scale=1.0）risk_return_max 僅 0.06-0.24
               │       → per-step 訊號被 scale 過大壓進 tanh 線性零區
               │  程式碼事實：only_on_close=false 下 risk_drawdown_weight 與
               │       risk_lock_in_bonus 皆失效（_entry_pv 恆 None、lock_in 僅
               │       gate 分支加）→ 唯一有效旋鈕為 risk_return_scale
               │  假設：scale 回 config 設計值 0.05（013 的 1.0 為 20× 偏離），
               │       per-step return 訊號增強 20× → critic 有可學 dense 訊號
               │  Action：trial=015
               │    enable_risk_reward_only_on_close=false
               │    risk_return_scale 1.0 → 0.05（config「BTC 50x 建議」值）
               │    bankruptcy_penalty=-2；total_timesteps=3M（預設）
               │  Outcome（3M，18 eval）：
               │    ✅ risk_return_max 0.72-0.99（vs 013 的 0.06-0.24）
               │       → scale=0.05 把 per-step 訊號帶進有意義 tanh 範圍
               │    ✅ EV -0.004 → +0.058 → +0.142（**子專案首次轉正**，
               │       打破 L08/L11「EV 恆負」）
               │    ✅ approx_kl 0.011-0.016（首次 >0.01，policy 真正在動）
               │    ✅ ep_rew_mean -27 → -9（明確學習趨勢）
               │    ✅ Sharpe_mean 末段 0.80-1.19 正值、Sharpe_max 4.06；
               │       Sortino_mean 末段最高 11.98、Best 87.95
               │    ❌ CAGR_mean 仍 -1.0~-0.5（liquidation 未解）
               │    ❌ Max Drawdown 0.90-0.98、profit_factor <1（0.82-0.85）
               │  判定：訓練停滯（L08/L11）大幅改善——scale 校正即解，
               │       reward-scale 確是訓練軸真因之一；但 trading-real 仍敗
               │  學到 → L14
```

═══════════════════════════════════════════════════════════════════════════
程式碼修正 — Reward 值稽核 + T1/T2 手續費歸因（用戶 2026-05-19 指示）
═══════════════════════════════════════════════════════════════════════════

> 起因：用戶質疑 risk_adjusted_sortino 開倉 reward 大機率為負。稽核 broker.py
> + account.py 確認手續費機制，並列出 reward 在所有 (action × position) 下的
> =0 / ≠0 情形，據此擬定修改方向。

**稽核發現（手續費機制）**
- `account.py` buy/short/sell/cover 皆 `add_realized_pnl(-fee)` → fee 進 PV →
  risk_adjusted_sortino 用 PV-to-PV 變化算 reward，**手續費已隱式且正確反映**
  （非「沒算手續費」）。
- 量化：開倉手續費 = leverage 50 × position_ratio 0.85 × cost 0.0005 =
  2.125% PV。Mode B（only_on_close=false）開倉步 ret_reward = tanh(-0.425)
  ≈ **-0.40** 尖刺，全砸在 Buy 動作上 → 反交易偏置。

**Reward 值表三大問題**
- P1：開倉步兩模式錯法相反——Mode A 開倉=0 且 entry fee 隱形（under）；
  Mode B 開倉=-0.40 尖刺（over + 信用分配錯置）。
- P2：無倉 0→0 永遠=0，agent 空手期間零梯度（sparse 真因之一）。
- P3：Mode A 雙峰稀疏（無倉+開倉皆 0）。

**已實作修正（commit 4e2b31d，未跑 trial）**
- T1：開倉步 ret_reward=0（兩模式統一），移除 Mode B 的 -0.40 尖刺。
- T2：`_entry_pv` 改記 pre-fee（prev_pv），經 `_pending_entry_pv` 暫存、
  開倉次一步才提升 → 開倉步 drawdown 仍=0（配合 T1），持倉 drawdown 與
  平倉 realized 皆含 round-trip 雙邊手續費。無介面變更。
- 驗證：兩模式 open 步 total reward=0；持倉 drawdown 帶 -fee 偏置；
  平倉 realized 須超越 pre-fee 基準才為正（lock_in 觸發須真正獲利）。
- T3（無倉 0→0 機會成本訊號）暫不實作。

```
[016 T1+T2 驗證（015 配置 + 程式碼修正）]                          △ Partial（修正成功，揭露新失敗模式）
 │  觸發：commit 4e2b31d 修正開倉步 reward 信用分配，需實測
 │  假設：開倉步去除 -0.40 尖刺 + fee 歸因整筆交易 → 緩解 hold-collapse、
 │       agent 願意交易、critic 學到「打贏 round-trip fee」的訊號
 │  Action：trial=016，配置同 015（only_on_close=false, scale=0.05,
 │    bankruptcy_penalty=-2, single_longShort），差異僅 T1+T2 程式碼修正
 │  對照組：Trial 015（同配置、修正前）
 │  Outcome（3M，18 eval）：
 │    ✅ Total Trades 36→40（vs 015 的 0→13.5）→ T1 決定性解除 hold-collapse
 │    ✅ risk_return_nonzero_ratio 1.0→0.51-0.65 → 開倉步已歸 0（T1）
 │    ✅ risk_drawdown_nonzero_ratio 0.000→0.01-0.31 → Mode B drawdown 復活（T2）
 │    ✅ entropy_loss 維持 -0.79（vs 015 崩潰至 -0.19）→ 持續探索
 │    ✅ CAGR_mean 0.0（vs 015 -1.0）→ 不再 liquidation
 │    ❌ EV -0.21 恆負（vs 015 +0.142）、approx_kl 0.002-0.006、ep_rew -22→-19
 │    ❌ Sharpe_mean/max 全 0（vs 015 1.1/4.06）
 │    ⚠ 失敗模式轉移：015 槓桿爆倉 → 016 過度交易（40 筆/ep）手續費失血，
 │       兩者最終皆 ~-80% PV（total_assets ~1865 vs ~1940）
 │  判定：T1+T2 達成所有設計目標、產生更健康訓練狀態，但不足以製造 alpha
 │  學到 → L15
```

═══════════════════════════════════════════════════════════════════════════
新方向（用戶 2026-05-19 指示）— 特徵剪枝 + Combined kline shaping
═══════════════════════════════════════════════════════════════════════════

> 用戶裁示：(a) revert T1+T2（commit 4e2b31d → revert d808a50）；
> (b) 改走 CombinedSortino（kline shaping bootstrap 探索 + risk_adjusted 掛勾
> 真實 PV），kline 分量晚期 anneal 回歸純 risk；(c) 先做 drop_column 特徵剪枝。

```
[017 drop_column 特徵剪枝]                                        ✗ Abandoned（無效益）
 │  觸發：p0v2 + baseline.md 指認大量 no_power 特徵稀釋 SNR
 │  Action：Fit_Model.yaml BTCUSDT drop_column 7 → 32 欄
 │    依 feature_diag/btcusdt_1min_tagV2_5_1_baseline/baseline.md 的 no_power
 │    清單（n=35）扣除 V2-only Regime_VolHigh×3 → 32 欄；60→28 features
 │    保留 Momentum_x_Hurst（strong_test）、Skew_State_50、OC_Gap_x_Hurst
 │  配置同 015（risk_adjusted_sortino, only_on_close=false, scale=0.05），
 │    程式碼為 revert 後（無 T1+T2）→ 對照組＝Trial 015
 │  Outcome（3M，18 eval）：
 │    ❌ FPS 547→544（無增益）— 瓶頸在 env 模擬非特徵維度
 │    ❌ EV +0.142→+0.123、entropy/ep_rew 略差、Sharpe_mean 末段退至 -4.52
 │    ❌ Total Trades 與 total_assets 較 015 更震盪
 │  廢棄理由：無 FPS 亦無品質效益；Fit_Model.yaml 已還原 7 欄
 │  學到 → L16
 │
 └── [018 Combined kline shaping baseline]                         ✗ Abandoned（kline=噪音）
        │  觸發：用戶 2026-05-19 指示——kline shaping 作探索鷹架 bootstrap，
        │       彌補 risk_adjusted_sortino reward=0（無倉/開倉）的稀疏狀況
        │  Action：trial=018，feedback_type risk_adjusted_sortino → combined_sortino
        │    （reward = alpha·kline + (1-alpha)·risk_sortino）；combined_alpha=0.5
        │    其餘同 015（only_on_close=false, scale=0.05, bp=-2）；revert 後程式碼
        │  對照組：Trial 015（純 risk_adjusted_sortino）
        │  Outcome（3M，18 eval）：
        │    ❌ Sharpe_mean 末段 -33.8/-138.8/0（vs 015 +1.1）災難性
        │    ❌ Total Trades 2→3-10（比 015 更少，與「bootstrap 探索」相反）
        │    TB 分量：risk_return_max 0.97（有效）；kline 各分量 nonzero_mean
        │      僅 ±0.02-0.09、極稀疏無結構；hold_incentive 全 0
        │  廢棄理由：kline 型態訊號（RSI/MACD/K線）在 BTC 1MIN 無預測力
        │    （呼應 p0v2 方向<random）→ 非鷹架而是噪音。alpha=0.5 把 015
        │    唯一有效訊號 risk_return 砍半 + 摻入 50% 噪音 → 退化策略
        │  學到 → L17
        │
        └── [019 Combined alpha 0.5 → 0.1（補完 alpha 掃描）]            ✗ Abandoned（Combined 軸結案）
               │  觸發：用戶 2026-05-19 裁示——018 失敗於 alpha=0.5，補完低 alpha 端
               │  假設：alpha=0.1（0.9·risk + 0.1·kline）kline 劑量小、干擾少，
               │       應接近 015；驗證 Combined 軸是否在任何 alpha 有用
               │  Action：trial=019，combined_alpha 0.5 → 0.1，其餘同 018
               │  Outcome（3M，18 eval）：
               │    ❌ Total Trades 末段 1-6.5（比 α=0.5 的 018 還更低）
               │    ❌ Sharpe_mean 0/-17.9/0、Sharpe_max 從未轉正（vs 015 +1.1/4.06）
               │  廢棄理由：非單調——任何 kline 劑量（0.1/0.5）皆使 agent 崩成
               │    低活動度、Sharpe≤0；只有 α=0（純 risk）能活躍交易達正 Sharpe
               │  學到 → L18

【☐ Combined / kline shaping 軸結案（alpha 掃描完成）】
   015(α=0) / 019(α=0.1) / 018(α=0.5) → α=0 嚴格最佳。
   kline 型態訊號在 BTC 1MIN 無 edge，任何疊加皆有害。
   anneal 計畫一併取消（對無 edge 訊號 anneal 無意義）。
   → 最佳 baseline 維持 Trial 015（純 risk_adjusted_sortino, scale=0.05）。
```

═══════════════════════════════════════════════════════════════════════════
A1 Horizon 診斷（用戶 2026-05-20 裁示，B2 前置量測）
═══════════════════════════════════════════════════════════════════════════

> 報告：`autoresearch/feature_diag/btcusdt_1min/horizon_analysis.md`
> 數據：`autoresearch/feature_diag/btcusdt_1min/ic_long.csv`（74 features × 5 horizons × 3 splits）

跨特徵 Test |IC| 中位數 / 樣本數 ≥0.02：
- h1: 0.0036 / 1   ← **純噪音**
- h5: 0.0075 / 18
- **h30: 0.0070 / 16 (mean 0.013、max 0.058、frac_stable 0.57)** ← 訊號甜蜜點
- h60: 0.0061 / 14 (mean 0.012、max 0.056)
- h240: 0.0049 / 6 ← 衰退

Top trend/regime 特徵（RSI/Regime_Trend/Regime_Quadrant/MS_Return）皆在 h30~h60 峰值。

**經濟性對應**：50× 槓桿下 1 分 BTC ~0.05% 走勢 ≈ 2.5% PV，**不到 round-trip
fee 4.25% 的一半 → h1 無 edge 必虧**；30 分 走勢 ~0.3-0.6% → 15-30% PV，
可覆蓋手續費 3-7 倍。

→ **直接 implication**：B2 min-holding-period 應設 **30 bars**——強制 agent
在訊號最強的時間尺度交易、覆蓋手續費門檻。

═══════════════════════════════════════════════════════════════════════════
建議方向 B2 — min-holding-period（pending 用戶裁示）
═══════════════════════════════════════════════════════════════════════════

> 由 A1 horizon 診斷直接推導。**注意三個概念區分**：
> - **h（forecast horizon）**：IC 分析的預測前瞻 bar 數，與資料解析度無關。資料
>   始終是 1MIN kline；h30 = 用當下特徵預測 30 分鐘後 log return 的 IC。
> - **slide_window**：observation 端參數（網路看過去 N 根 bar 作為 state）。
> - **min-holding-period**：action 端約束（**新概念，params.py 未存在**），
>   開倉後 N 個 bar 內禁止平倉。

## B2 設計

**新增參數**（`modules/params.py` TradeConfig）：
```
min_holding_bars: int = 30   # 30 bars = 30 min（1MIN kline）
```

**action_masks.py 新增 Rule D（min_hold）**：在 `ActionMasks.get_forbidden_actions`
條件鏈中加：
```
if position != 0 and entry_dt is not None:
    held_minutes = (current_dt - entry_dt).total_seconds() / 60
    if held_minutes < self.min_holding_bars:
        if position > 0: forbidden.add(self.sell_idx)   # 多倉禁平
        else:            forbidden.add(self.buy_idx)    # 空倉禁平
        # hold 動作仍允許；只禁平倉
```

**優先順序**：Rule A（結算 T-1min 強平）> Rule D（min_hold）。BTC settlement_times
= ['00:00','08:00','16:00']（每 8 小時），30 min hold 在大多時段不衝突；近結算
時 A 覆蓋 D（強制平倉）。

**make_env.py** 把 `hp.trade.min_holding_bars` 傳入 `ActionMasks.__init__`。

## 為何選 30

A1 雙重證據：
- **訊號層**：h30 mean |IC| 0.013、p90 0.037、max 0.058、Train→Test 穩定度 0.57，
  全部最高。Top trend/regime 特徵（RSI/Regime/MS_Return）皆在 h30~h60 峰值。
- **經濟層**：30 分鐘 BTC 走勢 ~0.3-0.6% × 50× 槓桿 = 15-30% PV，可覆蓋
  round-trip fee 4.25% 的 3-7 倍。

## 預期效益

直接打中 016 揭露的「過度交易手續費失血」失敗模式（40 筆/ep、IC~0 的 1-min 噪音
頻率交易）。強制 30 min hold → 交易頻率上限約 4-5 筆/小時、每筆對齊訊號最強 horizon。

## 待用戶裁示

- 是否實作 B2（會動 `params.py`、`action_masks.py`、`make_env.py` 三檔；提交
  commit 但不開 worktree，依 2026-05-19 設定）？
- min_holding_bars 起點：建議 **30**；可選 60 作 sweep。


說明圖示：
- `✓` Validated / Keep
- `✗` Abandoned
- `⌛` Active
- `⏸` Pending

---

## 教訓索引（從廢棄分支提煉）

| Lesson ID | 通則                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | 來源節點 |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| L01       | `bankruptcy_penalty` 強度必須與 `rollout/ep_rew_mean` 量級對齊；BTC 1MIN long_short 下 ep_rew 可達 +100 量級，bp=-2 完全壓不住 → 起步至少 -10                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 001      |
| L02       | bp 與 agent trade-frequency 呈**非單調**——bp 過弱（-2）→ hold-collapse；bp 中等（-10）→ 激進爆倉。單動 bp 無法解 Sharpe-trap，需配合 `drawdown_penalty_weight` 或其他結構性 reward 改造                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | 002      |
| L03       | 在 fixed seed + leverage=50 × position_ratio=0.85 的 BTC 1MIN 子專案中，reward-shape 參數（bp / dp_w）對 trading-real 完全無效：002 與 003 不同 dp_w 收斂到**逐位浮點相同**的 best-model trade_log。要破 trap 必須改 exposure（leverage / position_ratio）、seed 或 data split                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | 003      |
| L04       | L03 部分修正：`risk_return_scale` 調對（×leverage）能解 tanh 飽和（max 從 ≥1.0 降至 ~0.68，nonzero_mean 從 -0.6 移到 +0.07），但**信號修好策略仍爛**。瓶頸從「reward 信號層」轉移到「reward 權重分配層」——drawdown nonzero_ratio (0.978) 壓倒 return (0.0105)。下一步必須降 `risk_drawdown_weight`                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 004      |
| L05       | L03 進一步修正（重要）：`risk_return_scale=2.5 + risk_drawdown_weight=0.3` 雙修讓 CAGR 從 deterministic -1 跳到 0（avoid full liquidation）— 證明 Phase 1「reward-shape 無效」結論是被 tanh 飽和遮蔽的假象。但只破 trap 不足以正獲利，agent 轉 hold-collapse → 需 `risk_lock_in_bonus` 或 P1 win_rate gate 補誘因                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 005      |
| L06       | Phase 2 P1 reward shaping 三招組合（risk_return_scale=2.5 + risk_drawdown_weight=0.1 + risk_lock_in_bonus=0.5 + bp=-10）建立穩固 baseline：500K 短訓即達 Win rate > 0.5、持續活躍交易（Trades 末段 20+）、無 liquidation；唯獨 Sharpe 仍 0，疑 budget 不足                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | 007      |
| L07       | 3M 完整跑時 Phase 2 baseline 在 step 2457K 突破 Sharpe=6.13 + Win Rate 0.69，但同 step 其他 eval 仍 CAGR=-1，且 tanh 末段 return_max 1.20 又飽和。**alpha 偶發但不穩定**、訓練後段 over-train。對比 Phase 1 baseline 002（Sharpe 6.35 / WR 0.50）：同 trap level 但 WR 顯著升、訓練穩定度遠超                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | 008      |
| L08       | Phase 2 訓練停滯**不是 PPO 參數問題**：lr 3e-4→5e-4 + vf_coef 0.5→1.0 後 30 update 內 approx_kl 仍 0.006<0.01、EV 仍負、ep_rew 無成長                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 009      |
| L09       | tanh 有**雙向張力**：`risk_return_scale` 太小（0.05）→ tanh 飽和成 ±1 常數、無梯度（Phase 1）；太大（2.5）→ tanh 近線性但輸出趨零、reward~0.02 訊號太弱、critic 無從學（Phase 2 停滯）。dd_w↑ 無法救（010 dd_w=0.5 仍 drawdown_nonzero_mean=0.02）。須找中間 scale 讓 tanh 輸出有意義散佈於 (-1,1)。用戶原計畫 scale=0.05×leverage=2.5 overshot                                                                                                                                                                                                                                                                                                                                                                                                                            | 010      |
| L10       | scale 兩端（2.5 輸出弱 / 0.5 又飽和 return_max=1.29）EV 皆負——單調掃 scale 無法打通訊號鏈。drawdown_nonzero_mean 無論 scale 皆 ±0.02（unrealized PnL 跨 hold-step 平均近零，是結構性而非 scale 問題）。暗示停滯根因可能不在 3 參數空間內                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | 011      |
| L11       | **Phase 2b 結構性結論**：訓練停滯（critic EV 恆負、approx_kl 恆<0.01）在 {risk_return_scale, risk_drawdown_weight, risk_lock_in_bonus} 三參數空間內**無解**。根因：(1) reward 雙峰稀疏（return 僅 on-close ~1-6% step，dense drawdown 跨 hold 平均≈0）；(2) 42.5× 曝險下 episode 結局（liquidate/否）對 observable state 近隨機 → value function 不可學。任何 scalar 權重/scale 調整都無法讓 critic 學會。結構修正需改 reward 為每-step dense（Route B/C 改碼）                                                                                                                                                                                                                                                                                                            | 012      |
| L12       | **L11「需改碼才能 dense」結論修正**：`enable_risk_reward_only_on_close=false`（現成參數，非改碼）即可讓 return reward 每 step dense——Trial 013 實測 nonzero_ratio 0.999-1.000（vs only_on_close=true 的 ~1-6%）。但 dense 不等於有效訊號：scale=1.0 下 per-step return reward nonzero_mean 僅 ±0.0007，量級過小（1 分K per-step return 本就微小，tanh 輸出趨零）。瓶頸從「稀疏」轉為「dense 但訊號過弱」——需重新校準 scale 使 per-step tanh 輸出有意義散佈（與 L09 的飽和端相反方向）。另：only_on_close=false 下 risk_drawdown 分量觀測全 0（待查是否 bug）                                                                                                                                                                                                               | 013      |
| L13       | **L12「drawdown 全 0」釐清＝設計非 bug**：`drawdown_reward=tanh((curr_pv−_entry_pv)/scale)` 依賴 `_entry_pv`，而 `_entry_pv` 僅在 `only_on_close=true` 分支設定/清空（sortino L97-109）；`=false` 的 else 分支完全不碰 → `_entry_pv` 恆 None → drawdown 恆 0。Trial 014 回 `only_on_close=true` 後 drawdown reward 確實復活：nonzero_ratio 0.000→0.84-0.87、nonzero_mean 0.22→0.41。**註（被 L14 修正）**：014 當時據此推論「reward 密度/量級皆非瓶頸、坐實 L11」，但該結論過早——014 的失敗其實是 `only_on_close=true` 讓 return reward 重新稀疏 + scale=0.2 對 drawdown 飽和（drawdown_max 1.4999）。真正的對照組是 015。                                                                                                                                                 | 014      |
| L18       | **Combined alpha 掃描完成——軸結案**：015(α=0)/019(α=0.1)/018(α=0.5) 三點顯示 kline 對表現的傷害**非單調**——α=0.1 的 Total Trades（1-6.5）比 α=0.5（3-10）還低，兩者 Sharpe 皆 ≤0。並非「劑量正比稀釋」，而是任何 kline>0 都觸發低活動度崩潰；只有 α=0（純 risk）能活躍交易並達正 Sharpe（+1.1/max 4.06）。Combined / kline shaping 軸正式結案，anneal 計畫取消（對無 edge 訊號 anneal 無意義）。最佳 baseline 維持 Trial 015。                                                                                                                                                                                                                                                                                                                                             | 019      |
| L17       | **Combined kline shaping ＝噪音注入，非探索鷹架**：Trial 018（combined_sortino, alpha=0.5）vs 015 災難性惡化（Sharpe_mean +1.1 → −33~−138、Total Trades 更少）。TB 分量證據：risk_return 仍有效（max 0.97），但 kline 各分量（rsi/macd/candlestick）nonzero_mean 僅 ±0.02-0.09、極稀疏無結構、hold_incentive 全 0。根因：kline 獎勵型態匹配，但 RSI/MACD/K線型態在 BTC 1MIN 無預測力（呼應 p0v2「方向<random」）→ 疊加 kline 等於注入噪音。alpha=0.5 把唯一有效訊號 risk_return 砍半、再摻 50% 噪音 → 退化成近乎不交易。推論：對無 edge 的 kline 訊號做 anneal 也無意義（高 kline 早期＝高噪音早期）。「kline 作 bootstrap」前提不成立。                                                                                                                                   | 018      |
| L16       | **drop_column 特徵剪枝無效益**：依 baseline.md 的 no_power 清單把 BTCUSDT 特徵由 60 砍到 28（drop 32 欄），Trial 017 vs 015 實測：FPS 547→544 無增益（FPS 瓶頸在 env 模擬，非 network 輸入維度）；EV/entropy/ep_rew 略差、Sharpe_mean 末段退至 −4.52、行為更震盪。`no_power`（單變數                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | IC       | <閾值）特徵 RL 仍可能組合利用其微弱訊號，一次性大量剪枝反丟邊際訊號。特徵剪枝不是有效的 lever。Fit_Model.yaml 已還原原始 7 欄。 | 017 |
| L15       | **T1+T2（commit 4e2b31d）驗證——修正成功但揭露 015 EV+ 為假象**：T1（開倉步中性化）決定性解除 hold-collapse（Total Trades 0→13 變 36→40、一開始就活躍）；T2 讓 Mode B drawdown 復活（nonzero_ratio 0→0.01-0.31）並帶 −fee 偏置；entropy 不再提前崩潰、CAGR 由 −1 變 0（不再 liquidation）。**但 EV 由 +0.14 退回 −0.21**——關鍵解讀：015 的 EV+ 來自 critic 學會預測「開倉 −0.40 確定性尖刺」+ 熵崩潰後的確定性 policy，是假象（015 CAGR 仍 −1，從未獲利）。016 移除尖刺後 policy 持續探索 → 回報變噪 → EV 退負，屬正常而非退步。**失敗模式轉移**：015 槓桿爆倉 → 016 過度交易（40 筆/ep、無 edge）手續費失血，兩者皆 ~−80% PV。再度坐實瓶頸＝訊號/alpha 品質（IC~0.05，見 p0v2 diagnostic_report），非 reward shaping。T1+T2 為正確修正應保留，但不足以製造不存在的 alpha。 | 016      |
| L14       | **L11/L13「結構性無解」結論大幅修正**：Trial 015（`only_on_close=false` + `risk_return_scale` 1.0→0.05）首次打破訓練停滯——EV 由恆負轉 **+0.142**、approx_kl 首次 >0.01、ep_rew -27→-9、Sharpe_mean 轉正（0.8-1.2）/ Sharpe_max 4.06。證明 L08/L11 的「critic EV 恆負」**substantially 是 reward-scale 校錯造成**（013 用 scale=1.0、014 用 0.2，皆偏離 config 設計值 0.05 達 4-20×），非「42.5× 曝險下不可學」的物理結構根因。**但 trading-real 仍敗**：CAGR_mean -1.0、DD 0.90-0.98、profit_factor<1——agent 學到正 Sharpe/Sortino 的 per-step 報酬分佈，卻仍 liquidate。剩餘瓶頸由「reward shaping 軸」轉移到「exposure 軸」（50× leverage 的尾端風險），與 [[project_btcusdt_50x_liquidation]] 互鎖，已非 feedback 參數可解。                                            | 015      |
