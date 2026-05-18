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
```

說明圖示：
- `✓` Validated / Keep
- `✗` Abandoned
- `⌛` Active
- `⏸` Pending

---

## 教訓索引（從廢棄分支提煉）

| Lesson ID | 通則                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 來源節點 |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| L01       | `bankruptcy_penalty` 強度必須與 `rollout/ep_rew_mean` 量級對齊；BTC 1MIN long_short 下 ep_rew 可達 +100 量級，bp=-2 完全壓不住 → 起步至少 -10                                                                                                                                                                                                                                                                                                                   | 001      |
| L02       | bp 與 agent trade-frequency 呈**非單調**——bp 過弱（-2）→ hold-collapse；bp 中等（-10）→ 激進爆倉。單動 bp 無法解 Sharpe-trap，需配合 `drawdown_penalty_weight` 或其他結構性 reward 改造                                                                                                                                                                                                                                                                         | 002      |
| L03       | 在 fixed seed + leverage=50 × position_ratio=0.85 的 BTC 1MIN 子專案中，reward-shape 參數（bp / dp_w）對 trading-real 完全無效：002 與 003 不同 dp_w 收斂到**逐位浮點相同**的 best-model trade_log。要破 trap 必須改 exposure（leverage / position_ratio）、seed 或 data split                                                                                                                                                                                  | 003      |
| L04       | L03 部分修正：`risk_return_scale` 調對（×leverage）能解 tanh 飽和（max 從 ≥1.0 降至 ~0.68，nonzero_mean 從 -0.6 移到 +0.07），但**信號修好策略仍爛**。瓶頸從「reward 信號層」轉移到「reward 權重分配層」——drawdown nonzero_ratio (0.978) 壓倒 return (0.0105)。下一步必須降 `risk_drawdown_weight`                                                                                                                                                              | 004      |
| L05       | L03 進一步修正（重要）：`risk_return_scale=2.5 + risk_drawdown_weight=0.3` 雙修讓 CAGR 從 deterministic -1 跳到 0（avoid full liquidation）— 證明 Phase 1「reward-shape 無效」結論是被 tanh 飽和遮蔽的假象。但只破 trap 不足以正獲利，agent 轉 hold-collapse → 需 `risk_lock_in_bonus` 或 P1 win_rate gate 補誘因                                                                                                                                               | 005      |
| L06       | Phase 2 P1 reward shaping 三招組合（risk_return_scale=2.5 + risk_drawdown_weight=0.1 + risk_lock_in_bonus=0.5 + bp=-10）建立穩固 baseline：500K 短訓即達 Win rate > 0.5、持續活躍交易（Trades 末段 20+）、無 liquidation；唯獨 Sharpe 仍 0，疑 budget 不足                                                                                                                                                                                                      | 007      |
| L07       | 3M 完整跑時 Phase 2 baseline 在 step 2457K 突破 Sharpe=6.13 + Win Rate 0.69，但同 step 其他 eval 仍 CAGR=-1，且 tanh 末段 return_max 1.20 又飽和。**alpha 偶發但不穩定**、訓練後段 over-train。對比 Phase 1 baseline 002（Sharpe 6.35 / WR 0.50）：同 trap level 但 WR 顯著升、訓練穩定度遠超                                                                                                                                                                   | 008      |
| L08       | Phase 2 訓練停滯**不是 PPO 參數問題**：lr 3e-4→5e-4 + vf_coef 0.5→1.0 後 30 update 內 approx_kl 仍 0.006<0.01、EV 仍負、ep_rew 無成長                                                                                                                                                                                                                                                                                                                           | 009      |
| L09       | tanh 有**雙向張力**：`risk_return_scale` 太小（0.05）→ tanh 飽和成 ±1 常數、無梯度（Phase 1）；太大（2.5）→ tanh 近線性但輸出趨零、reward~0.02 訊號太弱、critic 無從學（Phase 2 停滯）。dd_w↑ 無法救（010 dd_w=0.5 仍 drawdown_nonzero_mean=0.02）。須找中間 scale 讓 tanh 輸出有意義散佈於 (-1,1)。用戶原計畫 scale=0.05×leverage=2.5 overshot                                                                                                                 | 010      |
| L10       | scale 兩端（2.5 輸出弱 / 0.5 又飽和 return_max=1.29）EV 皆負——單調掃 scale 無法打通訊號鏈。drawdown_nonzero_mean 無論 scale 皆 ±0.02（unrealized PnL 跨 hold-step 平均近零，是結構性而非 scale 問題）。暗示停滯根因可能不在 3 參數空間內                                                                                                                                                                                                                        | 011      |
| L11       | **Phase 2b 結構性結論**：訓練停滯（critic EV 恆負、approx_kl 恆<0.01）在 {risk_return_scale, risk_drawdown_weight, risk_lock_in_bonus} 三參數空間內**無解**。根因：(1) reward 雙峰稀疏（return 僅 on-close ~1-6% step，dense drawdown 跨 hold 平均≈0）；(2) 42.5× 曝險下 episode 結局（liquidate/否）對 observable state 近隨機 → value function 不可學。任何 scalar 權重/scale 調整都無法讓 critic 學會。結構修正需改 reward 為每-step dense（Route B/C 改碼） | 012      |
| L12       | **L11「需改碼才能 dense」結論修正**：`enable_risk_reward_only_on_close=false`（現成參數，非改碼）即可讓 return reward 每 step dense——Trial 013 實測 nonzero_ratio 0.999-1.000（vs only_on_close=true 的 ~1-6%）。但 dense 不等於有效訊號：scale=1.0 下 per-step return reward nonzero_mean 僅 ±0.0007，量級過小（1 分K per-step return 本就微小，tanh 輸出趨零）。瓶頸從「稀疏」轉為「dense 但訊號過弱」——需重新校準 scale 使 per-step tanh 輸出有意義散佈（與 L09 的飽和端相反方向）。另：only_on_close=false 下 risk_drawdown 分量觀測全 0（待查是否 bug） | 013      |
