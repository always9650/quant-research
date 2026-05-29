# Research Tree — btcusdt_1min_combined_v2 (debug)

> 對照 `autoresearch/btcusdt_1min_combined_v2/research_tree.md`（主 reward-shaping 探索）為兄弟檔。
> 本檔為 **debug_program.md** 流程下的程式 / 邏輯漏洞探索決策圖。

**Status**：bug_001 `closed_partial_fix`（2026-05-26 主結案 + 2026-05-27 post-closure sweep 完成）
**bug_002 `pending_fix`**（2026-05-27 method 1 → anti-trade bias 發現；method 2 已提案）
**累積**：15 trial + D1 診斷 + 3-seed 跨 seed + 12 lesson + bug_002 method 1 trial
**結論**：cv2 reward landscape 結構性瓶頸；T06 = bug_001 局部最佳 partial fix

---

## 接手脈絡（2026-05-26）

從 main research（feedback 探索）繼承的硬瓶頸：

- `combined_v2` 在 LD12 probe（500K seed=42）顯示 L-D14：
  WR ≈ 0.85、Trades 18-32、DA h30 ≈ 0.49、R-R Corr h5 ≈ ±0.03、CAGR < 0
- 失敗本質：50× leverage × 高頻 trading_cost > edge per trade
- 對立比較 `risk_adjusted_sortino` 為 L-D13 anti-signal Goodhart（結構性不可救）→ 選擇 debug `combined_v2`
- 鎖定軸（不可探索）：`trade.leverage`（用戶 2026-05-08 指示）

預設 4 條假設 H-B1～H-B4（magnitude / cost-aware / cooldown / shadow FOMO）；
Step 1 trade_log + cache 後處理引出 H-B5（RSI 靜默 → OPEN reward 結構零）。

---

## Decision Graph（unified final）

```
[Step 1 診斷 — trade_log + v2 cache 後處理]                         ✓ Validated 觀察
 │  - v2 cache RSI_20: 86.6% bars ∈ [0.30, 0.70] neutral
 │  - 5h cv2 eval trade_log: cv2_rsi 全 0、OPEN reward 全 0
 │  → 引出 H-B5（RSI 靜默假設）
 │
 ├── T02 RSI widening (0.30/0.70 → 0.40/0.60)                       ✗ Abandoned
 │    │ cv2_rsi 非零 0%→57.1% (機制 OK)；WR 0.85→0.083；OPEN 15 active 100% 負
 │    │ → 推翻 H-B5、引出 H-B6（RSI 是反向 prior）
 │    └─ 教訓 L-CV2-D01
 │
 ├── T03 OPEN ablation (w_open=0.0)                                 ◐ Refine（對照組）
 │    │ WR 0.867 回 baseline；CAGR -0.5；證實 active RSI 是負貢獻
 │    │
 │    └── T04 RSI invert (mean-revert → trend-follow)               ◐ Refine（機制 ✓）
 │         │ OPEN Σreward +0.525（5/5 active 正）；DA 0.615 短暫
 │         │ 但 best-model 是 step 163840 Hold-bias checkpoint
 │         │
 │         ├── B  + calmar_ratio metric                              ✗ Abandoned
 │         │    │ saved best 同 step 163840；ratio metric 共享 0/0 邊界
 │         │    └─ 教訓 L-V01-extended
 │         │
 │         ├── C  + best_model_min_trades=3 gate                     ◐ Refine（gate 機制 ✓）
 │         │    │ gate 濾掉 step 163840；但 standalone eval 仍 bit-identical
 │         │    │
 │         │    ├── D1 standalone vs tfevents 同質性診斷             ✓ Validated 根因
 │         │    │   single_target_env.py mode-branched windowing：
 │         │    │   valid=1/12 sub-segment / eval=全 800K
 │         │    │   → standalone deterministic argmax 收斂 bankruptcy attractor
 │         │    │   教訓 L-CV2-D05；流程約束 D3 寫入 memory
 │         │    │
 │         │    └── T06 + risk_lock_in_bonus=0                       ✓ best config (partial fix)
 │         │         │ tfevents Sortino +40.44 @ 327K；WR 0.646；DA 0.604
 │         │         │ 教訓 L-CV2-D04
 │         │         │
 │         │         ├── T07 + risk_return_scale 0.05→0.02           ✗ Abandoned
 │         │         │    │ DA→0.5、value_loss 0.25→0.39
 │         │         │    └─ 教訓 L-CV2-D06（L14 cross-context）
 │         │         │
 │         │         ├── T08 + min_holding_period=5 cooldown         ✗ Abandoned
 │         │         │    │ explained_variance 0.17→0.008（critic 崩）
 │         │         │    └─ 教訓 L-CV2-D07
 │         │         │
 │         │         ├── T06 × 3M timesteps                          ◐ Refine（DA 新高，CAGR ceiling）
 │         │         │    │ DA h30 best 0.702（跨 trial 新高）；CAGR 18 evals 全 0
 │         │         │    │ Sortino 仍 +40 (327K plateau)；3M 內未超越
 │         │         │    └─ 教訓 L-CV2-D08
 │         │         │
 │         │         ├── seed=123 (T06 ×500K)                        ✗ +40 未重現
 │         │         │    │ Sortino 0；WR 0.800；DA 0.536
 │         │         │
 │         │         ├── seed=0 (T06 ×500K)                          ✗ +40 未重現
 │         │         │    │ Sortino degenerate inf；CAGR -0.30；DA 0.500
 │         │         │    └─ 教訓 L-CV2-D09（+40 是 sub-window 偶然）
 │         │         │
 │         │         │  ── bug_001 主結案 2026-05-26 ──
 │         │         │
 │         │         ├── H-B4: w_hold_flat=0 (post-closure)          ◐ Refine（critic 純度副改善）
 │         │         │    │ explained_variance 0.17→0.36（跨 trial 最高）；CAGR 仍 0
 │         │         │    └─ 教訓 L-CV2-D12
 │         │         │
 │         │         ├── PR=0.5: position_ratio 0.85→0.5             ◐ Refine（DA 新高）
 │         │         │    │ DA h30 0.732（跨 trial 最高）；CAGR 仍 0
 │         │         │
 │         │         ├── ETH lev=50（換 symbol）                      ✗ Abandoned
 │         │         │    │ 新 cache ETHUSDT_1min_v2.npy；WR 0.20 < BTC
 │         │         │    └─ 教訓 L-CV2-D10（ceiling 非 BTC-specific）
 │         │         │
 │         │         └── ETH lev=10（再降 leverage）                  ✗✗ Abandoned
 │         │              │ Trades 104↑；CAGR -1.0（破產）
 │         │              └─ 教訓 L-CV2-D11
 │         │
 │         └── T05 RSI source swap                                  ✗ 未啟動
 │              （T04 機制 ✓ → 條件性 next step 取消）
 │
 └── 原始 H-B1～B6 假設覆蓋狀態：
        H-B1（lock_in_bonus）   ✓ T06 採納
        H-B2（return_scale）    ✗ T07 駁回（L14 cross-context）
        H-B3（cooldown）        ✗ T08 駁回（critic 崩）
        H-B4（shadow_reward）   ◐ post-closure 採納為副改善
        H-B5（RSI 靜默）        ✗ T02 推翻
        H-B6（RSI 反向 prior）  ✓ T04 機制確認
```

說明圖示：
- `✓` Validated — 已驗證並沿用
- `✗` Abandoned — 廢棄；必須附廢棄理由
- `◐` Refine — improvement ≤ 0 但結構性學到，作為對照組保留
- `⌛` Active — 進行中
- `⏸` Pending — 暫緩 / 條件性 next step

---

## 節點詳細記錄

### Step 1 — 觀察驅動診斷

| 欄位 | 值 |
|---|---|
| Status | ✓ Validated 觀察 |
| Parent | — (LD12 probe 結論 L-D14) |
| 觸發 | debug_program.md Step 1：先 trade_log 後處理，不預設假設 |
| 假設 | H-B1～B4（reward magnitude / cost-aware / cooldown / shadow FOMO）任一可能 |
| 決策依據 | 5h cv2 eval trade_log + v2 cache RSI_20 分布交叉觀察 |
| Action | python 後處理：bucket 統計 + RSI 分布 |
| Outcome | RSI 全 0、OPEN reward 全 0；引出比 H-B1～B4 更早的結構問題 |
| 學到 | H-B5（RSI prior 結構性靜默） |
| TSV row | — |
| 報告 | （本文件 §1）|

### bug_001 / T02 — RSI widening

| 欄位 | 值 |
|---|---|
| Status | ✗ Abandoned |
| Parent | Step 1 |
| 觸發 | H-B5：RSI 86.6% 時間靜默 → OPEN bucket 設計失效 |
| 假設 | 放寬閾值至 0.40/0.60（neutral 區降至 ~45%）→ RSI shaping 活化 → OPEN 拿到 prior |
| 決策依據 | RSI_20 cache 分布（mean=0.50, std=0.135）+ neutral 區覆蓋率推算 |
| Action | trial=bug_btcusdt_1min_combined_v2_001，唯一變因 oversold/overbought |
| Outcome | cv2_rsi 非零比 57.1%（機制 OK）；WR 0.85→0.083；OPEN 15 active 訊號 100% 負 |
| **廢棄理由** | 機制成功但方向反向：active RSI 反而加速 WR 崩潰 |
| 學到 | L-CV2-D01 + H-B6（RSI level 是反向 prior） |
| Children | T03 (ablation), T04 (invert), T05 (swap source) |
| TSV row | bug_log.tsv id=001 |
| 報告 | `reports/bug_001.md` |

### bug_001 / T03 — OPEN RSI ablation

| 欄位 | 值 |
|---|---|
| Status | ◐ Refine（對照組採納；非主路徑） |
| Parent | T02 |
| 觸發 | T02 OPEN bucket 全負 → 假設 RSI prior 對 OPEN 有負貢獻 |
| 假設 | 設 `w_open=0.0` 移除 OPEN RSI 影響後，policy 應回到 LD12 baseline 失敗模式（WR 高、CAGR 負） |
| 決策依據 | 對照 T02 的最低成本驗證設計 |
| Action | trial=bug_btcusdt_1min_combined_v2_002，唯一變因 `combined_v2_w_open: 0.6 → 0.0` |
| Outcome | WR 0.867（≈ LD12 0.85 恢復）、Trades 8-12、Sortino best -2.52、CAGR -0.5 |
| 學到 | 確認 H-B6 半邊：active RSI 是負貢獻；但移除不足以救 CAGR |
| Children | T04 |
| TSV row | bug_log.tsv（待更新） |
| 報告 | （本文件 §節點，無獨立 report） |

### bug_001 / T04 — RSI invert (trend-follow)

| 欄位 | 值 |
|---|---|
| Status | ◐ Refine（機制驗證 ✓，但 selection 受 L-V01 困） |
| Parent | T03 |
| 觸發 | T03 確認 active RSI 害死，但移除不夠；H-B6 完整版需測「反向 RSI 是否能救」 |
| 假設 | BTC 1MIN @ 50× 的最優 policy 是 trend-following；反轉 RSI shaping 的 correct 邏輯應提供正向 prior |
| Action | trial=bug_btcusdt_1min_combined_v2_003；程式變更：`combined_v2_rsi_invert` flag（rsi.py + params.py，flag-gated 預設 False） |
| Outcome | OPEN bucket Σreward +0.525（5/5 active 正）✓ 機制確認；tfevents DA h30 best=0.615；但 best-model 被選為 step 163840 Hold-bias checkpoint → standalone eval bit-identical to T02 cluster |
| 學到 | H-B6 機制成立；同時引出 L-V01 selection bias 問題 → 開出 B、C 分支 |
| Children | B (calmar metric)、C (min_trades gate) |
| TSV row | bug_log.tsv id=001 |
| 報告 | `reports/bug_001.md` §7 |

### bug_001 / B — calmar_ratio metric

| 欄位 | 值 |
|---|---|
| Status | ✗ Abandoned |
| Parent | T04 |
| 假設 | sortino_ratio 因 0/0 邊界偏 Hold；改用 calmar_ratio 應避開 |
| Action | trial=bug_btcusdt_1min_combined_v2_004；`--run.metric_for_best_model calmar_ratio` |
| Outcome | saved best 仍 step 163840（CAGR=0 / MDD=0 → Calmar=0），與 Sortino 共享邊界 |
| **廢棄理由** | 所有 ratio 型 metric 共享 0/0 邊界，任何 Hold checkpoint 都贏過 negative trading policy |
| 學到 | L-V01 升級為 L-V01-extended（跨 ratio-metric 通則） |

### bug_001 / C — best_model_min_trades=3 gate

| 欄位 | 值 |
|---|---|
| Status | ◐ Refine（gate 機制 ✓；但浮現更深 bug） |
| Parent | T04 |
| 假設 | 加入「N_trades ≥ K」gate 強制 best-model 必須會交易 |
| Action | trial=bug_btcusdt_1min_combined_v2_005；程式變更：`best_model_min_trades` flag（params.py + callback.py） |
| Outcome | Gate 成功濾掉 step 163840；但 step 327680 (Sortino=-43.5) 與 step 491520 (Sortino=0.000) 兩 saved checkpoints 在 standalone eval 仍 bit-identical |
| 學到 | gate 機制 OK，但暴露更深問題 → 觸發 D1 診斷 |
| Children | D1（同質性根因診斷） |

### bug_001 / D1 — standalone vs tfevents 同質性根因診斷

| 欄位 | 值 |
|---|---|
| Status | ✓ Validated 根因 |
| Parent | C |
| 觸發 | C 三 checkpoint（T04@163840 / C@327680 / C@491520）standalone eval trade 序列 bit-identical |
| 假設 | 同質性源自 eval 流程，非 policy 本身 |
| Action | 程式碼閱讀 `modules/env/single_target_env.py:78-83` |
| Outcome | mode-branched windowing：`mode="valid"` 隨機抽 1/12 sub-segment（暴露差異）；`mode="eval"` fallthrough else 吃全 800K（deterministic argmax 收斂 bankruptcy attractor） |
| 學到 | L-CV2-D05；流程約束 D3 寫入 memory（trial 比較主用 tfevents） |
| Children | T06（移除 L-V01 干擾後測 H-B1） |

### bug_001 / T06 — risk_lock_in_bonus=0（best config）

| 欄位 | 值 |
|---|---|
| Status | ✓ Validated（cv2 局部最佳 partial fix） |
| Parent | C |
| 觸發 | D1 後可信賴 tfevents；測 H-B1（lock_in_bonus 是 scalp 偏置） |
| Action | trial=bug_btcusdt_1min_combined_v2_006；T04 invert + C gate + `risk_lock_in_bonus 0.2 → 0.0` |
| Outcome | tfevents Sortino **+40.44 @ step 327680**（跨 trial 首個正值）；WR best 0.646；DA h30 best 0.604 |
| 學到 | L-CV2-D04（lock_in_bonus 是 scalp 偏置）；H-B1 採納 |
| Children | T07、T08、T06×3M、seed=123、seed=0 |

### bug_001 / T07 — risk_return_scale 0.05→0.02

| 欄位 | 值 |
|---|---|
| Status | ✗ Abandoned |
| Parent | T06 |
| 假設 | 縮小 tanh 飽和區讓大贏家拿更高分（H-B2） |
| Outcome | Sortino +40 → 0；DA 0.604 → 0.500；value_loss 0.25 → 0.39（critic 不穩） |
| **廢棄理由** | 與 longShort L14 一致：偏離 0.05 即訓練停滯 |
| 學到 | L-CV2-D06（L14 cross-context 升格通則） |

### bug_001 / T08 — min_holding_period=5 cooldown

| 欄位 | 值 |
|---|---|
| Status | ✗ Abandoned |
| Parent | T06 |
| 假設 | 強制 5 分鐘 hold 防 scalp（H-B3） |
| Action | 程式變更：`min_holding_period` flag（params.py + action_masks.py Rule D + make_env.py） |
| Outcome | Sortino +40 → 0；**explained_variance 0.17 → 0.008**（critic 崩潰） |
| **廢棄理由** | hard cooldown 期間 value 由 mask 而非 policy 決定，critic 學到 hard-constraint 雜訊 |
| 學到 | L-CV2-D07（action 層 hard cooldown 在 active-trading 下破壞 critic） |

### bug_001 / T06 × 3M

| 欄位 | 值 |
|---|---|
| Status | ◐ Refine（DA 新高，CAGR ceiling 確認） |
| Parent | T06 |
| 觸發 | 短訓 500K 不足以做結構性結論（L-V04）；升 3M 看 H-B1 是否穩 |
| Action | trial=bug_btcusdt_1min_combined_v2_009；T06 配置 + `total_timesteps=3000000` |
| Outcome | 18 eval points；DA h30 best **0.702 @ 2.78M**（跨 trial 新高）；WR 0.85 @ 1.15M；Sortino 仍 +40 @ 327K（3M 內未超越）；CAGR best 18 個 evals 全 0；late-training collapse |
| 學到 | L-CV2-D08（CAGR ceiling 在 3M 仍真實；reward landscape 局部上限）|

### bug_001 / 多 seed [123, 0] 跨 seed 驗證

| 欄位 | 值 |
|---|---|
| Status | ✗ +40 未重現（跨 seed 不穩） |
| Parent | T06 |
| 觸發 | 確認 +40 是否真實 vs sub-window 偶然 |
| Action | sequential 兩 trial（用戶 2026-05-26 約束「不可並行訓練」） |
| Outcome | seed=123：Sortino 0、WR 0.800、DA 0.536；seed=0：Sortino degenerate inf、CAGR -0.30、DA 0.500 |
| 學到 | L-CV2-D09（+40 是 sub-window 隨機性，非結構性能力）；3/3 seed CAGR ≤ 0 |
| 後續 | bug_001 主結案 2026-05-26 |

### Post-closure — H-B4 w_hold_flat=0

| 欄位 | 值 |
|---|---|
| Status | ◐ Refine（critic 純度副改善） |
| Parent | T06 |
| Outcome | explained_variance 0.17 → **0.36**（跨 trial 最高）；Sortino 0；WR 0.750；CAGR 仍 0 |
| 學到 | L-CV2-D12（shadow_reward 是 critic 學習噪音；移除為免費副改善）|
| 升級 | 納入 cv2 best config |

### Post-closure — PR=0.5 position_ratio 0.85→0.5

| 欄位 | 值 |
|---|---|
| Status | ◐ Refine（DA 新高） |
| Parent | T06 |
| Outcome | DA h30 best **0.732**（跨 trial 最高）；WR 0.722；Trades 19；CAGR 仍 0；ep_rew_mean -10.09（最差） |
| 學到 | 小 position 讓方向訊號更清晰，但 edge × cost mismatch position-size-invariant |

### Post-closure — ETH lev=50（換 symbol）

| 欄位 | 值 |
|---|---|
| Status | ✗ Abandoned |
| Parent | T06 |
| Prep | `tools/process2npy.py` 製 `ETHUSDT_1min_v2.npy`（4.04M bars） |
| Outcome | WR 0.20（< BTC 0.65）；Sortino 0；DA 0.500；CAGR 0 |
| **廢棄理由** | cv2 + ETH 50× 完全失效，CAGR ceiling 不是 BTC-specific |
| 學到 | L-CV2-D10（ceiling 是 cv2 architecture-specific）|

### Post-closure — ETH lev=10（再降 leverage）

| 欄位 | 值 |
|---|---|
| Status | ✗✗ Abandoned（破產） |
| Parent | ETH lev=50 |
| 假設 | 低 leverage 應降低 cost-to-edge ratio |
| Outcome | Trades best **104.5**（over-trading）；CAGR **-1.0**（破產）；Sortino -16.5；WR 0.372 |
| **廢棄理由** | 低 leverage + cv2 觸發 over-trading；cost 累計反導破產 |
| 學到 | L-CV2-D11（「低 leverage = 安全」假設在 active-trading reward landscape 下不成立）|

---

## ✗ Abandoned 索引

| Node | 廢棄理由 | 教訓 |
|---|---|---|
| T02 | 機制 OK 但方向反向；active 反向 RSI prior 加速 WR 崩潰 | L-CV2-D01 |
| B (calmar metric) | ratio 型 metric 共享 0/0 邊界，Hold checkpoint 永遠勝出 | L-V01-extended |
| T07 (return_scale 0.02) | DA→0.5、value_loss↑；偏離 0.05 即訓練停滯 | L-CV2-D06（L14 cross-context）|
| T08 (cooldown=5) | explained_variance 0.17→0.008（critic 崩） | L-CV2-D07 |
| seed=123 / seed=0 | Sortino +40 不重現；CAGR 跨 seed 全 ≤ 0 | L-CV2-D09 |
| ETH lev=50 | WR 0.20；CAGR ceiling 不是 BTC-specific | L-CV2-D10 |
| ETH lev=10 | over-trading（104 trades）→ CAGR -1.0 破產 | L-CV2-D11 |
| T05 (RSI swap source) | T04 機制已 ✓，條件性 next step 取消 | — |

---

## Lessons（教訓索引，D01–D12 完整）

| ID | 通則 | 來源 |
|---|---|---|
| **L-CV2-D01** | RSI level shaping 在 BTC 1MIN @ 50× 是**反向 prior**——窄閾值無害但無效，寬閾值 active 後 100% 給政策錯誤方向訊號 | T02 |
| **L-CV2-D02** | combined_v2 + RSI invert 配置下，validate window 上 policy 從 step ~160K 起就收斂為固定 trade 序列，後續 ~330K 訓練步無法改變 validate 行為 | C |
| **L-CV2-D03** | debug 階段用 `--mode evaluate` 跑全 validate 比較 trial 會失真——所有 trial 在 full window 上收斂到同一 trade 序列；後續 trial 比較**主以 tfevents** | C |
| **L-CV2-D04** | `risk_lock_in_bonus=0.2` 確認為 cv2 sub-window 上 scalp 偏置主因——移除後跨 step Sortino 從 ≤0 跳至 +40，WR 從 ~0.52 升至 0.65 | T06 |
| **L-CV2-D05** | standalone `--mode evaluate` 與 training-time eval 用不同 windowing：`single_target_env.py:78-83` mode-branched，valid 抽 1/12 / eval 吃全 800K → deterministic argmax 收斂 bankruptcy attractor | D1 |
| **L-CV2-D06** | `risk_return_scale=0.05` 在 BTC 1MIN 跨多個 reward landscape（longShort baseline、cv2 + invert + lock_in=0）皆驗證唯一甜蜜點；偏離下行即訓練停滯（DA→0.5、value_loss↑）；L14 升格通則 | T07 |
| **L-CV2-D07** | action 層 hard cooldown（min_holding_period ≥ 5）在 cv2 + 50× active-trading 下，破壞 critic（explained_variance 1/20 退步）；forced-hold 期間 value 由 mask 而非 policy 決定 | T08 |
| **L-CV2-D08** | T06 在 3M 規模 H-B1 仍真實改進（DA 0.702 跨 trial 新高），但 **CAGR 18 eval 全 0**；Sortino +40 plateau 在 327K 達成後 3M 內未被超越——reward landscape 局部上限 | T06×3M |
| **L-CV2-D09** | T06 best config 跨 seed [42,123,0]：Sortino +40 是 sub-window 隨機性（1/3 重現）；WR 0.65-0.80 跨 seed 穩定但 ≤ baseline；CAGR < 0 ceiling 跨 seed 確診 | 多 seed |
| **L-CV2-D10** | cv2 CAGR ≤ 0 ceiling 不是 BTC × 50× × seed 特定——穿過 ETH symbol 與 leverage 10/50 仍成立；架構性瓶頸 | ETH 兩 trial |
| **L-CV2-D11** | 低 leverage + cv2 觸發 over-trading（policy 用高頻 trade 換 reward shaping 累積），cost 累計反致破產（CAGR -1.0）；「低 leverage = 安全」假設在 active-trading reward landscape 下不成立 | ETH lev=10 |
| **L-CV2-D12** | `combined_v2_w_hold_flat=0`（shadow_reward 移除）使 explained_variance 0.17→0.36——shadow_reward 是 critic 學習噪音；可作 T06 之上的免費副改善（不影響 CAGR） | H-B4 |

跨 campaign 可重用 lesson 候選（待後續其他 feedback type 驗證）：
- mean-reversion 型 prior（RSI/Stoch level）在高槓桿高頻 crypto 上不可用（D01）
- ratio-type best-model metric 在 CAGR<0 phase 皆系統性偏 Hold checkpoint（L-V01-extended）
- training-time eval 與 standalone eval 須明確區分 windowing 設計（D05）
- 低 leverage 不一定安全（D11，與一般「leverage 是風險源」假設相反）

---

## 既知 Lessons（從 baseline.md / memory 繼承）

- L-D14（combined_v2 = no-signal + cost bleed）— 本次 debug 直接父假設
- L-V01 — `metric_for_best_model=sortino_ratio` Hold-bias；T02 best Sortino=0.000 高度懷疑（雖然 trade_log 顯示 26 trades 非 0-trade hold）
- L01 — bankruptcy_penalty 強度需與 ep_rew_mean 對齊（cv2 yaml: -2，ep_rew_mean 區間 -2 ~ -7，量級接近，目前未觸發）
- L17/L18 — kline shaping 在 BTC 1MIN 無 edge；H-B6 是這條的細化版（不僅是噪音，是反向）
- 用戶鎖定：trade.leverage 不可調

---

## 程式碼變更紀錄（cherry-pick 友好）

| 改動 | 檔案 | 對應 Trial | 是否可逆 |
|---|---|---|---|
| 新增 `combined_v2_rsi_invert: bool` flag | `modules/params.py`（FeedbackConfig） | T04 啟用 | ✓ 預設 False 不影響既有行為 |
| invert 邏輯（4 個 bucket correct 反轉） | `modules/feedback/rsi.py:54-105` | T04 啟用 | ✓ flag-gated |
| `autoresearch/btcusdt_1min_combined_v2/{bug_log.tsv, bug_tree.md, reports/bug_001.md}` | docs | T02–T04 紀錄 | 純報告，無功能影響 |
| `best_model_min_trades` gate（RunConfig + SaveBestModelCallback） | `modules/params.py` + `modules/callback.py` | C 啟用 | ✓ 預設 0 不影響既有行為 |
| `min_holding_period` cooldown（TradeConfig + ActionMasks Rule D + make_env） | `modules/params.py` + `modules/action_masks.py` + `modules/make_env.py` | T08 啟用 | ✓ 預設 0 不影響既有行為 |

無 config（yaml）變更。

---

## bug_002 — OPEN realized-deferred reward 探索（2026-05-27 起）

承 bug_001 closure：cv2 OPEN bucket RSI shaping「方向對但 edge 量級不足」。bug_002 探索結構性重設計——OPEN 訊號改用 realized forward return（lookahead h=30），不再用 RSI level prior。

```
[bug_001 closed_partial_fix]
 │
 └── method 1 (commit 9774722) — two-sided tanh on net_edge          ✗ Abandoned（anti-trade bias）
      │ project_name: btcusdt_1min_cv2_open_realized_h30_ls
      │ 3M timesteps, single_longShort, leverage 50
      │ Outcome:
      │   - cv2_open_delayed_nonzero_mean -0.47 (last) — 嚴重偏負
      │   - eval Sortino best 0.0（vs T06 +40.44 退步）
      │   - eval Total Trades last 5.0（vs T06 8.5）— hold-bias 嫌疑
      │   - critic 未崩（EV +0.18）— 失敗模式只是 anti-trade
      │ 廢棄理由：與 L15（commit 90de4f5 修掉的 entry-fee tanh 尖刺）同構，
      │           只是把懲罰推延到 t+h 步；symmetric tanh + cost gate 結構
      │           性偏負無解
      │ 教訓候選：L-CV2-D13（後加）— deferred reward 若採雙邊 tanh 在
      │           symmetric forward return + cost gate 下必偏負，等同 L15
      │ → 引出 method 2
      │
      └── method 2 (pending) — one-sided positive-only                ⏸ Pending
           Action：新增 flag `combined_v2_open_realized_one_sided=true`
           設計：net_edge<=0 -> 0；>0 -> w_open*tanh(net_edge/scale)
           訓練：500K（依 debug_program.md，3M 過大）
           project_name: bug_btcusdt_1min_combined_v2_002
           預期：cv2_open_delayed_nonzero_mean ≥ 0；Trades ≥ T06
```

> 修正紀錄與最終驗證見 [reports/bug_002.md](reports/bug_002.md)。

---

## ✓ bug_001 Final closure（2026-05-26 主結案 + 2026-05-27 post-closure sweep）

**累積：15 trial + D1 診斷 + 3-seed 跨 seed + 12 lesson**

### Trial 一覽（tfevents primary signal）

| Trial | Parent | Sortino best | WR best | DA h30 best | Trades | CAGR best | EV | Status |
|---|---|---|---|---|---|---|---|---|
| T02 (RSI widening) | Step1 | 0.000 | 0.083 ✗ | — | 24 | -0.5 | — | ✗ |
| T03 (w_open=0) | T02 | -2.52 | 0.867 | — | 8-12 | -0.5 | — | ◐ |
| T04 (RSI invert) | T03 | 0.000 | 0.524 | 0.615 | 7 | 0.000 | — | ◐ |
| B (calmar metric) | T04 | 0.000 | — | — | — | 0.000 | — | ✗ |
| C (min_trades gate) | T04 | -43.5 / 0 | — | 0.615 | 7-12 | 0.000 | — | ◐ |
| **T06 (lock_in=0)** | C | **+40.44** | 0.646 | 0.604 | 8.5 | 0.000 | 0.17 | **✓ best** |
| T07 (scale 0.02) | T06 | 0.000 | 0.494 | 0.500 | 13 | 0.000 | 0.16 | ✗ |
| T08 (cooldown=5) | T06 | 0.000 | 0.592 | 0.538 | 9 | 0.000 | 0.008 | ✗ |
| T06 × 3M | T06 | +40.44 | 0.85 (transient) | **0.702** | 23 | 0.000 | 0.16 | ◐ |
| seed=123 | T06 | 0.000 | 0.800 | 0.536 | 6.5 | 0.000 | — | ✗ |
| seed=0 | T06 | inf (degen) | 0.667 | 0.500 | 11.5 | -0.30 | — | ✗ |
| H-B4 (w_hold_flat=0) | T06 | 0.000 | 0.750 | 0.500 | 6 | 0.000 | **0.36** | ◐ |
| PR=0.5 | T06 | 0.000 | 0.722 | **0.732** | 19 | 0.000 | 0.28 | ◐ |
| ETH lev=50 | T06 | 0.000 | 0.200 | 0.500 | 5 | 0.000 | 0.14 | ✗ |
| ETH lev=10 | ETH50 | -16.5 | 0.372 | 0.496 | 104.5 | **-1.0** | 0.07 | ✗✗ |

### 升級後 cv2 局部最佳 config（T06 + H-B4 副改善）

```bash
--feedback.combined_v2_rsi_invert true     # H-B6 + T04
--feedback.risk_lock_in_bonus 0.0          # H-B1 + T06
--feedback.combined_v2_w_hold_flat 0.0     # H-B4 + L-CV2-D12（critic 純度）
--run.best_model_min_trades 3              # C gate
```

跨 trial 改善訊號（vs LD12 cv2 baseline）：
- WR 0.65-0.80 跨 3 seed 穩定改善
- ep_rew_mean 改善 ~10-30%（500K → 3M）
- DA h30 best 0.732（PR=0.5）/ 0.702（T06×3M）跨 trial 新高
- explained_variance 0.36（H-B4 critic 純度提升）
- 但 **CAGR ≤ 0 ceiling 跨 seed / symbol / leverage 全部穩定**（4 個獨立維度驗證）

### 結構性結論

穿過 4 個獨立維度（reward shaping / risk / symbol / leverage）皆無法破 CAGR ≤ 0 → **cv2 architecture-specific ceiling 確診**。
H-B1 是 cv2 內部最大 partial fix；H-B2/B3 駁回；H-B4/PR/symbol/leverage 副改善或失敗。

### bug_001 status

`pending_fix → closed_partial_fix`（2026-05-27 final）

### 下個研究階段建議（不在 bug_001 範圍）

- cv2 feedback module **結構性重設計**（4-bucket 架構本身是否瓶頸）
- 或回到 `risk_adjusted_sortino` 重新走 L-D13 anti-signal 修正路線（從 reward landscape 而非參數調整切入）

詳見 [reports/bug_001.md](reports/bug_001.md) §21–§23。
