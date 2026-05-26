# Research Tree — btcusdt_1min_combined_v2 (debug)

> 對照 `autoresearch/btcusdt_1min_combined_v2/research_tree.md`（主 reward-shaping 探索）為兄弟檔。
> 本檔為 **debug_program.md** 流程下的程式 / 邏輯漏洞探索決策圖。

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

## Decision Graph

```
[Step 1 診斷 — trade_log + v2 cache 後處理]                          ✓ Validated 觀察
 │  觸發：debug_program.md Step 1（先看，再假設）
 │  Outcome：
 │    - v2 cache RSI_20 分布：86.6% bars ∈ [0.30, 0.70] neutral
 │    - 5h cv2 eval trade_log：cv2_rsi 全 0、OPEN reward 全 0
 │  → 引出 H-B5（RSI prior 結構性靜默）
 │
 ├── [bug_001 / T02 RSI widening (oversold 0.30→0.40 / overbought 0.70→0.60)]   ✗ Abandoned
 │     │  觸發：H-B5 假設 RSI 靜默 → OPEN reward 結構零 → policy 開倉 zero gradient
 │     │  假設：放寬閾值 → neutral 區 86.6% → ~45% → OPEN bucket 拿到 RSI prior
 │     │  Action：500K seed=42 + cv2.yaml + §A 冠軍 CLI + rsi 0.40/0.60
 │     │  Outcome（best @ 491520, Sortino=0.000，eval validate）：
 │     │    - cv2_rsi 非零比 0% → 57.1%（機制成功）
 │     │    - **WR 0.85 → 0.083（崩潰）**、CAGR -0.5、PV $9787→$1960
 │     │    - **OPEN bucket 15 個 active RSI 訊號 100% 為負**（Σreward = -1.957）
 │     │  廢棄理由：機制驗證 OK，但結果**反向**——RSI shaping active 後 policy 表現更差
 │     │  → 推翻 H-B5、引出 H-B6（RSI level 是反向 prior）
 │     └── 教訓 → L-CV2-D01
 │
 ├── [bug_001 / T03 OPEN ablation (w_open=0.0, RSI threshold 還原 0.30/0.70)]   ◐ 採納（部分驗證 H-B6）
 │     │  觸發：T02 結果指向 RSI shaping 在 OPEN 是反向 prior
 │     │  假設：移除 OPEN 的 RSI prior 影響應回到 LD12 baseline 失敗模式
 │     │  Action：500K seed=42 + cv2.yaml + §A 冠軍 CLI + w_open=0.0
 │     │  Outcome（best @ ?, Sortino best -2.52 / last -7.74，僅 tfevents）：
 │     │    - WR 0.867 ≈ LD12 baseline 0.85（恢復）
 │     │    - Trades 8-12（少於 T02 14-22 且少於 LD12 18-32）
 │     │    - CAGR -0.5（同 T02，仍敗）
 │     │  採納理由：對照 T02 證實「OPEN RSI prior 是負貢獻」；但本身 CAGR 仍 -0.5
 │     │  → 確認 H-B6 半邊：active RSI 害死 policy。剩下半邊：反向 RSI 能不能救？
 │     │  下一節點：T04
 │     │
 │     ├── [T04 RSI invert (mean-revert → trend-follow)]              ⌛ Active
 │     │     │  觸發：H-B6「RSI 在 BTC 1MIN 是反向 prior」→ 直接反轉 correct 邏輯
 │     │     │  假設：trend-follow 才是 BTC 1MIN @ 50× 的正確方向 prior
 │     │     │  Action：500K seed=42 + cv2.yaml + §A 冠軍 CLI + rsi_invert=True
 │     │     │  Outcome：Pending（訓練中）
 │     │     │  期望訊號：
 │     │     │    - OPEN bucket net reward 應為正
 │     │     │    - WR ≥ T03 (0.867) 且 trade quality 改善
 │     │     │    - 若 CAGR 轉正（即使弱） → 升 3M 多 seed
 │     │     │    - 若仍 < 0 但 trade 質量明顯改善 → 提示 H-B6 半邊正確，但 cost edge 仍未補滿
 │     │
 │     └── [T05 RSI source swap — RSI_Momentum_20 / MA-distance]      ⏸ Pending（T04 失敗時備案）
 │            觸發：若 T04 仍敗 → RSI level 本身（不論方向）可能不是有效 prior
 │            假設：改用一階差分動量（RSI_Momentum_20）或 MA 距離作 prior 來源
 │            Action：較大改動，留待 T04 結果決定
 │
 └── ⏸ 既知未探索維度（與 RSI prior 正交，待 H-B6 完整收斂後評估）
        - reward magnitude（risk_return_scale × tanh saturation）
        - lock_in_bonus 對 scalp 偏置（H-B1）
        - cooldown / min-holding-period（H-B3）
        - HOLD_FLAT shadow_reward FOMO（H-B4）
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
| Status | ⌛ Active |
| Parent | T03 |
| 觸發 | T03 確認 active RSI 害死，但移除不夠；H-B6 完整版需測「反向 RSI 是否能救」 |
| 假設 | BTC 1MIN @ 50× 的最優 policy 是 trend-following；反轉 RSI shaping 的 correct 邏輯應提供正向 prior |
| 決策依據 | T02 OPEN 全負 = policy 已自學 trend-follow；shaping 應對齊 policy 方向 |
| Action | trial=bug_btcusdt_1min_combined_v2_003，新增 `combined_v2_rsi_invert` flag（程式變更：rsi.py + params.py） |
| Outcome | Pending（訓練中） |
| 期望訊號 | OPEN net 轉正；WR ≥ T03；CAGR 轉正或顯著改善 |
| Children | T05（若 T04 失敗）或 3M 升驗證（若 T04 成功） |
| TSV row | bug_log.tsv（待更新） |
| 報告 | 待 Step 4 完成 |

### bug_001 / T05 — RSI source swap（pending）

| 欄位 | 值 |
|---|---|
| Status | ⏸ Pending（條件性 next step，僅在 T04 失敗時啟動） |
| Parent | T04 |
| 觸發 | （條件）若 T04 trend-follow 反向後仍 CAGR < 0 → RSI level（不論方向）非有效 prior |
| 假設 | 改用 RSI_Momentum_20（一階差分）或 MA 距離取代 RSI level |
| 決策依據 | 待 T04 outcome |
| Action | （未啟動） |
| Outcome | — |

---

## ✗ Abandoned 索引

| Node | 廢棄理由 | 教訓 |
|---|---|---|
| T02 | 機制 OK 但方向反向；active 反向 RSI prior 加速 WR 崩潰 | L-CV2-D01 |

---

## Lessons（教訓索引）

| ID | 通則 | 來源 |
|---|---|---|
| **L-CV2-D01** | RSI level shaping 在 BTC 1MIN @ 50× 是**反向 prior**——窄閾值無害但無效，寬閾值 active 後 100% 給政策錯誤方向訊號（OPEN bucket Σreward 全負）。同時推翻「RSI 靜默→沒 prior」與「RSI prior 是 noise」兩個簡單解釋。修正方向：反轉邏輯（T04）或換源（T05） | bug_001 T02 |

跨 campaign 可重用的 lesson 候選（待 T04/T05 結果確認）：
- mean-reversion 型 prior（RSI/Stoch level）在高槓桿高頻 crypto 上不可用
- 「OPEN bucket 設計成靠 RSI 提供方向 prior」這個設計假設本身對 BTC 1MIN 失效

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
| `bugresearch/btcusdt_1min_combined_v2/{bug_log.tsv, bug_tree.md, reports/bug_001.md}` | docs | T02–T04 紀錄 | 純報告，無功能影響 |
| `best_model_min_trades` gate（RunConfig + SaveBestModelCallback） | `modules/params.py` + `modules/callback.py` | C 啟用 | ✓ 預設 0 不影響既有行為 |
| `min_holding_period` cooldown（TradeConfig + ActionMasks Rule D + make_env） | `modules/params.py` + `modules/action_masks.py` + `modules/make_env.py` | T08 啟用 | ✓ 預設 0 不影響既有行為 |

無 config（yaml）變更。

---

## ✓ bug_001 Final closure（2026-05-26）

完整 11 trial + D1 + 3-seed 鏈：

```
LD12 cv2 baseline (parent)
 → T02 RSI widening                              ✗ active 反向 prior
 → T03 w_open=0 ablation                         ◐ 對照組，回 baseline
 → T04 rsi_invert=True                           ◐ 機制確認 (OPEN +0.525) 但 L-V01 selection 受困
   → B  + calmar_ratio metric                    ✗ ratio metric 共享邊界
   → C  + min_trades=3 gate                      ◐ gate 機制 ✓ 但 standalone-eval 同質性 bug 浮現
   → D1 standalone vs tfevents 同質性診斷        ✓ root cause = single_target_env.py mode-branched windowing
   → T06 + lock_in_bonus=0                       ✓ tfevents 突破 Sortino +40，best config
     → T07 + risk_return_scale 0.02              ✗ L14 cross-context（DA→0.5、value_loss↑）
     → T08 + min_holding_period=5                ✗ critic 崩潰（explained_variance 0.17→0.008）
     → T06 × 3M                                  ◐ DA 0.702 新高，但 CAGR 仍 ≤ 0；ceiling 確認
       → seed=123                                ✗ Sortino +40 未重現
       → seed=0                                  ✗ Sortino degenerate inf；CAGR best −0.30
```

**T06 = cv2 局部最佳（partial fix）**：
- WR 0.65-0.80 跨 3 seed 穩定改善
- ep_rew_mean 改善 ~10-30%（500K → 3M）
- 但 **CAGR < 0 ceiling 跨 seed 穩定，未破**

Lesson 累積 9 條：**L-CV2-D01**（RSI 反向 prior）、**D02**（validate 同質性）、**D03**（trial 比較用 tfevents）、**D04**（lock_in_bonus scalp 偏置）、**D05**（standalone eval mode-branched windowing）、**D06**（L14 cross-context）、**D07**（hard cooldown 破壞 critic）、**D08**（3M CAGR ceiling）、**D09**（多 seed Sortino +40 是 sub-window 隨機性）。

bug_001 status：**`pending_fix → closed_partial_fix`**

詳見 [reports/bug_001.md](reports/bug_001.md) §21。

### 後續研究維度（不在 bug_001 範圍）

- H-B4 shadow_reward 移除（唯一未測原始假設）
- cv2 feedback module 結構性重設計
- `trade.position_ratio` 降低風險（leverage 不可動，從 position 切入）
- 換 symbol / 更低 leverage 跨 dataset 對照
