# Phase 3 方向決策 — Reward/EV 重構 vs 結構性 Pivot

> 觸發：Phase 2 aux head 結案 NoGo（L-MO11，always-hold collapse）。
> 產出時間: 2026-06-01。
> 目的：在投入下一個 campaign 前，釐清「reward/EV 重構」是否仍有未窮盡的 DOF，
> 或證據已指向結構性 pivot（取樣頻率）。本文為正式 pivot 依據，不啟動訓練。
> 必讀前置：baseline.md L-NC09 / L-MO01 / L-MO05-rev / L-MO07 / L-MO11、
> memory: feedback_p0v2_lessons / project_mcts_oracle_phase2_closure。

## §0 TL;DR

| 命題 | 結論 | 依據 |
|---|---|---|
| reward shaping 還有空間？ | **大部分窮盡**，僅 2 個 lever 未測 | L-NC09 + params 盤點 |
| Phase 3 V* potential shaping 能解 EV？ | **理論排除**（保證不改最優策略）| Ng et al. 1999 |
| 根因 | leverage-50 清算尾部 × 弱方向 edge（MI 0.013）；**兩條失敗模式同源** | L-MO01 + L-MO11 |
| 證據傾向 | **結構性 pivot（高 TF 取樣）EV 可能更高**；reward 重構為高風險 bounded 嘗試 | L-MO05-rev/07 |

---

## §1 Phase 2 結論與兩條失敗模式

| reward | 行為 | 終態 |
|---|---|---|
| `raw_pnl`（Phase 2，無 shaping）| 長訓最優解 = **不交易** | always-hold collapse（CAGR 0、Trades 0）|
| `cv2/sortino`（nocost，5 軸掃描）| **會交易** | break-even ceiling（CAGR ≈ **-0.5**）|

兩者同源：**leverage-50 清算尾部把「弱方向 edge」放大成負 EV**。
- raw_pnl 無方向誘因 → 不交易（hold reward 0 > 負 EV 交易）。
- cv2/sortino 有 RSI 方向 shaping → 交易，但弱 edge + 清算尾部 → 卡 -0.5。

---

## §2 硬約束一：Reward Shaping 已大部分窮盡（L-NC09）

nocost campaign 結論（STOP，2026-05-28）：

> cv2/sortino + BTC 1MIN 50× 的 **CAGR ≤ 0 ceiling**，跨
> **5 reward 軸 × 2 seed (42/123) × 2 訓練長度 (500K/3M) × cost {0, 0.0005}** 全部成立。

已測軸：`lock_in_bonus`、`hold_decay`、`risk_drawdown_weight`(metric)、`enable_risk_reward_only_on_close`、`trading_cost`。

### 未測的窄帶（params 盤點後，僅此 2 個會改變最優策略且 nocost 未碰）

| Lever | 現狀 | 機制 | 已知風險 |
|---|---|---|---|
| **L1: step_pv_loss_penalty** | `drawdown_penalty_weight` 在 params.py 有定義但**完全未接線**（dead param）| 每步 `-λ·(peak−PV)/peak` 逐步懲罰失血（≠ nocost 測的 metric 層 drawdown_weight）| p0v2 預測有效但未驗；可能逼出 always-hold（過度風險規避）|
| **L2: oracle direction-accuracy reward** | 不存在，需建（用 Phase 1 parquet `best_target`）| action 方向 vs oracle 對齊 ±r；**改變最優策略**為「貼 oracle 方向」| **方向對齊 ≠ 獲利**（Phase 2 已證 Win Rate↑ 但 PnL 解耦；清算尾部仍在 ACTUAL PnL）|

> 註：L2 ⊄ potential shaping（它改 reward 的 argmax），故不受 §3 定理限制。

---

## §3 硬約束二：Potential-based Shaping 理論排除 Phase 3 V*

design.md 原訂 Phase 3 = potential-based V* shaping `F(s,s') = γV*(s') − V*(s)`。

**Ng, Harada, Russell (1999)**：potential-based reward shaping **保證最優策略不變**，
僅改變收斂速度。

→ 若 `raw_pnl` 下最優策略是 always-hold，加 V* potential shaping 收斂到**同一個** always-hold。
**Phase 3 對 EV 問題理論上無效**，不應為此投 campaign（可作為「加速 L2 收斂」的輔助，但非 EV 解）。

---

## §4 根因解剖：為何 reward 動不了

```
弱方向 edge (MI 0.013, L-MO01)  ──┐
                                  ├──► 負 EV ──► [不交易] or [交易爆倉]
leverage-50 清算尾部 (紅線不可調) ──┘
```

- **任何 reward 無法從 ACTUAL PnL 移除清算尾部**——只有 position sizing 能，而 leverage 是紅線。
- reward 只能移動政策在 `[always-hold ↔ 交易爆倉]` 光譜上的位置，**無法從弱 edge + 肥尾製造正 EV**。
- L1（控尾部）+ L2（給方向誘因）同開是 reward 路徑的**理論上限嘗試**；若仍卡 -0.5，證明 reward 維度真正窮盡。

---

## §5 路徑 A：Reward/EV 重構（bounded，含 kill-criterion）

| 階段 | 工程 | 訓練 | Go/NoGo |
|---|---|---|---|
| A0 build | 接線 `drawdown_penalty_weight`（L1）+ 新 `DirAccuracyFeedback`（L2，讀 oracle parquet）；全 flag-gated | — | 單元測試：reward 分量正確、無 leakage（oracle 只進 reward 不進 obs）|
| A1 probe | L1+L2 同開 | **500K**（cv2 baseline 對照）| **CAGR 突破 -0.5 或 Win Rate 穩 >0.55** → 續；否則 **STOP**（reward 維度確認窮盡，併入 L-NC09）|
| A2 sweep | L1 λ × L2 權重 小網格 | 500K×N sequential | 找甜蜜點 |
| A3 confirm | 甜蜜點 | 3M | CAGR>0 + Sharpe≥1 → PASS |

**風險**：A1 高機率重演 L-NC09（-0.5 ceiling）。**A1 的 STOP gate 是防止再燒一個窮盡 campaign 的關鍵**。
**紅線**：oracle direction label 只進 reward 答案端，不進 obs（同 Phase 2 紅線 #1）。

---

## §6 路徑 B：結構性 Pivot — 高 TF 取樣

累積證據指向取樣頻率而非 reward：

| 證據 | 內容 |
|---|---|
| L-MO05-rev | 1D IC 0.234 = 1MIN 0.058 的 **4×**（單調上升，非 U 形）|
| L-MO07 | 1D oracle DP + V3 features MI 0.047（**3.45× vs 1MIN 0.0135**）；1D oracle FLAT 比例 52%→3% |
| 機制 | 1D 取樣同時繞過 **低 MI** 與 **50× 清算尾部**（日線波動結構不同、單 bar 不易瞬間清算）|

| 階段 | 內容 | 風險/Go |
|---|---|---|
| B0 | 生成 1D（或 4H）oracle + v3 cache；對齊 databackground split | n_train 1D 僅 ~1,100（4H ~6,600）|
| B1 | 1D/4H RL campaign（繼承 §A 冠軍 PPO/Network）| **n_train 過小 → 收斂/過擬合風險**；4H 為折衷（更多樣本、仍 > 1MIN MI）|
| B2 | 對比 1MIN baseline | CAGR>0 + Sharpe≥1 valid → 結構性突破確認 |

**風險**：1D 樣本量小，RL 易過擬合；4H 是樣本量 vs MI 的折衷點，**建議 B 從 4H 起步**。

---

## §7 決策矩陣與建議

| 維度 | 路徑 A（reward 重構）| 路徑 B（高 TF pivot）|
|---|---|---|
| 觸及根因？ | 部分（控尾部，但不移除清算）| ✅ 直接（換取樣率繞兩個根因）|
| 重演 L-NC09 風險 | **高** | 低（新維度）|
| 工程量 | 中（2 lever build）| 中高（新 oracle + cache + split）|
| 樣本風險 | 無（1MIN 樣本充足）| **高**（1D n=1100）|
| 預期 EV | 低（reward 窄帶）| 中（4× MI，但樣本受限）|

**建議**：
1. **路徑 B（4H 起步）為主投**——證據最支持，繞過兩個不可動根因。
2. **路徑 A 降級為「廉價證偽」**——只跑 A0+A1（probe），用嚴格 STOP gate 一次確認 reward 維度是否真窮盡；**不投 A2/A3 除非 A1 明確突破 -0.5**。
3. **不投 Phase 3 V* potential shaping**（§3 理論排除）。

---

## §8 Kill-Criteria 總表

| 路徑 | Kill 條件 | 後果 |
|---|---|---|
| A1 probe | 500K 後 CAGR 未破 -0.5 且 Win Rate 未穩 >0.55 | STOP reward 路徑，寫入 L-NC09 延伸；全力轉 B |
| B1 (4H) | 3M 後 CAGR ≤ 0 且過擬合（train>>valid）| 評估 1D 或宣告 BTC 結構性不可達，pivot 標的（ETH / 其他資產）|
| 全局 | A、B 皆 NoGo | BTC 1MIN/4H/1D 結構性結案；mcts_oracle 子專案輸出「oracle 上限存在但 RL 不可達」的完整負結果 |

---

## §9 Open Questions

| ID | 問題 |
|---|---|
| OQ-29 | 4H 取樣的 oracle MI 是否介於 1MIN(0.013) 與 1D(0.047) 之間？值得先算（廉價，純離線）再決 B 的 TF |
| OQ-30 | L2 direction-accuracy reward 若 Win Rate 推到 0.6+ 但 CAGR 仍負，是否證明「方向可學但清算尾部不可逃」= leverage 紅線才是終極瓶頸？ |
| OQ-31 | 若 B 的瓶頸是樣本量，多標的（BTC+ETH+...）1D 合併訓練能否補樣本？（design.md OQ-02 的延伸）|
