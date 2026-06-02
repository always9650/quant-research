# Path B — Higher-TF Sampling RL Campaign (B1)：全 TF NoGo

_Generated: 2026-06-02 (worktree `worktree/b1-6h-campaign`)_

> phase3_decision.md §6 選 Path B（高 TF 取樣）為主投，OQ-29（oracle_mi_cross_tf.md）量化
> 跨 TF oracle MI 後建議 6H 起步。本報告為 B1 短訓（3-seed × 500K）的實證結果：
> **6H / 12H / 1D 全部 always-hold collapse，Path B NoGo。**

## §0 TL;DR

| TF | n_train bars | oracle MI (OQ-29) | 3-seed 短訓 eval | 訓練期 ep reward (中位/最大) | 判定 |
|----|---:|---:|---|---:|---|
| 6H | ~7.9k | 0.039 | **全 9 eval 點 Trades=0** | −13.6 / +1297 | NoGo |
| 12H | ~3.9k | 0.055 (過 Go) | **全 9 eval 點 Trades=0** | −13.8 / +627 | NoGo |
| 1D | ~1.9k | 0.059 (過 Go) | **全 eval 點 Trades=0** | −14.2 / +292 | NoGo |

**跨整個 Path B sweep（6h+12h+1d × 3 seed × 3 eval/run）：零個 eval 點出現交易**。
所有 best-model 選到 0-trade hold 模型（Sortino 0 > 負值，L-V01 Hold-bias）。

## §1 設定

- 資料：1MIN raw resample → TF；V4 processor cache（`BTCUSDT_{tf}_v4.npy`，TF-適配 lookback）。
- 配置：繼承 baseline.md §A V2 線冠軍 PPO/Network（lr 3e-4 / clip 0.10 / vf 0.3 / gae 0.95 /
  ent 0.05 / batch 2048 / n_steps 16384 / dim_ff 256 / dropout 0.2）；
  feedback=risk_adjusted_sortino；**leverage 50（紅線不可調）**；
  6H bar 不對齊 8h 結算 → `settlement_times: []`（swing，無 Rule A/C 強制平倉）。
- 短訓 500K × seed {42,123,0}；`enable_earlystop=false`，eval deterministic。
- 工程：`kline_freq` 新增 `6HOUR`/`12HOUR`；`configs/btcusdt_{6hour,12hour,1day}.yaml`。

## §2 觀察：訓練會交易但虧損，eval 卻 always-hold

| 證據 | 數值 | 解讀 |
|---|---|---|
| 訓練期 ep reward（monitor.csv, seed42）| 6H 中位 −13.6（min −30, max +1297）；12H −13.8；1D −14.2 | **隨機策略會交易，但 EV 為負**（中位虧損；偶有趨勢 lucky 大賺）|
| deterministic eval Total Trades | 全 TF / 全 seed / 全 eval 點 = **0** | **argmax 策略恆 hold**——交易 EV < hold EV(=0) |
| best-model Sortino | 0.000（Best 從 −inf → 0.000）| 0-trade hold 模型機械擊敗任何負 Sortino 交易模型（L-V01）|

→ 這不是 6H pipeline bug（訓練確實交易），而是 **L-D12 / L-MO11 的負 EV always-hold attractor 在高 TF 完整重演**。

## §3 根因：清算尾部是 leverage 驅動，非 TF 驅動（修正 phase3 §6 假設）

phase3 §6 假設「高 TF 取樣同時繞過低 MI 與 50× 清算尾部（日線波動結構不同、單 bar 不易瞬間清算）」。
**本實驗證偽其中清算尾部部分**：

> leverage 50 → 倉位在單 bar 反向 **~2%** 即被清算（exposure 50 × 0.85 ≈ 42.5×；1/42.5 ≈ 2.35%）。
> BTC 在 **6H / 12H / 1D 任一 TF**，單 bar 振幅 > 2% 都是家常便飯（日線常 ±5~10%）。
> 故 50× 下「持有過 bar」在所有 TF 皆帶巨大清算尾部 → **directional 交易結構性負 EV，與 TF 無關**。

OQ-29 的 MI 隨 TF 上升（0.039→0.055→0.059）是**特徵層真實的**，但這個 edge 量級（|IC|~0.1、MI~0.05）
遠不足以對抗 50× 的清算尾部。**phase3 §4 的根因「弱 edge × 清算尾部 = 負 EV」是 TF 不變量**；
唯一能移除清算尾部的是 position sizing（leverage），而 leverage 是紅線。

## §4 對 phase3 §8 Kill-Criteria 的對應

| phase3 §8 條件 | 實測 | 結論 |
|---|---|---|
| B1 (各 TF) 短訓 always-hold / 無正向訊號 | 6h+12h+1d 全 always-hold | **B 路徑 NoGo** |
| 全局：A、B 皆 NoGo | A（reward 重構）phase3 已降級為廉價證偽未啟動；B 全 TF NoGo | **趨向全局結構性結案** |

> **B1 未投 3M 全訓**：短訓階段已 deterministic always-hold 且 3 seed 一致，3M 只會強化 hold-attractor
> （對照 L-MO11 Phase 2 在 3M 亦崩潰 always-hold）。依嚴格 STOP gate 不浪費算力投 3M。

## §5 結論與下一步

**Path B（高 TF 取樣）NoGo**：6H/12H/1D 在 leverage-50 下全部 always-hold collapse。
合併既有結論：
- 1MIN（L-MO11）：aux head + V3+MTF，3M always-hold collapse。
- 高 TF（本報告）：6h/12h/1d，500K always-hold collapse。
- 共同根因：**leverage-50 清算尾部 × 弱方向 edge = 負 EV**，TF 不變、reward 不變（L-NC09）、
  feature/MI 不變（L-MO01/04/12）皆無法移除。**唯一未動的槓桿是 position sizing（leverage 紅線）**。

→ **mcts_oracle 子專案逼近完整負結果**：「oracle 上限存在（Sharpe 16–24）但 RL 在 leverage-50 約束下
跨 1MIN/6H/12H/1D、跨 reward 軸、跨 feature 版本皆不可達」。

**建議下一步（需用戶定奪，皆涉及鬆動既有紅線或換標的）**：
1. **解除 leverage 紅線**（phase3 §4 指明唯一能移除清算尾部者）：若允許 leverage ∈ {1,2,5}，
   負 EV 賽局可能翻正——這是所有證據共同指向、卻被紅線封死的方向。
2. **換標的**（phase3 §8）：低波動標的（指數型）在 50× 下清算尾部較小。
3. **接受負結果結案**：輸出「RL-on-leveraged-BTC 結構不可達」完整報告。

## §6 新增 Lesson 建議

> **L-MO14（建議）**：Path B（高 TF 取樣）B1 短訓 3-seed × 500K 在 **6H / 12H / 1D 全部 always-hold
> collapse**（全 TF/seed/eval 點 deterministic Trades=0；best-model 選 0-trade hold，L-V01）。訓練期
> ep reward 中位數各 TF ≈ −14（負 EV，會交易但虧損）。**證偽 phase3 §6「高 TF 繞過 50× 清算尾部」**：
> 清算尾部是 **leverage 驅動（50× → 單 bar ~2% 逆行即清算）非 TF 驅動**，BTC 各 TF 單 bar 振幅均
> 常 > 2%。OQ-29 的 MI 隨 TF 上升（0.039→0.059）為特徵層真實，但量級遠不足對抗清算尾部。
> **與 L-MO11 合流**：1MIN aux head 與高 TF 皆 always-hold，共同根因 = leverage-50 × 弱 edge = 負 EV，
> TF/reward/feature 三軸皆已窮盡。**唯一未動槓桿 = position sizing（leverage 紅線）**。Path B NoGo →
> 對應 phase3 §8 全局 kill。工程：新增 6HOUR/12HOUR kline_freq + 對應 V4 cache + configs。 | mcts_oracle Path B / B1 |
