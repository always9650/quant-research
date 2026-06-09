# Closure — btcusdt_1min mcts_v5_bigwindow

> **Status: CLOSED — 結構性 GateFail（2026-06-09）**。Phase 1 廉價 gate 三連測（001/002/003）
> 一致證明：v5 全特徵聯集 + 放大 slide_window + 序列模型，**OHLCV 衍生方向 edge 真實但 ~數 bps，
> 結構性低於 7bps/side 交易成本**。未投入 Phase 2 RL（probe 為 RL skill 上界，必撞同牆）。

## 終態結論

本 campaign 起於使用者假設：前次 mcts_oracle root cause A（observation 缺訊號）是用 **per-bar
邊際 oracle-MI + slide_window=20** 量測，可能低估「序列 + 大窗口 + 全特徵」。用**序列感知聯合方法**
（分類器 = Barber–Agakov MI 變分下界，與 RL actor 同函數類但拿最容易的 dense 監督訊號）重測：

| gate | 方法 | 結論 |
|---|---|---|
| 001 | 固定分割, GBDT+tinyTF, D{30..300} | MI_LB<0 全格；**事後證實固定分割（valid=最遠 2021）過度悲觀** |
| 002 | walk-forward 4fold × {1min,15min,1h} + volume | MI_LB 回 ≈0~+0.03（使用者「固定分割不公平」直覺正確）；**gross Sharpe 全正＝微弱真 edge**；net 深負且 **leverage-invariant** → 牆=edge≪成本 |
| 003 | 信心門檻 τ→0.9, K=6 | 高把握子集 net 趨 0 但**從不穩健 > 0**；峰值信心亦扣不掉成本 → 封死 |

**橫跨 per-bar/序列模型、固定/walk-forward、1min/15min/1h、D=30–300、全 τ confidence：
OHLCV 衍生 edge 結構性 < 成本。**

## 關鍵機制（新增，較 mcts_oracle closure 更精確）

- **net Sharpe leverage-invariant**：`net=exposure·(sign·r−cost·legs)`，exposure 在 Sharpe
  分子分母消去 → 降 leverage 不改 net。**解釋了 mcts_oracle closure 的 spot(lev=1) RL 為何也全損**：
  牆不是 50× leverage，是 per-bar edge（數 bps）≪ per-side 成本（7bps）。
- root cause A（弱 edge）與成本牆**同時 binding**；TF↑ 縮 cost-drag（1min net −85 → 1h −4）但
  edge 同步弱化（MI_LB→0），無 TF 達 net 正。
- 信心門檻：gross 在高 τ 不飆高 → probe 信心無法辨識高-edge bar（沒多少可辨識）。

## 冠軍參數 / 飽和軸

- **無冠軍**（GateFail）。standing baseline 不變。
- 飽和軸（本 campaign 新確認）：**OHLCV 衍生特徵的方向 edge 強度**——v5 已窮盡頻域/小波/
  HLC3/microstructure/volume/MTF 全聯集，仍 < 成本。slide_window 放大（20→60）、序列模型
  （tinyTF）、TF resample（15min/1h）、信心門檻——**四軸皆無法把 edge 拉過成本**。

## 新增 Lesson（baseline.md §C 候選）

- **L-V5G01**：v5 全特徵聯集 + window=60 序列，1min per-bar/序列 MI_LB<0（固定分割）；
  序列 ≤ per-bar，過擬合簽名（train_ce<valid_ce）排除 capacity 不足。
- **L-V5G02**：walk-forward 證固定分割過度悲觀（MI_LB −0.05→≈0）；gross Sharpe 全正＝微弱真
  edge，但 **net leverage-invariant 深負 → 牆=edge≪成本**，非 leverage、非零訊號。
- **L-V5G03**：信心門檻 τ→0.9 無穩健 net-正；峰值信心 edge 仍 < 7bps 成本 → OHLCV 衍生封死。
  `principle: P-RL-03`（交易成本為 binding constraint）+ `P-RL-10`（edge 不足）。

## 可重用資產（flag-gated / 工具）

- `modules/processors/realtime_dataprocessor_v5.py`（processor_version='v5' 全特徵聯集，預設不啟用）。
- `tools/mcts_oracle/sequence_joint_probe.py`（序列聯合預檢：Barber–Agakov MI 下界 + 經濟天花板）。
- `tools/mcts_oracle/sequence_joint_probe_wf.py`（walk-forward × 多 TF）。
- `tools/mcts_oracle/confidence_gate_probe.py`（信心門檻執行探測）。
- **方法論**：任何新特徵/資料，先過此序列聯合 gate（gross/net Sharpe + 信心門檻）證 edge>成本，
  再投 RL。比 mcts_oracle 的 per-feature oracle-MI 更貼近 RL 可達性。

## 下一步 roadmap

唯一有意義方向＝**攻 edge 強度**（非 OHLCV 變體）：Tier 1 新資料模態（order book L2 imbalance/
microprice、on-chain netflow/whale、cross-asset BTC.D/DXY/funding）。量化門檻：把 1h 最佳格
net −1.3 拉正，需 edge 從數 bps → > 7bps/side。先過離線 gate 再投 RL。

相關 mcts_oracle closure（root cause A 原始結論）：`../btcusdt_1min_mcts_oracle/closure.md`。
