# Closure — btcusdt_1min_ppo_actionadv（2026-07-30）

**Verdict：Phase 0 NoGo。H-D（方向 action advantage）與 H-S（換倉/abstain state 增量）皆不成立；不開 PPO env campaign。**

## Lesson L-AA01 — PPO action-advantage readiness：語義換裝不改根因 A

以 PPO 同語義（target position {-1,0,+1}、inventory 四欄、成本後 A_H(a;p)、LCB＋容量規則）重測 v5 觀測集的可學性，結果與監督鏈同構死亡：

- **G0 zero-fit 過**（oracle 天花板 53 bps/event、冠軍規則 gross +1.29 bps > null p95 0.85）→ 方向對齊統計上真實；但同規則 maker2 已 −0.05 bps。
- **HGB probe 全滅**：D pooled maker2 mean −0.22（med +1.10）、G1a/b/c 全 FAIL；D 四折全在 shift-null p95 內（G5）；D 輸 inventory-only（+3.10）→ G3 FAIL；D+S 折勝 D 僅 2/4、pooled 更差 → G4 FAIL。H=240 續行臂符號混沌。Ridge 更差。
- **關鍵機制**：`inv_entry_dist_bps`（入場以來報酬）已內嵌市場均值回歸資訊，市場特徵在其上加不出增量——「方向 alpha 薄到被 inventory 自帶的 return 特徵覆蓋」。
- **統計層活、經濟層死**再現（同 L-FF01/L-AS01 結構）；oracle-實得 ~50× 落差重演 L-XO01/MCTS-oracle 圖像。缺口在 observation 資訊量（根因 A），不在學習對象或 policy 容量；**改學 action advantage 不是繞過根因 A 的路**。

方法學備忘：
1. exogenous 隨機倉位軌跡使 p⊥r，zero-fit「oracle vs shift-null」恆等無效（freeze 前抓出改 G0a/G0b）；後續 action-value 類 probe 沿用此教訓。
2. v5 cache RSI 以 /100 儲存；任何以 raw 尺度寫的固定規則必先過尺度 assert（本案 smoke 已加錨）。
3. 凍結成本表自檢抓出「反轉=4c」算術錯誤（正確 2c：兩分支終端各付一次出場）；`A_H` 公式 `c·(|a−p|+|a|−|p|)` 為正確 literal。

## 出口

- PPO 不開訓；監督鏈維持 R-CT01 部署首選/R-DC01 備援不變。
- 唯一前進路徑仍為**新模態過 oracle-MI gate**（L-MG01 出口），非學習語義改裝。
- 新鮮尾端（OHLCV raw 2025-05→2026-06-11）不因本案觸發重建；如未來有載體需要真 OOS，另行立案。

## Artefacts

| 檔案 | 內容 |
|---|---|
| [design.md](./design.md) | FROZEN design（含 3 處 freeze 後修正揭露） |
| [report.md](./report.md) | 完整讀數與 gate 判定 |
| [results_zerofit.tsv](./results_zerofit.tsv) | zero-fit audit（G0、oracle、(p,a) 母體） |
| [results_actionadv.tsv](./results_actionadv.tsv) | 168 rows：inner/heldout/shiftnull × 四臂 × H60/H240 |
| [results_events.tsv](./results_events.tsv) | 5,610 executed events 明細 |
| [arms.json](./arms.json) | decorr 後 D=35/S=16/DS=51（+inv 四欄）欄位清單 |
| `tools/feature_diagnostics/actionadv_probe.py` | probe（smoke/audit/probe 三模式） |
