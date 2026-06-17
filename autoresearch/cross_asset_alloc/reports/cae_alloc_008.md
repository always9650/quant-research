# cae_alloc_008 — Path A 強制重做：sup∥RL × single/walk-forward 2×2 完整矩陣

## 1. 觸發

用戶指示**強制重做 Path A**。重做策略：不重跑同碼，而是 ① 以 walk-forward 為主協定（cae_006/007 的方法學）
重評，② 補齊唯一缺口 **RL proxy 在 walk-forward 下**（cae_004 只跑單切割），③ 整合四格成單一 Path A 結論。
工具 `alloc_a1_rl_wf.py`（W=48 長窗、V=6、seeds=3 full-feedback policy gradient，與 cae_007 同 gate 骨架）。

## 2. RL proxy walk-forward 新結果（cae_alloc_008_rl_wf_v3.tsv）

| W | k | RL OOS Sharpe | equal | 判定 | fold 勝率 |
|---|---|---|---|---|---|
| 48 | 1 | +0.794 ± 0.103 | +0.994 | **FAIL** | 44% |
| 48 | 3 | +0.958 ± 0.087 | +0.994 | **FAIL** | 40% |
| 48 | 5 | +1.014 ± 0.028 | +0.994 | PASS | 52% |

k=5 僅勝 +0.020（遠低於 noise floor 0.10）、fold 勝率 52%（擲硬幣）→ 與 supervised-WF 同一脆弱模式。

## 3. Path A 完整 2×2 矩陣

| 學習器＼協定 | single-split（cae_001/002/004） | walk-forward W48 主協定（cae_006/007/008） |
|---|---|---|
| **supervised** | best k 僅追平 equal（A .529 vs .497；B 1.004 vs 1.000）；valid IC −0.001/+0.088 | gate PASS/FAIL 隨 W,k 翻；best W48k5 +0.24 但多重比較不顯著；median IC +0.05、IQR 跨 0 |
| **RL proxy** | best k ≤ equal（A .484 vs .497；B .723 vs 1.0）；seed var 大 | k1/k3 FAIL、k5 +0.020（<<noise）；fold 勝率 52% |

## 4. 判讀

**四格全部一致：模型選股（不論 supervised/RL、不論 single-split/walk-forward）皆未 robust 贏 equal-weight。**
- 任何「PASS」都是 marginal（<noise floor）或 config-cherry-picked（換 k 即翻 FAIL）或多重比較不顯著。
- fold 勝率系統性近 50%（40-56%）= 無 per-period 一致優勢。
- 根因（cae_005/006）：selection 訊號 regime-conditional、valid IC 天花板 ~0.05、池內僅 1 個熊市 cycle
  無法訓練穩定條件化 → model-and-paradigm-agnostic，重做不改。

## 5. 決策

`GateFail`（強制重做確證）。**Path A NoGo 經四格 2×2 矩陣完整確證**——重做以更嚴謹的 walk-forward 主協定
重評、補齊 RL-WF 缺口，結論與原單切割完全一致。Path A（k=1 單倉輪動，模型決定配置=選股）在 selection
維度確定無法贏 equal-weight。

下一步：Path B（組合權重，不靠 selection IC）或收 campaign。
