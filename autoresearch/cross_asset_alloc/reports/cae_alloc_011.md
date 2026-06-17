# cae_alloc_011 — Stage B1（RL 臂）：Path B 組合權重 policy gradient

## 1. 觸發 / 假設

補齊 B1 sup∥RL 對照。RL 臂 = full-feedback policy gradient（cae_004/008 同學習器）輸出**直接當權重**
（z-score→softmax(z/τ)，與 cae_009 部署管線完全相同，僅 score 來源 GBDT→policy net）。walk-forward W∈{48,60}。
工具 `alloc_b1_rl.py`。

> 設計洞察：policy gradient 目標 J=Σπ_i r_i **本即加權組合期望報酬**，Path A argmax 硬選、Path B 直接當權重。

## 2. 結果（cae_alloc_011_b1_rl_v3.tsv，3 seeds）

| W | τ | RL Δ vs equal | 判定 | supervised Δ（cae_010） |
|---|---|---|---|---|
| 48 | 3.0 | +0.021 ± 0.026 | weak+ | +0.102 |
| 48 | 1.5 | +0.027 ± 0.053 | weak+ | +0.128 |
| 48 | 0.75 | −0.028 ± 0.084 | NoGo | +0.078 |
| 60 | 3.0 | **−0.030** ± 0.035 | NoGo | +0.137 |
| 60 | 1.5 | **−0.062** ± 0.082 | NoGo | +0.231 |
| 60 | 0.75 | −0.140 ± 0.166 | NoGo | +0.270 |

## 3. 判讀

1. **RL ≤ supervised（全面）。** W=48 RL 僅 Δ+0.02~0.03（vs supervised +0.10~0.13）；W=60（supervised 最強處
   +0.23）RL **反而轉負**（−0.06）。RL 完全沒有複現 supervised 的 tilt edge。
2. **Path B 的 edge 在 GBDT predict→tilt，不在 policy gradient。** 機制：GBDT regression 直接最佳化 per-asset
   fwd_radj 點預測 → tilt 用到較銳利、校準的分數；policy gradient 最佳化 softmax 加權和 + entropy 正則 →
   per-asset 分數較鈍/平 → tilt 較弱。直接優化組合 reward 反而打不過「先預測再啟發式 tilt」。
3. **saga 一致**：第 N 次確證「RL/ML 不勝較簡單的 supervised/rule」（[[project-cross-asset-equity-closure]] G2、
   Path A cae_004/008）。sup∥RL 對照於 Path B 同樣收斂此結論。

## 4. 決策

`GateFail`（RL 臂）。但**不影響 Path B supervised 正向結果**——edge 是 supervised-specific，RL 臂完成
sup∥RL 對照並再證 RL 無增量。

**誠實 caveat**：RL 直接優化組合 reward 卻打不過 supervised tilt，輕微提示 supervised edge 可能部分脆弱
（若 edge 極穩，直接優化應也找得到）。但 supervised 已過多檢（cae_010：4/4 窗正、fold 勝率 64-73%、
per-fold 中位 Δ 正）→ 更可能是「RL 在少 group/policy-gradient 變異下為較差優化器」。**frozen test 為最終仲裁。**

## 5. 下一步

B1 sup∥RL 完成（supervised Keep、RL GateFail）。建議進 **frozen test**：以 supervised Path B 贏家
（長窗 τ=1.5）在 test split 只評一次加冕。
