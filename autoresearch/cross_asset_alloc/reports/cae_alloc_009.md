# cae_alloc_009 — Stage B1（supervised）：Path B 組合權重 tilt，首個贏 equal-weight 訊號

## 1. 觸發 / 假設

Path A（cae_001-008）硬選股 top-k 四格 2×2 全 NoGo。Path B 改學**連續權重**（保留全池分散），
只在 equal-weight 附近做 risk-aware tilt。設計：`w_i ∝ softmax(z_i/τ)`，z = 候選集內 GBDT 分數 z-score；
**τ=∞ 即 equal-weight**、τ→0 退化成 Path A。掃 τ = 問「從 equal-weight 往模型預測 tilt 有無任何幅度贏？」
walk-forward 主協定（W=48/V=6），工具 `alloc_b1_supervised.py`。

> P-RL-10 / P-METHO-02 對齊：Path B 不靠 selection IC（cae_005 已證 ~0.05），靠「小幅 tilt 不輸 + 弱訊號小贏」。

## 2. 結果（cae_alloc_009_b1_supervised_v3.tsv，W=48）

| τ | OOS Sharpe | Δ vs equal | fold 勝率 |
|---|---|---|---|
| ∞ (=equal) | +0.994 | — | — |
| 3.0（小 tilt） | +1.096 | +0.102 PASS | 69% |
| 1.5（中 tilt） | +1.122 | **+0.128 PASS** | 56% |
| 0.75 | +1.073 | +0.078 PASS | 56% |
| 0.35（≈Path A） | +0.957 | −0.038 FAIL | 50% |

## 3. 判讀

**劑量反應曲線清晰**：小-中度 tilt（τ=1.5-3.0）贏 equal Δ+0.10~0.13（達 noise floor），過度集中
（τ→Path A）就崩。這正是「**保留分散的 risk-aware tilt**」假設的實證：
- Path A 硬選股 = 全押 regime-conditional 訊號 → 訊號翻就崩。
- Path B 軟 tilt = 分散當地板、弱訊號當小加成 → 不賭身家、平均加值。
- 目標 fwd_radj=return/vol 使 tilt 自帶 vol-aware。

## 4. 決策

`Keep`（候選）。首個贏 equal-weight 的訊號，但單窗單 seed + τ-sweep（多重比較）→ 須對抗驗證
（見 cae_010：跨窗 × 跨 seed × fold 勝率 + 延長窗）。
