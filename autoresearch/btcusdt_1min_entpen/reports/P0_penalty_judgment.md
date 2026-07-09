# P0 判定：bankruptcy_penalty −10 → −2.5（interim record，結案報告將彙整）

> 日期：2026-07-09。判準與決策樹見 [`../design.md`](../design.md)（訓練前凍結）。
> 對照 baseline = `runs/btcusdt_1min_v3_ablation_B_s{42,123}`（penalty −10，同觀測 stable-47、
> 同冠軍參數）。eval 節奏不同（本輪 81,920 steps/eval ×3 episodes vs baseline 163,840 ×1），
> 一律 **steps 對齊**比較。

## 結果總表

| run | penalty | 崩潰時點（首個 Trades=0 到底） | 最後交易 eval | 交易期經濟 | 活訊號 |
|-----|---------|------|------|------|------|
| ablation_B_s42 | −10 | 819,200 | 655,360 | Sortino 全負、CAGR −1.0 | 無 |
| ablation_B_s123 | −10 | 819,200 | 655,360 | 同上 | 無 |
| P0_s42 | −2.5 | **1,474,560** | 1,392,640 | Sortino 全負、CAGR ~−1.0 | 無 |
| P0_s123 | −2.5 | **1,310,720** | 1,228,800（0.67 筆；實質 1,146,880） | 同上 | 無 |

- P0_s42 於 ~1.57M steps 因機器重啟截斷（19/24 evals）。截斷前已連續 2 eval 進入
  always-hold 吸收態（歷史 0 恢復前科）→ 接受截斷，崩潰時點讀出不受影響。
- P0_s42 出現 baseline 未見的**交易回彈**：983K 縮至 4.7 筆後回升 8→17→20→28 撐到 1.39M。
- entropy 軌跡（`train/entropy_loss` 還原）：P0 兩 runs 衰減時間常數明顯拉長
  （s123：0.35@410K → 0.17@590K → 0.046@786K → 0.018@983K → ~0@1.2M；
  baseline 393K 已 ~0.1–0.18、819–983K 歸零）。entropy 歸零時點仍與崩潰時點重合。

## 判定（依凍結判準）

1. **崩潰時點系統性位移成立**：新帶 1.31M–1.47M vs baseline 帶 819K（B 臂兩 seeds 零變異；
   含 A/C 臂全變異亦僅 819–983K），兩帶零重疊 → 超越 seed 內變異 → **有質變**。
2. **經濟無質變**：交易期 Sortino 全負、CAGR 幾乎全 −1.0；活訊號（連續 ≥2 eval
   Trades>0 ∧ Sortino>0）零觸發——連單一 eval 都未出現。
3. **協定行動**：P1/P2 沿用 penalty=−2.5。

## 機制註記（供 P1 判讀）

terminal penalty −10→−2.5 **不動 ent_coef** 就把 entropy 衰減時間常數拉長 ~1.6–1.8×、
崩潰延後 ~1.6–1.8×：entropy 時鐘的驅動項是 advantage 幅度，不是 ent_coef 單獨決定。
此為 P1「entropy 是時鐘不是門」假說的獨立佐證先驗——若 P1 ent_coef 0.15/0.30 同樣
只平移崩潰時點而經濟不動，決策樹 b/c 收斂到關軸。
