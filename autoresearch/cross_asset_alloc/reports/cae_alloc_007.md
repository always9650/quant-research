# cae_alloc_007 — A1 閉環：walk-forward 下的「實際 gate」（組合 Sharpe vs equal-weight）

## 1. 觸發 / 假設

用戶問：walk-forward 揭露資料差異大，Path A 是否需重做？cae_006 用 **IC** 做 walk-forward；本工具補上
**實際 gate**——top-k 輪動的串接 OOS Sharpe vs equal-weight，在 walk-forward 下重評，直接驗 A1 gate 結論
是否為單切割 artifact。工具 `alloc_a1_wf_gate.py`（rolling W → valid V=6 串成連續 OOS equity curve）。

## 2. 結果（cae_alloc_007_wf_gate_v3.tsv）

| W | k | OOS model Sharpe | equal | 判定 | 逐 fold 勝率 |
|---|---|---|---|---|---|
| 36 | 1 | +1.068 | +0.999 | PASS | 50% (9/18) |
| 36 | 3 | +1.026 | +0.999 | PASS | 56% |
| 36 | 5 | +1.079 | +0.999 | PASS | 56% |
| 48 | 1 | +0.806 | +0.994 | **FAIL** | 44% |
| 48 | 3 | +0.921 | +0.994 | **FAIL** | 69% |
| 48 | 5 | +1.234 | +0.994 | PASS | 75% (12/16) |

## 3. 判讀（marginal + config-dependent = 無 robust edge，仍 NoGo）

1. **結果在 PASS/FAIL 間隨任意設定翻轉**：W=36 全 k 勉強過、W=48 k=1/3 反而輸、只有 W=48 k=5 過較多。
   **真實 edge 應跨 config 一致**；這裡換個 W 或 k 就變號 = **過擬合 config 選擇，非穩健 edge**。
2. **過關的幅度多在 noise floor 之下**：W=36 三個「PASS」差距僅 +0.03~+0.08，**低於 §5.3 noise floor 0.10**
   → 應判 **Noise** 非 Keep。唯一超過 floor 的是 W=48 k=5（+0.24）。
3. **唯一較強的 W48-k5 經多重比較即不顯著**：逐 fold 勝率 12/16=75%，binomial p≈0.038（單一）；但本批測了
   6 個 config，多重比較校正後 ≈0.038×6≈0.23 = **不顯著**。且同窗 W48-k1 勝率僅 44%（比擲硬幣差）→
   k=5 的贏更像 config 抽籤運氣，非結構性。
4. **逐 fold 勝率整批接近 coin-flip**（44~75%，多數 50-56%）→ 無 per-period 一致優勢。

## 4. 對「是否需重做 Path A」的回答

**不需要重做。** 本 run 即是 Path A gate 的嚴謹 walk-forward 版本，結論與單切割**一致**：
model **未 robust 贏 equal-weight**。walk-forward 沒有揭露被單切割漏掉的 edge——它把單切割的
{tie, tie} 細化成「隨 config 在 marginal-win 與 lose 間擺動、勝率近擲硬幣」，**這種不一致本身就是 NoGo 的標誌**。
cae_006 的 IC（regime-averaged +0.05、IQR 跨 0）在組合層級正是體現為此 marginal/config-dependent 結果。

> 方法學：walk-forward 把單切割的「幸/不幸單次 draw」換成「config 過擬合風險」——**多 config 一致性 +
> noise floor + 多重比較校正**三關才算真 Keep。本案三關皆未過。

## 5. 決策

`GateFail`（walk-forward 確證）。**Path A 整體 NoGo 在 walk-forward 下成立，無需重做。** sup（cae_001/002）
∥ RL（cae_004）∥ walk-forward IC（cae_006）∥ walk-forward 實際 gate（本 trial）四條路徑一致。
下一步：Path B（組合權重）或收 campaign。
