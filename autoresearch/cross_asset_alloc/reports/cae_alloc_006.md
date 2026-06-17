# cae_alloc_006 — A1 診斷 2：walk-forward IC × rolling window 大小

## 1. 觸發 / 假設

用戶問：① valid IC ~0.05 的分布差異是否因「單一時間切割」？walk-forward 還會有嗎？② rolling window 大小影響？
用 cae_004 快取樣本跑 walk-forward（rolling train=W rebalance → valid=V=6≈半年 → 滑動），sweep W∈{12,24,36,48}。
工具 `alloc_a1_walkforward.py`。

## 2. 結果（cae_alloc_006_walkforward_v3.tsv）

| W (train) | folds | median IC | IQR | %pos folds | mean domain-AUC |
|---|---|---|---|---|---|
| 12 (~1y) | 22 | **−0.038** | [−0.14, +0.09] | 45% | 0.939 |
| 24 (~2y) | 20 | **−0.044** | [−0.18, +0.07] | 35% | 0.946 |
| 36 (~3y) | 18 | +0.034 | [−0.12, +0.10] | 61% | 0.944 |
| 48 (~4y) | 16 | **+0.050** | [−0.05, +0.09] | 69% | 0.943 |

單切割對照（cae_005）：domain-AUC 0.64-0.69、valid IC A≈0 / B≈+0.04。

## 3. 判讀（修正先前口頭直覺）

**① walk-forward 並未消除分布差異——反而每 fold covariate shift 更高。** 相鄰 train→valid 的 domain-AUC
≈**0.94**（遠高於單切割 0.64-0.69）。原因：valid 是緊湊的連續 6 個月區塊，被慢動特徵（MS_*_1440 長尺度
動量、regime tag）輕易分離。**「相鄰窗口 covariate shift 較小」的直覺在本資料是錯的**——時序連續區塊本質
就高度可分。→ 分布差異**不是單一切割的 artifact**，是時序資料的內生性質。

**② 但 IC 與 covariate shift 解耦（確證 cae_005）。** domain-AUC 在所有 W 都≈0.94（平的），median IC 卻從
−0.044 擺到 +0.050。**若 covariate shift 決定 IC，IC 應隨 AUC 走；它沒有** → covariate shift 不是 valid IC
的限制因子，再次確認根因是 concept drift 非分布偏移。

**③ window 大小效應（本題真正的訊號）：**
- **短窗（1-2 年）：median IC 為負**（−0.038/−0.044），%pos 僅 35-45% → 短窗**過擬合當前單一 regime**，
  regime 一轉就翻號，比零還差。
- **長窗（3-4 年）：median IC 轉正**（+0.034/+0.050），%pos 61-69%，且 W=48 的 IQR 最窄 [−0.05,+0.09]
  → 長窗**橫跨多個 regime（2018-22 含牛市 + 2022 熊市同在 train）**，學到較 regime-robust 的關係。
- **這推翻「短窗=自適應較好」的常規啟發**：那只適用於平滑漂移的訊號；本題訊號 **regime-conditional 且
  regime cycle 稀少**，所以要**長窗**才能在 train 看遍 regime 分布，短窗只會鎖死在一個 regime。

**④ 但天花板仍在。** 即使最佳 W=48，median IC 也只 +0.050，IQR 下緣仍 −0.047（fold 間仍跨 0）。
→ walk-forward 給的是**regime-averaged 的誠實估計**（+0.05），單切割 A 的 ≈0 是**不幸抽到 bull-train→
bear-valid 的單次 draw**；fold IQR 持續跨 0 = regime-conditionality 的量化。**window 大小無法突破 ~0.05**，
因為綁定約束是 **regime cycle 數量**（crypto 期只有 1 個熊市），非樣本數。

## 4. 決策

`Refine`（方法學診斷，深化但不改 A1 NoGo）。回答用戶：分布差異**非**單切割 artifact、walk-forward 消不掉；
但 IC 與分布差異解耦，根因是 concept drift；window 大小有實質影響（長窗較佳因訊號 regime-conditional），
惟最佳也只 +0.05，受 regime cycle 數上限封頂。

## 5. 對 campaign 的意涵

- **若改用 walk-forward 協定**（_common.md §7.1），最佳實作 = **長 train 窗（≥4y）**，且須報 fold median+IQR
  （單切割無 CI）。但 selection 層級天花板（+0.05）不變。
- 真正解鎖需**更多 regime cycle** → 美股可回 2000（含 2000/2008/2020/2022 多熊市），crypto 不行。
  跨資產池被 crypto 短歷史綁住 regime 數 = saga 結構限制。
- Path B（組合權重）仍是對 equal-weight 唯一結構性勝算路徑，且對 concept drift 部分免疫。
