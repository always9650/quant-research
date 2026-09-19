# tw_stock_handbook_dl — research tree

> 立案 2026-09-18（分支 `worktree/tw-handbook-dl-design`，base = `tw-daily`）。台股 handbook 條件 × 深度學習：隔夜腿先、當沖腿後；每個 (label × 模型 × 表徵層) 變體出同一張統一面板（design §2.3），絕對收益只在 forward 面確認。規格 [design.md](design.md)（§3–§6 於 §9 使用者版先驗填入後凍結）；格子表 [handbook_dl_results.tsv](handbook_dl_results.tsv)。
> 繼承 tristate（L-TRI01~09）與 microstructure（L-MIC01~03）；**不重開** A1–A4 規則臂，允許以學習模型重用 handbook 條件。
> 狀態圖示：✓ Keep ／ ✗ GateFail ／ ◐ 部分 ／ ⌛ 進行中 ／ ⏸ 未啟動。

```
root: 校準 + 棄權的條件模型能否在同一格子、同一折、同一衡量標準下，把 handbook 條件（A 層）與 5 分 bin 路徑（B 層）鑑別出來；B 層必須贏 A 層才算 DL 入場；歷史面只比相對優劣，絕對收益 = forward
├─✓ HD000 | P0-b 儀器：5 分 bin 全池快取 + A 層特徵（79/66/68 欄，HB-ID 標記）+ 統一面板 + 全部對照臂；panel 先重現 W4 錨 | 恆等式 PASS（vwap rel ≤ 2e-7）；W4 對帳 PASS（+6.3 / +26.8 / −91.5 逐折相同）；錨值（本池、TEST 面）隔夜 net@38.0 +30.2 / 帶滑價 −30.0 / vol20 rank 0.85（階 1）、日內 −90.3 / rank-IC −0.15（反向，L-MIC03）；補記 roll ≥ 25 日、shuffle 相對口徑 | Keep → [report](reports/hd_000.md)
├─◐ HD001 | P1 隔夜腿 A 層 79 欄（handbook bin 33 + P-A/P-B 2 + W2 44，raw）× 尾部 q=2%；相對 W4 錨只換特徵集 | TEST net@38.0 四折 +8.0/+40.9/+25.1/+27.1 中位 **+26.1**（Q1 +25.1）vs 錨 +30.2；rank-IC +0.126 vs +0.123；vol20 rank 0.852（P-HD-06 命中）；帶滑價 −34.7；MI 下界 0.0047（P-HD-09 差一線）；handbook 特徵 gain 38%（P-HD-08 增量 −4.1 命中、gain 未命中）但沒換成淨值；pseudo 同號 +35.1；階 1 | Refine → [report](reports/hd_001.md)
├─✓ HD002 | 相對 HD001 只換 label：三分類 {net>+38, |net|≤38, net<−38}，分數 = P(net>+38)、θ 棄權 | TEST net@38.0 四折 +24.8/+41.7/+22.7/+32.3 中位 **+28.5**（Q1 +24.8）vs HD001 +26.1（seeds 不重疊）；Sharpe 3.44 / maxDD −5.6% 優於 HD001；**f 6.7/日**（fold 1 1.87）真棄權、同 f 隨機 p95 +1.3；ECE 0.020（P-HD-03 命中）；vol20 rank **0.862**（P-HD-06 未命中，label 換掉沒修掉買最高波動）；帶滑價 −24.6 仍 < 0；pseudo 同號 +44.4；階 1 | Keep → [report](reports/hd_002.md)
├─◐ HD003 | 相對 HD001 只換 label：迴歸 net（Huber δ=100），分數 = μ̂ | TEST net@38.0 四折 +29.3/+48.1/+27.6/+26.6 中位 **+28.5**（Q1 +27.6、P1 最高）、rank-IC **+0.130**（P1 最高）；但 **f 4.1/日**（fold 2 1.47）→ 資本中性 Sharpe 2.48 < HD002 3.44、%日>0 0.47、一個負年；seeds [28.5, 29.0, 24.4] 離散 4.6；MI 下界 0.0077 < null95 0.0085（迴歸 20-bin MI 門檻偏嚴，§13）→ 階 0；vol20 rank 0.852（P-HD-06 未命中：三個 label 全 0.85–0.86）；P-HD-01 命中；pseudo 同號 +37.1 | Noise → [report](reports/hd_003.md)
├─◐ HD004 | 相對 HD001 只換 label：多任務三頭（p 三分類 / μ 迴歸 / σ |R|），分數 = p 閘 μ̂/σ̂ > 0 | TEST net@38.0 四折 +25.8/+45.0/+22.2/+29.4 中位 **+27.6**（Q1 +25.8）、Sharpe 3.36、f 6.66 —— 與 HD002 幾乎相同（閘門排除的格全在 p 排序底部、gain 逐字相同）；seeds [27.1, 27.6, 29.1]；MI 中位 0.0250 vs null95 0.0251 → 階 0 差 0.0001（MI-vs-label-roll 在本面板為噪音級門檻，§13）；vol20 rank 0.864（P-HD-06 未命中）；pseudo 同號 +41.3 | Noise → [report](reports/hd_004.md)
├─◐ HD005 | 相對 HD002 只換表徵：A+C（79 + rank-pct 79 + 產業碼 + 池均值 3 = 162 欄）× cls38 | rank-IC **+0.127 = HD002**、top-10 無棄權 **+28.6 = HD002 +28.7** → C 層不改排序；per-trade 中位 +40.0（seeds [40.0, 43.7, 37.7]）來自 fold 1 f=0.75/日（131 筆、+79.1）與更重棄權，fold 3 +13.9 < HD002；資本中性 Sharpe 3.08 < 3.44、Study B Δ −16.2；C 層 gain 30%（池均值 / P-A P-B rank）調的是當日 p̂ 水平不是名字排序；pseudo 同號 +51.7 | Noise → [report](reports/hd_005.md)
├─◐ HD006 | P2 相對 HD002 只加 B 層：48×9 路徑序列 → TCN（4×64ch, dil 1/2/4/8）⊕ A 79 欄 → MLP → cls38 | TEST net@38 四折 +24.7/+44.8/+24.7/+31.5 中位 **+28.1**（Q1 +24.7）vs HD002 +28.5（Q1 +24.8）；rank-IC **+0.136**（IR 0.66）> HD002 +0.127 但 **junk（A 層 + 同日置換序列）p95 IC +0.133 / net +30.1** → IC 增量來自 NN readout 不是路徑；去 B embedding 只掉 0.003；Sharpe 3.61 / maxDD −4.8% 優於 HD002；seeds [25.9, 29.5, 28.1]；ES 停 epoch 1–4（loss 過擬合、IC 平）、fixed-epoch +21.6；vol20 rank 0.842；pseudo 同號 +46.0；Study B Δ −5.9；階 2 敗 | Noise → [report](reports/hd_006.md)
├─⏸ HD007–HD008 | P2 Transformer / GRU × cls38 × A+B；階 2 對照 = HD002 | — | — → reports/hd_00N.md
├─⏸ HD009–HD011 | P3 隔夜腿變現：目標頻率 f、出場窗 c02、滑價進 label | — | — → reports/hd_0NN.md
├─⏸ HD012–HD017 | P4 當沖腿沿用（τ = 09:30 / 10:00） | — | — → reports/hd_0NN.md
└─⏸ F001 | P5 forward 儀器與判準預寫（design §8） | — | — → reports/f_001.md
```
