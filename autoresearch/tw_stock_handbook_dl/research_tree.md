# tw_stock_handbook_dl — research tree

> 立案 2026-09-18（分支 `worktree/tw-handbook-dl-design`，base = `tw-daily`）。台股 handbook 條件 × 深度學習：隔夜腿先、當沖腿後；每個 (label × 模型 × 表徵層) 變體出同一張統一面板（design §2.3），絕對收益只在 forward 面確認。規格 [design.md](design.md)（§3–§6 於 §9 使用者版先驗填入後凍結）；格子表 [handbook_dl_results.tsv](handbook_dl_results.tsv)。
> 繼承 tristate（L-TRI01~09）與 microstructure（L-MIC01~03）；**不重開** A1–A4 規則臂，允許以學習模型重用 handbook 條件。
> 狀態圖示：✓ Keep ／ ✗ GateFail ／ ◐ 部分 ／ ⌛ 進行中 ／ ⏸ 未啟動。

```
root: 校準 + 棄權的條件模型能否在同一格子、同一折、同一衡量標準下，把 handbook 條件（A 層）與 5 分 bin 路徑（B 層）鑑別出來；B 層必須贏 A 層才算 DL 入場；歷史面只比相對優劣，絕對收益 = forward
├─✓ HD000 | P0-b 儀器：5 分 bin 全池快取 + A 層特徵（79/66/68 欄，HB-ID 標記）+ 統一面板 + 全部對照臂；panel 先重現 W4 錨 | 恆等式 PASS（vwap rel ≤ 2e-7）；W4 對帳 PASS（+6.3 / +26.8 / −91.5 逐折相同）；錨值（本池、TEST 面）隔夜 net@38.0 +30.2 / 帶滑價 −30.0 / vol20 rank 0.85（階 1）、日內 −90.3 / rank-IC −0.15（反向，L-MIC03）；補記 roll ≥ 25 日、shuffle 相對口徑 | Keep → [report](reports/hd_000.md)
├─⏸ HD001–HD005 | P1 隔夜腿 A 層 LightGBM × {尾部 q=2% → 三分類 ±38.0 → 迴歸 net → 多任務} + A+C | — | — → reports/hd_00N.md
├─⏸ HD006–HD008 | P2 隔夜腿 B 層 TCN / Transformer / GRU × P1 最佳 label；階 2 判 DL 入場 | — | — → reports/hd_00N.md
├─⏸ HD009–HD011 | P3 隔夜腿變現：目標頻率 f、出場窗 c02、滑價進 label | — | — → reports/hd_0NN.md
├─⏸ HD012–HD017 | P4 當沖腿沿用（τ = 09:30 / 10:00） | — | — → reports/hd_0NN.md
└─⏸ F001 | P5 forward 儀器與判準預寫（design §8） | — | — → reports/f_001.md
```
