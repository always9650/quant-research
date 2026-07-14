# closure.md — btcusdt_1min_gbdt_3class

**判定：0/15 GO（NoGo）。G3 經濟 gate 15/15 全滅；campaign 關閉。**
但 G1+G2 統計 gate 15/15 全 PASS——前輪被拒絕的 3-class 分支確實藏有
統計層的真增益，先驗預測被「一半推翻、一半確認」。

## 兩個核心結論

### 1. L-3C01：3-class 成本感知標籤 = 監督端免費統計改善（robust label effect）

W0（無不平衡處理）單獨即以 3-class score 全面勝過前輪連續標籤 Regressor
（15/15 cell G1+G2，同 X 同容量同折），且在 h=30/60 以 3/4 折反超同折
best-single——**前輪「h≥30 組合不勝單因子」的天花板在標籤工程軸上被統計層
推翻**。機制：門檻化標籤截除重尾雜訊 ≈ robust loss，提升萃取效率而非資訊量。
前輪 closure「監督端格子窮盡」需精修為「特徵/切分/成本標籤軸窮盡；
**標籤形態軸（連續 vs 離散化）有真差異但不改經濟判定**」。
今後任何 OHLCV 監督 probe 的排序基準應優先用 3-class score 而非連續回歸。

### 2. L-3C02：oversampling / class-balancing = 純校準平移，零資訊增益（先驗確認）

recall(+1) 在 h=1 提升 10×、n_trades 放大 37×，但 prior-corrected IC/MI
與 W0 重合（Δ ≤ 0.003 ≪ 折間 IQR）；top-q 同額度 net 三臂差 < 0.1bps；
E2 倉位會計下 W1/W2 反而全面更差（switches 成本爆炸）。dose-response
如預登記單調（flat 佔比越高效果越大、h≥30 反向）。W1 ≡ W2。
**不平衡處理軸就此關閉**：它是校準工具，不是資訊工具；未來 probe 若需
operating point 調整，用 prior correction / threshold 移動即可，不必重訓。

## 經濟層：第五次「統計層活、經濟層死」

三種會計全負——argmax 逐筆（−8.3~−10.2bps）、top-q 同額度（同量級）、
E2 倉位跟隨最便宜會計（45/45 cell median ≤ 0，預登記 follow-up 規則未觸發）。
**邊界觀察（僅記錄，未立案）**：W0/h1/c10 的 E2 有 2/4 折轉正
（+2325/+2701 total bps，恰為 2020/2021 折）且跨 c 單調改善 24×；
若未來有理由重開執行層軸，從此格切入；但 median 為負、正折無 null 校準、
機制未解釋，依預登記規則不立案。

## 方法學遺產

- **prior correction 雙報**（p × π_nat/π_train 後 renormalize）乾淨分離
  校準與資訊，讓「oversampling 只動校準」從論斷變成可檢驗命題——本輪
  直接驗證成功，可移植到任何 reweighting 實驗
- **兩端夾擊經濟會計**（最貴逐筆 + 最便宜倉位跟隨）給「經濟層死」加上
  robust 上下界；單一會計的結論不再足夠
- **tercile 洩漏 posctrl** 收回 ≈ ln3（12/15 格），3-class probe power
  驗證模板成立；3/15 格因特徵 ties 退化 NaN，未來可改挑非退化欄
- 工具：`tools/feature_diagnostics/gbdt_3class_probe.py`、`gbdt_3class_gate.py`

## RL / 前進方向

RL NoGo 不變（根因 A：觀測缺 edge——本輪再次確認資訊量級 ~1% H(y) 或
IC 0.06–0.13 的統計增益轉不動 10bps 成本）。唯一 defensible 前進方向
維持：**新資料模態（order book L2 / on-chain / cross-asset）先過離線
oracle-MI gate**。監督端 OHLCV 單標的在（特徵、切分、成本標籤、標籤形態、
不平衡處理）五軸後窮盡。

## 檔案索引

- 凍結設計：[design.md](design.md)（開跑前凍結，未改動）
- 180-cell 原始數據：[results.tsv](results.tsv)
- 詳報：[reports/gbdt_3class_001.md](reports/gbdt_3class_001.md)
- 前輪對照：[../btcusdt_1min_gbdt_wf/PAPER.md](../btcusdt_1min_gbdt_wf/PAPER.md)
