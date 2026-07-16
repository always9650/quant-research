# closure.md — btcusdt_1min_gbdt_actionlabel

**判定:0/16 GO(G1+G2 0/16、G3 0/16、follow-up trigger 未觸發);
GX 機械 16/16 經交叉檢驗判為假象;campaign 關閉。**
kill pointer 依凍結規則落 K2(GX 機械通過),誠實語意為 K1:
出場資訊與進場同源,先驗預測成立。

## 核心結論

### L-AL01:動作型標籤軸(顯式平倉類 / r_h 量化細分)監督端關閉;robust-label 效應在 3 bins 飽和

4C/5C(ε=c/2 雙門檻量化,外圈與 3C 逐字同構)對 3C baseline 的
per-fold 配對:主 score IC **16/16 cell Q1 < 0**(細分只稀釋不增益,
v5 面劣化最深 h1 −0.012);argmax 在自然分佈下**幾乎從不選出場類**
(close_pred_frac 15/16 < 0.5%,5C 全 0)→ E2 與 3C hysteresis 機械
等價,「出場自由度」在 operating point 層根本沒被使用;E2 16/16 負、
結構性改善 0/16、rt_net 恆 −8~−10bps/round-trip(第八次經濟死)。

**決定性證據(出場=進場重推導)**:ε=c/2 使 5C(c=10) 內切點 = 3C(c=5)
外切點,5CV3/h1 的 score_ic_full 四折 [+0.1509,+0.1024,+0.0712,+0.0406]
與 3C W0/h1/c=5 的 score_ic [+0.1521,+0.1024,+0.0712,+0.0377] **f1/f2
到小數第 4 位同值**——「出場資訊」就是同一 r_h 在更低門檻的門檻化,
grid 前輪已測,零新內容。h=1 唯一正 mi_lb_X(+0.008)由此完全解釋且
跨折翻號。**任何 r_h 單源標籤的類別工程(bins 數、切點、方向拆分)
至此窮盡;出場時機要成為真軸需 r_h 以外的資訊源,即撞根因 A。**

### L-AL02:binary 通道 MI 的 label-roll null 帶會給負 p95;「負值贏負值」不是訊號

GX 16/16 機械通過的解剖:fast-HGB null 模型 miscalibration 使
x_null_p95 全負(−0.002~−0.013),h≥5 觀測 mi_lb_X 同為負值仍「過門檻」
= 校準比較不是資訊比較。**未來 MI 類 gate 判準凍結前必須檢查 null 帶
符號;遇負帶改以 rank-based AUC 交叉裁決(本輪 auc_cl 0.53-0.58 =
同 score 量化 bin 的可分性,隨 band 寬單調,非獨立通道)或 null 改用
同容量模型。**

## 方法學遺產

- **ε=c/2 內切點與低門檻 3C 的同構對照**是免費的「資訊同源」檢驗器:
  細分標籤 probe 先查 score_full 與既有低門檻 baseline 的逐折同值,
  一步識破重推導假象,不需跑新資訊軸
- K-quantile posctrl 收回 99%+ ln4/ln5(strict 模板延伸 K 類零缺口);
  probe `--label-form` flag-gated,預設路徑實測 byte-identical,3C
  backfill(c=20)同 schema 落地
- E2 close-class 映射 + close_pred_frac operating-point sanity:
  「模型會不會用新類別」要在 argmax 層先驗證,否則經濟差異全是幻影

## RL / 前進方向

RL NoGo 不變(根因 A)。監督端 OHLCV 單標的在(特徵、切分、成本標籤、
標籤形態、不平衡處理、表徵版本、weighting×表徵交互、**動作型標籤/
類別工程**)八軸後窮盡。唯一 defensible 前進方向維持:**新資料模態
(order book L2 / on-chain / cross-asset)先過離線 oracle-MI gate**。

## 檔案索引

- 凍結設計:[design.md](design.md)(820d295,開跑前凍結,未改動)
- 144-cell 原始數據:[results.tsv](results.tsv)
- 詳報:[reports/gbdt_actionlabel_001.md](reports/gbdt_actionlabel_001.md)
- gate 輸出:[reports/gate_output.md](reports/gate_output.md)
- 前三輪:[../btcusdt_1min_gbdt_3class/closure.md](../btcusdt_1min_gbdt_3class/closure.md)、
  [../btcusdt_1min_gbdt_3class_v5/closure.md](../btcusdt_1min_gbdt_3class_v5/closure.md)、
  [../btcusdt_1min_gbdt_3class_w1v5/closure.md](../btcusdt_1min_gbdt_3class_w1v5/closure.md)
