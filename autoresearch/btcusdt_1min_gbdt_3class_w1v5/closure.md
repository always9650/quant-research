# closure.md — btcusdt_1min_gbdt_3class_w1v5

**判定：0/5 GO；GI 交互 gate 0/5；K1 觸發。campaign 關閉。**
使用者假說（balanced weighting 解鎖 v5 細節特徵的 ±1 判別力）被直接否證，
先驗預測（L-3C02 × L-3C03 交集 → 交互為 null）成立。

## 核心結論

### L-3C05：class weighting × 特徵集交互 = null 到負；「weighting 解鎖被 flat 主導 loss 掩蓋的特徵」假說死亡，不平衡處理軸終局關閉

2×2（v3-94/v5-139 × W0/W1）per-fold 配對交互，prior-corrected 判別力上：

- **Δint 全 5 h 為 0 量級或負**（唯一 GI-2 h5 邊際過 +0.0020 ≈ 折間 IQR 的
  1/28，同 h 其餘兩條 gate 不過）；h240 交互顯著為負（−0.0153）——flat 為
  極少數時 balanced weighting 主動有害
- **決定性反證在通道分解**：h1/h5 的微小 MI 正位移集中在 M（幅度）通道，
  假說主張的 D（方向）通道與 per-class AUC（rank-based、校準不敏感的判別力
  直讀）**全面持平或下降**（h1 Δauc_p1 −0.0099 / Δauc_m1 −0.0156）。
  weighting 動的是 operating point（h1 n_trades 21.4×、dose-response 隨
  flat 佔比單調，與 v3 前輪逐 h 同構），從未動判別力，**與特徵集無關**
- L-3C02 至此第三次確認（W1/W2 於 v3 → W1×v5 交互），並外推到 v5 全聯集：
  L-3C02（weighting 零資訊）與 L-3C03（v5 零新資訊）在交互項上**不互救**。
  未來任何 operating point 需求一律用 prior correction / threshold 移動，
  不重訓、不重開此軸

### 經濟層：第七次「統計層無論死活、經濟層死」

argmax −8.3~−11.4 bps（0/5）；top-q 同額度 W1−W0 < 0.1 bps；E2 最便宜會計
30/30 negative，W1 在 h1 的 switches 成本爆炸（−128k vs W0 −4k total bps）
與 v3 前輪同構。E2 follow-up 規則未觸發。

## 方法學遺產

- **階層分解讀數（mi_lb_M / mi_lb_D / auc_ovr_±1，零額外 fit）**首戰即為
  裁決主力：把「判別力 vs 校準」的爭論拆成幅度/方向兩通道 + rank-based
  AUC，讓「recall 大升」類的表面證據無處遁形。已併入 probe
  （`--hier-metrics`），任何未來 reweighting/threshold 類 probe 直接可用
- **V5W0R 讀數補算重現**：HGB 凍結 seed 下重跑 20 cell score_ic 與前輪
  **bit-identical（max|Δ|=0）**——「以重現補新讀數欄、canonical 數字仍讀
  舊 TSV」的模式零風險可重用
- **posctrl strict 修正**（test 端 tercile 非退化檢查）：10/10 收回 ≈ ln3，
  v5 輪殘餘 3/15 NaN 全部修復；posctrl 模板至此無已知缺口
- v3 側近似替代（macro_auc 代 per-class AUC）的同構 sanity 表顯示近似方向
  與原生讀數一致（Δint 皆 0 量級），未汙染判定

## RL / 前進方向

RL NoGo 不變（根因 A）。監督端 OHLCV 單標的在（特徵、切分、成本標籤、
標籤形態、不平衡處理、表徵版本、**weighting×表徵交互**）七軸後窮盡。
唯一 defensible 前進方向維持：**新資料模態（order book L2 / on-chain /
cross-asset）先過離線 oracle-MI gate**。

## 檔案索引

- 凍結設計：[design.md](design.md)（ce3370f，開跑前凍結，未改動）
- 80-cell 原始數據：[results.tsv](results.tsv)（V5W0R 20 + V5W1 60）
- 詳報：[reports/gbdt_3class_w1v5_001.md](reports/gbdt_3class_w1v5_001.md)
- 前兩輪：[../btcusdt_1min_gbdt_3class/closure.md](../btcusdt_1min_gbdt_3class/closure.md)、
  [../btcusdt_1min_gbdt_3class_v5/closure.md](../btcusdt_1min_gbdt_3class_v5/closure.md)
