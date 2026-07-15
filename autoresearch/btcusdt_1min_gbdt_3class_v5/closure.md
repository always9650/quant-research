# closure.md — btcusdt_1min_gbdt_3class_v5

**判定：0/5 GO（NoGo）；K1 高維假象 kill criterion 於 h5/h30/h60 觸發；campaign 關閉。**
先驗預測三條全數成立（G1/G2 未見真改善、G3 死、表面增益 ≤ 高維假象尺度）——
本輪是 saga 少見的「先驗全對、零推翻」campaign。

## 核心結論

### L-3C03：v5 全聯集特徵集在監督端不破 v3 天花板；特徵表徵軸（v3→v5）監督 probe 關閉

同 label（3-class robust）同容量（HGB 凍結）同折（Date 重對齊、載入時 assert），
v5-139 對 v3-94 的 per-fold 配對增量在 h1/5/30/60 **全負或劣於 45 維純噪音
junk 臂**（K1 ARTIFACT：新維度稀釋 V3core split 的效應 > 新資訊）；唯一正位移
h240（med Δ +0.0102 > junk +0.0003）跨折 2/4 為負（Q1<0）且觀測值 0.0716 距
label-roll null 帶 p95 0.068 僅 0.004——不可宣稱訊號。家族 permutation 歸因
（最佳折）：V3core 承載 ~92% 訊號；MTF 是唯一有真實小貢獻的新家族（+0.018，
與 L-MO08/09 一致）但跨折不穩；Signed/Ehlers/Spectral/Wavelet/Residual ≈ 0
（Residual 方向死第三次確認，呼應 gate_004 / L-V5G04）。
**工具性結論（K2 問題的答案）：監督 probe 排序基準維持 v3-94 + 3-class score，
不升級 v5**；v5 cache 的定位回歸「RL/序列預檢母體」，監督端 tabular 消費它
只有稀釋效應。

### L-3C04：前輪 E2 邊界觀察不複現，降級為 fold-artifact 疑似

前輪 closure 的邊界觀察（W0/h1/c10 E2 2/4 折正 +2325/+2701，恰為 2020/2021
折）在 v5 同格 **0/4 折正**（[−5645, −188, −2446, −23972]）。特徵集換代即消失
= 不具載體穩健性；執行層 follow-up 的立案價值進一步下降（前輪即未立案，
本輪維持並加註）。

## 方法學遺產

- **junk-dimension 對照臂**（等維度 roll/shuffle 假欄）首次實戰即發揮裁決力：
  把「v5 median 微升」從 G1 的配對假象中拆穿——45 個純噪音維度在 HGB 下
  近似 no-op（|Δ| ≤ 0.006），因此任何「加特徵的增益」必須顯著超過 ~0 才算數，
  且實測 v5 在 3/5 horizon **劣於** junk（稀釋效應可為負）。此臂成本僅 20 cell
  （~14 min），建議成為今後所有「加特徵/加維度」probe 的標配（L-KEMB-03 的
  可執行化）。
- **h240 null 帶警示**：sic_null_p95 隨 h 單調升至 0.056–0.073（overlap 縮樣本），
  長 horizon 的 IC 量級判讀必須對 null 帶，否則 med 0.07–0.08 級「增益」全是
  幻影（本輪 h240 即是）。
- **fold 幾何 Date 重對齊 + 載入 assert**：跨 processor 版本（warmup 不同）
  的同折配對成功零事故；row offset 恆定驗證（列數差 + 首列時間差）+
  四折邊界 epoch assert 是最小充分檢查。
- posctrl ties 修正（train 端 tercile 非退化重試）後仍有 3/15 NaN——殘餘來自
  test 端類別缺失（欄位分佈跨窗漂移），posctrl 選欄若要全綠需加 test 端檢查；
  12/15 ≈ ln3 已足證 probe power，未再修。

## 工程雜項（後續 session 注意）

- `mtf_broadcast_specs` 的預設值存在**兩份**：`params.py` DataConfig（生效）與
  `multi_tf_broadcast.DEFAULT_SPECS`（fallback）。本輪兩處已同步剔除死欄
  （commit 7435aa5 + 1cd17c2）；第一次 cache 重建因只修 fallback 而白跑 40 分鐘。
  未來改 MTF specs 必須兩處同改，或重構為單一事實來源。
- `_lib.py build_processor` 原缺 v5 分支（fallback V1 → BB_Position 除零 crash），
  已修（d32a620）。
- `Datas/BTCUSDT_1min_v5.npy` 現為 **139 特徵新 vintage**（2026-07-15）；
  舊 124 特徵 vintage 已被覆蓋。引用歷史報告的「151 欄 / 124 欄」數字時對清楚。

## RL / 前進方向

RL NoGo 不變（根因 A）。監督端 OHLCV 單標的在（特徵 v1-v3、切分、成本標籤、
標籤形態、不平衡處理、**特徵表徵 v5**）六軸後窮盡。唯一 defensible 前進方向
維持：**新資料模態（order book L2 / on-chain / cross-asset）先過離線
oracle-MI gate**。

## 檔案索引

- 凍結設計：[design.md](design.md)（a784e54，開跑前凍結，未改動）
- 80-cell 原始數據：[results.tsv](results.tsv)（V5 60 + JUNK 20）
- 詳報：[reports/gbdt_3class_v5_001.md](reports/gbdt_3class_v5_001.md)
- 前輪：[../btcusdt_1min_gbdt_3class/closure.md](../btcusdt_1min_gbdt_3class/closure.md)
- v5 母體先前證據：[../btcusdt_1min_mcts_v5_bigwindow/closure.md](../btcusdt_1min_mcts_v5_bigwindow/closure.md)
