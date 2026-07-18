# closure.md — btcusdt_1min_gbdt_hgbparam

**判定:NoGo,K-OF(凍結判定樹字面)。GT-H1 0/3、GT-H2 fail;
HGB 超參數(容量/正則/boosting)軸關閉,前六輪全部統計層結論獲
容量軸免疫背書(L-HP01);錨不換。campaign 關閉。**

本輪為方法學保險絲:六輪凍結超參數點(第一輪沿襲 frozen-IC 年代慣例、
從未調過)是否為「統計活、天花板低」結果的 artifact 來源。答案:**不是**
——凍結點位於平坦高原上,30 點隨機搜索內無真實更優點,且容量增加方向
單調有害。

## 核心結論

### L-HP01(容量軸關閉 + 六輪免疫背書)

1. **「欠擬合側」假說反向否證**:fold-0 inner 排序 top-8 全部比凍結點
   **輕**(有效 boosting 單位 2.5–16、葉數 8–20 vs 凍結 12 單位/16 葉),
   高 boosting/高容量配置(H02/H05/H14/H18/H20,40–371 單位)單調墊底
   (sic 0.069–0.086 vs C00 0.120)。400 iters × lr 0.03 對 460k×94
   不保守——已在高原頂部,容量往上是懸崖。
2. **winner H22(輕 4×)= 平坦高原 + 輕度 winner's curse**:inner Δ
   +0.00627(本身在 Δ-null 帶 ±0.02 內)→ test 配對 Δ h60 med
   −0.00217 / h30 −0.00408,收縮 −0.0084;GT-H1 三條件全 fail。
   K-OF 與 K-R 語意在本輪收斂,兩讀法同指軸關閉。
3. **C00 三重 bit-identical**(test 8/8 對第三輪 results.tsv + qdiag 錨
   0.9528 對第六輪 + smoke f0),跨環境(worktree venv / 主 venv)穩定
   ——L-3C05 模式三度零風險執行。
4. **GT-H2 fail = L-TT03 三次確認**:winner 條件 IQR ratio 0.9703/0.9847
   **高於** C00 的 0.9528——τ 條件熵對模型容量雙向不敏感(重不行、
   輕更不行),出場擇時復活條件(新資訊源實壓條件 IQR)未被觸碰,
   維持關閉。
5. **對前六輪的效力標定**:best-single 0.067 天花板、3C score 排序基準、
   L-3C03 v5 對比、τ 通道 GT1/GT2 統計活——全部不是凍結點 artifact;
   經濟層 NoGo 未觸碰(GO 翻譯分支未觸發)。與 TW bias-variance、
   L-3C03 高維假象、composite ceiling 同族 = **跨市場第三例「容量非
   瓶頸且反向有害」**,資訊論天花板(觀測資訊量 + regime 非穩態)
   解釋鏈加固。

## 方法學(可複用件)

1. **嚴格 train 側 inner-val 選擇 + 配對 Δ-null 取代 null-of-max**:
   inner 切割 343,560/1440/115,000(尾段貼 test)、兩段式 fold0 全篩 →
   top-8 × 4 折、單一全域 winner 上 test;curse 方向翻保守且收縮量
   (−0.0084)成直接讀數;gate null = 20 offsets × 雙真 kwargs
   (cap 120k)的 Δ 分佈 p95。任何未來調參/選擇型 probe 的標準模板。
2. **帶種子採樣器 + 全精度 literal 凍結 + 復現 assert**:random search
   與預登記紀律相容(seed 42、cost guard 8× reject-resample、清單隨
   design 凍結)。
3. **sklearn HGB 陷阱**:`max_leaf_nodes` 預設 31 在 depth≥6 時反綁,
   depth 軸要生效必須同抽葉數軸;凍結點實際被 depth=4 綁在 16 葉。
4. **cost_mult 模型(∝ iters × 有效葉數)+ 50k dry-run 校準**
   (ratio 1.33)= 調參預算的可信投影法。
5. posctrl 欄位 retry(tied-column 切點退化 → nan)必須內建,第三/四輪
   教訓在新工具首跑重演(修復後 H01 下 MI=1.0926≈ln3)。

## RL / 前進方向

RL NoGo 不變(根因 A)。監督端 OHLCV 單標的第 **11** 軸(模型容量/
超參數)關閉;六輪「軸關閉」結論效力升級(容量免疫)。唯一 defensible
前進方向維持:**新資料模態(order book L2 / on-chain / cross-asset)
先過離線 oracle-MI gate**;出場擇時復活條件維持收緊版(新資訊源實壓
τ 條件 IQR 或成本 <1bp/RT)。

## 檔案索引

- 凍結設計:[design.md](design.md)(3b50478;搜索空間、H01–H30、
  選擇協定、gate、判定樹、換錨規則)
- 原始數據:[results_inner.tsv](results_inner.tsv)(58 rows)、
  [results_test.tsv](results_test.tsv)(16 rows)、
  [results_null.tsv](results_null.tsv)(20 rows)、
  [results_qdiag.tsv](results_qdiag.tsv)(3 rows)
- 詳報:[reports/gbdt_hgbparam_001.md](reports/gbdt_hgbparam_001.md);
  gate 輸出:[reports/gate_output.md](reports/gate_output.md)
- 前輪:[../btcusdt_1min_gbdt_tte_reg/closure.md](../btcusdt_1min_gbdt_tte_reg/closure.md)(L-TT03)
