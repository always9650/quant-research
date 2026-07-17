# closure.md — btcusdt_1min_gbdt_tte_reg

**判定:NoGo,K2b(凍結判定樹字面)。GT1 18/18、GT2(雙分層)18/18、
GT-D 1/18(貼線)、GT3 0/8——第十次經濟死;L-TT01 軸關閉判定不推翻,
機制段精修(L-TT03)。campaign 關閉。**

本輪為用戶指示對 L-TT01 已關閉軸的定向重開(否證性 probe):檢驗第五輪
期望值收縮是否源於「標籤形態(序數→期望值消費)/通道結構(雙通道)」
的設計選擇。答案:**不是**——收縮的第一性來源是條件分佈本身高熵,
loss 幾何只能有限撬動,經濟死因另有其主(根因 A)。

## 核心結論

### L-TT01 二次確認 + 機制精修(K2b)

1. **標籤形態假說否證(squared 面)**:L2 回歸 τ̂ span ratio =
   **0.170–0.171 = 第五輪序數期望值 score 的 0.17 精確複製**——序數
   分類 vs 連續回歸在均值幾何下同構,連數值都重合。c-過濾(|r_W|>10bps,
   coverage 0.69–0.77)也**沒有**打開離散度(歸因預登記 §0 先驗 5:
   squared-filtered ≈ round-5 unfiltered → 增益全歸 loss 形態)。
2. **L-TT03(新 lesson,loss 幾何):條件中位數比條件均值離散 ×1.3–1.9
   (9/9 配對 cell 系統性成立),但離散度天花板被「條件分佈≈邊際分佈」
   封死**:quantile 診斷 predicted IQR p50 = 0.667 vs 邊際 IQR 0.700
   (95%,frac<half=0.2%)——特徵沒有壓縮 τ 的條件不確定性,median
   回歸只是把同一坨高熵質量的讀出點從均值換成中位數。18 cells 僅
   1 個貼線過 GT-D(v5/W60/τ₊/abs 0.414 vs 門檻 0.4),且該 cell 的
   TAU 臂照樣 −8.76 rt。**離散度過門檻 ≠ GO;GT-D 是必要非充分。**
3. **通道結構答案(single τ_u 面)**:方向不可知的「主導極值鐘」
   τ_u = argmax|C[t+k]−C[t]| 統計上同樣活(GT1/GT2 全過,同源翻面:
   corr(τ_u,|r_W|)≈+0.46、與有號 r_W≈0——路徑泛函去掉側配後同源通道
   從方向翻成幅度,cosource 預測命中),**但 oracle 上界坍掉**:
   ORACLE_single W60 +3.81 vs ORACLE_dual +17.89、W30 直接翻負(−2.11,
   G0a fail 該面預先出局)。**side-matching(=方向資訊)承載了出場擇時
   headroom 的大宗——出場軸的「經濟上界」本身就是 L-AL01 家族的方向
   重推導,不是時點資訊。**
4. **第十次經濟死**:8 個 TAU 臂 rt_net −8.4~−9.7;TAU−MARG 每 RT
   |差| ≤ 0.7bps(absolute 臂略優 +0.2~+0.7bps = 離散度 ×1.8 兌換出的
   全部經濟,量級與 L-TT01 算術一致);TAU−FIXED Q1 全負,結構讀數亦無。

### 統計層第三次全活(記錄)

rank IC med 0.082–0.156 vs null 0.024–0.050(18/18);**雙分層 GT2
(有號 r_W + |r_W| 五分位並取,較第五輪 A1 更嚴)18/18**。τ 通道的
獨立成分(第五輪 partial IC +0.085)在回歸重編碼、c-過濾、單通道
重定義下全部存活——這條資訊是真的,也依舊只值 <1bps/RT。歸宿不變:
監督工作流次要特徵,不是獨立軸。

## 方法學(可複用件)

1. **posctrl_reg 雙讀數模板**(回歸 probe 標配):strict 隨機特徵 +
   洩漏列 rank(y)+ε,rank IC ≥0.5 **且** span ratio ≥0.5——後者證明
   GT-D 讀數在訊號存在時打得開,GT-D fail 才可歸因訊號(第五輪缺的
   power check)。本輪 4/4 過(ic 0.72、span 0.77–0.90)。
2. **quantile 對(q25/q75)= 條件熵直接量測**,2 fits 就把「高熵是
   標籤性質還是讀出 artifact」定案——比任何間接推理便宜。時點/擇時
   probe 建議標配。
3. **label-roll null 的遮罩聯動**:條件標籤(樣本過濾)滾 null 時
   標籤與過濾遮罩必須同 offset 平移,否則 null 破壞標籤-遮罩對應。
4. c-過濾=幅度事件條件化,與方向條件化(第五輪否決)區分清楚後是
   合法設計;但實測對條件分佈壓尖無效(τ 高熵不在平坦窗)。
5. G0 per-(structure, W) 拆組 kill switch:單面上界死(single/W30)
   不連坐,拆組讓「側配 headroom 分解」(Q-E)零成本浮出。

## RL / 前進方向

RL NoGo 不變(根因 A)。監督端 OHLCV 單標的**第十軸**(出場時點×
標籤形態/通道結構交互)關閉;r_h 端點 + 路徑時點 + 回歸重編碼三面
窮盡。唯一 defensible 前進方向維持:**新資料模態(order book L2 /
on-chain / cross-asset)先過離線 oracle-MI gate**。出場擇時復活條件
收緊為:新資訊源必須實際壓縮 τ 的條件 IQR(qdiag 可直接驗,門檻:
predicted IQR ≪ 邊際 IQR),或成本 <1bp/RT。

## 檔案索引

- 凍結設計:[design.md](design.md)(b41bcf2,含 c-過濾與判定樹預登記)
- 原始數據:[results_stat.tsv](results_stat.tsv)(72 rows)、
  [results_econ.tsv](results_econ.tsv)(200 rows)、
  [cosource.tsv](cosource.tsv)、[results_qdiag.tsv](results_qdiag.tsv)
- 詳報:[reports/gbdt_tte_reg_001.md](reports/gbdt_tte_reg_001.md);
  gate 輸出:[reports/gate_output.md](reports/gate_output.md)
- 前輪:[../btcusdt_1min_gbdt_tte/closure.md](../btcusdt_1min_gbdt_tte/closure.md)(L-TT01/02)
