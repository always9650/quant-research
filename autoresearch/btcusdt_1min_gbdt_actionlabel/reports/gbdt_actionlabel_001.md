# gbdt_actionlabel_001 — 動作型標籤（4C/5C 平倉類）× 特徵集 probe 詳報

**判定：0/16 GO。G1+G2 0/16、G3 0/16、E2 follow-up trigger 未觸發；
GX 機械通過 16/16 但經交叉檢驗判為 null 校準假象 + 進場資訊重推導
（見 §3,本輪最重要發現）。Kill pointer 依凍結規則落 K2,誠實語意為 K1
（出場與進場同源）。**

設計:[../design.md](../design.md)(FROZEN 2026-07-16,未事後修改)。
原始數據:[../results.tsv](../results.tsv)(144 cells:4CV3/5CV3 各 48、
4CV5/5CV5 各 16、3CV3 backfill 16)。gate 原始輸出:
[gate_output.md](gate_output.md)。

## 1. 統計 gate(G1/G2):細分標籤不增判別力,反而輕微稀釋

主 score(P(+2)−P(−2),與 3C 逐折同構)對同 pv 3C baseline 的 per-fold
配對差,**16/16 cell 的 Q1 < 0**;median 差多數為負(4CV3 h1 −0.0022、
5CV5 h1 −0.0101 最大;唯一正 median 的 4 cell 皆 ≤ +0.0019 ≪ 折間 IQR)。
L-3C01 的 robust-label 增益**在 3 bins 已飽和**:更細的 r_h 量化把
softmax 質量攤到內圈類,進場通道判別力只稀釋不增益。v5 面(4CV5/5CV5)
劣化更明顯(h1 dQ1 −0.012/−0.011),與 L-3C03 稀釋效應一致。

## 2. 經濟 gate(G3 = E2)與 operating point:第八次經濟層死

- **close_pred_frac 15/16 cell median < 0.5%**(5C 全 8 cell 為 0.000;
  唯一例外 4CV5/h5 = 0.9%)——自然分佈下 argmax 幾乎從不選出場類,
  design §5.3 的 operating-point sanity 全面觸發:**E2 與 3C hysteresis
  機械等價,「顯式出場自由度」在 argmax 層根本沒被使用**
- E2 median net 16/16 負(−17k ~ −160k total bps);**結構性改善 0/16**
  (tim 只有 4CV5/h1 −24% 一格顯著下降,但其 rt_net −9.13 vs 3C −6.10
  更差,不滿足雙條件);e2_rt_net 全網格 −7.9 ~ −10.5 bps/round-trip,
  每筆 round-trip 固定輸 ~8-10bps = 成本結構未被出場類改變
- argmax 橋接讀數 −8.4 ~ −9.5 bps,與 3C baseline(−8.3 ~ −9.4)同分佈;
  follow-up trigger(E2 median > 0)無任何 cell 觸發,前兩輪邊界格降級
  的判斷再獲支持

## 3. GX(出場通道):16/16 機械 PASS 的解剖——本輪核心發現

凍結判準 mi_lb_X median > x_null_p95 在 16/16 通過,但兩層交叉檢驗
顯示這**不是出場資訊存在的證據**:

### 3.1 null 校準不對稱假象(h≥5 全部)

x_null_p95 全為**負值**(−0.002 ~ −0.013):fast-HGB null 模型
miscalibration 使 binary BA bound 的 CE > H。h≥5 的觀測 mi_lb_X 同樣
為負(−0.0008 ~ −0.005),「負值贏過更負的 null」= 條件機率
P(X|inner) 比亂滾標籤的 fast 模型校準得好一點,零出場資訊內容。
**方法學教訓(L-AL02)**:binary 通道 MI 的 label-roll null 帶在
fast/full 容量不對稱下會系統性給出負 p95;此類 gate 遇「負 vs 負」
必須以 rank-based AUC 交叉裁決,或 null 改用同容量模型。

### 3.2 h=1 的正 MI = 3C(c/2) 進場資訊重推導(決定性證據)

h=1 是唯一 mi_lb_X median 為正的 horizon(+0.008 ~ +0.009),但:

- **逐折同值鐵證**:ε=c/2 使 5C(c=10) 的內切點 = 3C(c=5) 的外切點。
  5CV3/h1/c10 的 score_ic_full 四折 **[+0.1509, +0.1024, +0.0712,
  +0.0406]** vs 3C W0/h1/**c=5** 的 score_ic **[+0.1521, +0.1024,
  +0.0712, +0.0377]**——f1/f2 到小數第 4 位完全相同。「出場資訊」
  就是同一 r_h 在更低門檻的門檻化,前輪 grid 已測過,零新內容
- mi_lb_X h=1 跨折翻號(V3: −,+,+,+;V5: +,+,+,−),auc_cl min 折
  貼 0.48-0.50,不具跨折一致性
- auc_cl 全網格 0.53-0.58(c=20/h1 0.66-0.67)> 0.5 = 出場 bin 對
  同一 score 的量化可分性,隨 band 寬度單調,非獨立通道

### 3.3 Q-B:5C 出場方向通道同源

mi_lb_XD 只在 h1/h5 微正(+0.008/+0.004,h≥30 轉負);score_ic_full
對主 score 的增量集中 h1(+0.012/+0.018)且如 §3.2 所示 = c=5 資訊。
4C vs 5C(方向無關 vs 感知)無實質差異——出場類方向資訊與進場方向
資訊同一來源。

## 4. c 面 dose-response(v3,非 gate)

c=20 時內圈 band(10,20] 質量大增,mi_lb_X 轉正(h1 +0.011、h5
+0.004)且 x_null_p95 收斂到 −0.002——但 sic 對 3C baseline(含本輪
3CV3 backfill)仍 16/16 打平(Δmedian ≤ 0.001),E2 全負(−2.4k ~
−115k)。band 越寬「出場可分性」越好看,判別力與經濟照樣不動,
與 §3 的重推導解釋一致。

## 5. Null / posctrl(過門檻,解讀有效)

- posctrl K-quantile 洩漏收回:4C median 1.372-1.386(ln4=1.386,
  99%+)、5C 1.568-1.609(ln5=1.609)、3CV3 c20 ≈ ln3——K 類 probe
  power 成立,`--posctrl-strict` 模板延伸到 K 類無缺口
- sic_null_p95 0.008-0.030,觀測 sic 0.06-0.13 全面在外 → 進場通道
  訊號真實(與前三輪一致,非本輪爭點)
- mi_null_p95(K 類全通道)−0.017 ~ −0.087,同樣負值,詮釋同 §3.1

## 6. 先驗預測驗證

1. 「出場資訊與進場同源(同一 r_h 門檻化),判別力增量 ≈ 0」——**成立**,
   且以逐折同值的形式得到比預期更強的證明(§3.2)
2. 「E2 tim 機械性下降但 net 不轉正」——**半成立**:tim 幾乎沒降
   (argmax 從不出場,15/16 < 0.5%),net 16/16 負;經濟八連敗
3. 高維假象(L-3C03)在 v5 面複現:4CV5/5CV5 的 G1 劣化最深

## 7. Lessons

- **L-AL01(軸關閉)**:動作型標籤軸(3C 以外的 r_h 量化細分,含顯式
  平倉類)監督端關閉。robust-label 效應在 3 bins 飽和;任何 r_h 單源
  標籤的「新類別」都是既有門檻資訊的重排,模型 argmax 在自然分佈下
  也不會使用少數內圈類。出場時機若要成為真研究軸,必須來自 r_h 以外
  的資訊源(路徑/波動狀態/微結構),而那撞上根因 A
- **L-AL02(方法學)**:binary 通道 MI 的 label-roll null(fast 容量)
  會給負 p95;「觀測負值 > null 負值」不可讀為訊號,gate 設計時
  MI 類判準必須配 rank-based AUC 或同容量 null

## 8. 檔案

- [../design.md](../design.md)(凍結設計)
- [../results.tsv](../results.tsv)(144 cells,44 欄含 AL 擴充)
- [gate_output.md](gate_output.md)(gate 工具原始輸出)
- 工具:`tools/feature_diagnostics/gbdt_3class_probe.py`(--label-form,
  flag-gated,預設路徑實測 byte-identical)、`gbdt_actionlabel_gate.py`
