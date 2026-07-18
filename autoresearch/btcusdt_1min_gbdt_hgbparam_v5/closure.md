# closure.md — btcusdt_1min_gbdt_hgbparam_v5

**判定:NoGo(凍結判定樹字面)。GT-V2 0/4、GT-V1 交互項 ≈ 0、GT-Q 未觸碰;
L-3C03 獲超參數不變性背書(v5 表徵軸雙重終局);交互軸家族第三例 null;
錨不換、監督端排序基準維持 v3-94 + C00(L-HP02)。campaign 關閉。**

本輪為交互項保險絲:第三輪 L-3C03(v5-139 不破 v3-94)是在單一凍結超參數
點上判定的——若 v5 最優工作點系統性偏離(如更強 l2 抵抗維度稀釋),per-fold
Δ 全負可能部分是工作點錯配 artifact。答案:**工作點確實偏移,但天花板不動**。

## 核心結論

### L-HP02(v5 表徵軸雙重終局 + 交互軸第三例 null + 選擇端 curse 帶)

1. **工作點錯配假說否證(GT-V1)**:v5 上 30+6 點 random search 自選 winner
   S36(depth 3 / 11 葉 / l2 69.9,高正則象限)後,v5_tuned 對 v3_C00 的
   配對 Δ 仍全面為負(h60 med −0.00618 / h30 −0.01244,Q1 −0.01494);
   交互項 I_k med −0.00182(fold IQR 0.023,折間翻號)——v5 從調參得到的
   增益不多於 v3(第七輪 −0.00217),兩者皆 null 尺度。**L-3C03 的判定
   對超參數選擇不變**;v5-139 監督端表徵軸自此雙重終局(特徵集軸 ×
   超參數軸兩個方向各自關閉後,交互 cell 亦關)。
2. **「v5 需要不同工作點」為真但無獎勵——高 l2 偏好 = 維度計數效應**:
   v5 fold-0 排序由高 l2 補充臂制霸(S36/S31/S34 前三,l2 27.6–141),
   但 junk 臂(v3-94 + 45 純噪音假欄)排序**完整複現同一偏好**(S31/S36/
   S32 前四)——139 維偏好強 shrinkage 與特徵內容無關,是通用幾何;
   最優工作點移動了,天花板沒動。
3. **junk 對稱選擇協定 = 選擇端 curse 的直接量測(GT-V2 條件 4 的裁決)**:
   零資訊 +45 維讓完整選擇協定製造 inner Δ +0.00450 / test tuned-gain
   +0.00198 的表面增益;v5 的表面調參增益(inner +0.00339 → test
   −0.00030)**低於此帶** → 連「調參在 v5 上有任何真實作用」都不成立。
   此帶(~inner +0.005 / test +0.002)是未來任何「加維度 + 調參」宣稱
   的預設門檻。
4. **GT-Q = L-TT03 第四次確認(完整陰性)**:winner S36 條件 IQR ratio
   0.9635/0.9964 高於 C00 同載體 0.8613/0.9528——高 l2 調參讓 τ 條件
   壓縮更差,τ 條件熵對容量/正則雙向不敏感(第七輪重、本輪輕+強正則,
   四次同向)。C00-on-v5 f0 0.8613(saga 首見 <0.90)經 post-hoc f1
   0.9528 否決兩折確認形——fold-0 特異(與 MTF 死區同折),tte 復活
   條件維持未觸碰。
5. **bit-identical 紀律零事故**:v5 C00 test 8/8 對第三輪 TSV、junk
   重生成 f0 2/2、v3 側 0-fit 引用面 32 cells 讀檔 assert 全過
   (L-3C05 模式四度)。

## 方法學(可複用件)

1. **junk 臂完整對稱選擇協定**:round-3 的 junk 對照臂(固定 kwargs)升級
   為「junk 也走完整 Stage A/B/test」——量測對象從「維度稀釋」擴展到
   「選擇過程在高維下的 curse」;成本實測僅 ~35 min。今後任何
   「加特徵 × 調參」交互 probe 的標配。
2. **0-fit 引用面 + 讀檔 assert**:v3 側(C00 + H22)與 junk C00 folds 1–3
   全程引用前輪 TSV,literal 凍結在 probe 內、smoke 逐 cell assert——
   跨輪配對比較的零成本且防 TSV 漂移的模式。
3. **跨載體配對 Δ-null**:null 帶對齊 gate 的實際比較對象((v5 X, winner
   kwargs) vs (v3 X, C00 kwargs)),帶寬 ±0.038(同載體配對 ±0.02 的
   ~2 倍,兩臂模型不確定性不相消,詮釋時須知)。
4. **fold-0 排序穩定性讀數**(Spearman fold0 vs fold1–3)實證 MTF 死區
   caveat:v5 +0.524 vs junk +1.000——caveat 是 v5/MTF 特有非協定問題;
   凡 v5 載體上做 fold-0 選擇的未來 probe 沿用此讀數。
5. 補充臂(帶種子第二採樣器 + literal 凍結)與主清單共存時,交互/配對
   讀數限定共享子集、補充臂只進 winner 選擇——多重比較面控制的模板。

## RL / 前進方向

RL NoGo 不變(根因 A)。監督端 OHLCV 單標的第 **12** 軸(超參數 × 特徵集
交互)關閉;v5-139 在監督端的所有消費路徑(直接、weighting 交互、超參數
交互)皆閉。唯一 defensible 前進方向維持:**新資料模態(order book L2 /
on-chain / cross-asset)先過離線 oracle-MI gate**;出場擇時復活條件維持
收緊版(新資訊源實壓 τ 條件 IQR 兩折同向 + 經濟 <1bp/RT)。

## 檔案索引

- 凍結設計:[design.md](design.md)(6e89f19;搜索空間、S31–S36、對稱協定、
  GT-V2/V1/Q、判定樹、換錨規則)
- 原始數據:[results_inner.tsv](results_inner.tsv)(128 rows)、
  [results_test.tsv](results_test.tsv)(26 rows)、
  [results_null.tsv](results_null.tsv)(20 rows)、
  [results_qdiag.tsv](results_qdiag.tsv)(4 rows,含 post-hoc C00 f1)
- 詳報:[reports/gbdt_hgbparam_v5_001.md](reports/gbdt_hgbparam_v5_001.md);
  gate 輸出:[reports/gate_output.md](reports/gate_output.md)
- 前輪:[../btcusdt_1min_gbdt_hgbparam/closure.md](../btcusdt_1min_gbdt_hgbparam/closure.md)(L-HP01)、
  [../btcusdt_1min_gbdt_3class_v5/closure.md](../btcusdt_1min_gbdt_3class_v5/closure.md)(L-3C03)
