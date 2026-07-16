# closure.md — btcusdt_1min_gbdt_tte

**判定:NoGo,K2(統計活、經濟死)。GT1 6/6、GT2 6/6——saga 首次有新標籤軸
通過三重同源控制的統計雙 gate;GT3 0/2,第九次經濟死;campaign 關閉。**
G0 oracle kill switch PASS(依凍結先驗 #2 不構成 GO 證據)。

## 核心結論

### L-TT01:出場時點軸關閉——路徑時點含真實但「不可執行」的獨立成分;r_h 端點 + 路徑時點雙面窮盡,單源 OHLCV 標籤資訊軸整體終局

τ* = 未來窗 W 內 close 極值位置(無條件雙通道、5-bin 序數、c-解耦)對
label-roll null:rank IC 6/6 cell 過(med 0.091–0.137 vs null 0.022–0.046),
**有號 r_W 五分位分層 IC 6/6 過**(med 0.063–0.072 vs null 0.019–0.035)。
post-hoc 三重控制確認獨立成分為真:corr(τ̂, 方向score)=0.80、方向 proxy
單獨拿走未條件 IC 的 ~88%(0.134/0.152)——**L-AL01 的路徑版量化**;但
partial 掉方向 score 與 r_W 後仍 +0.085(≈4× null),分層加密到 20 層不衰減。

**經濟不可執行的機制 = U 型條件分佈下的期望值收縮**:τ* 邊際近反正弦律
(std 20.3、p5–p95 = 1–60),τ̂_score std 僅 2.9(p5–p95 = 24–34)→ 出場
決策與「固定 median 出場」(MARG 臂)每 RT 差 <0.5bps;TAU 臂 E2 全 8 格負
(rt_net −7.6~−10.1),GT3 0/2。IC 是排序讀數,出場需要的是**決策離散度**
——0.085 的獨立排序資訊攤在 U 型條件不確定性上產生不了離散度。**未來任何
「時點/擇時」probe 的統計 gate 必須配 decision-dispersion 讀數(如
τ̂ p5–p95 跨度對 τ* 的覆蓋率),IC 單獨會給假 GO 希望。**

**軸終局語意**:第四輪證明 r_h 端點的類別工程窮盡(L-AL01),本輪證明
路徑時點(端點外唯一標籤資訊面)統計有殘量但經濟歸零且載體(出場離散度)
結構性缺失——**單源 OHLCV 的標籤軸(監督端第九軸)整體關閉**。出場擇時
要復活需 (i) 新資訊源改變條件分佈形狀(壓尖 U 型),或 (ii) 成本結構
<1bp/RT——兩者都是根因 A / 執行域問題,不是標籤工程問題。

### L-TT02(方法學):oracle-exit 上界 = 噪音 selection premium;同源基線先於 gate 凍結;方向才是路徑泛函的預設同源通道

1. **oracle-τ 出場的 E2 恆正不是訊號**:ORACLE rt_net +17.9~+20.3 而
   ORACLE−MARG ≈ +28~+30 bps/RT ≈ 全部 headroom = E[max] ~ σ√(2W/π) 的
   噪音選擇溢價,與可預測性無關(FIXED−MARG ≈ +1 = 真實「時點尺度」效應
   量級)。oracle-exit gate 只能當 kill switch(G0b 用 ORC−FIX 差),
   絕不可當 upside 證據——本輪把 MCTS oracle 教訓(L-MO 系列)落成
   可複用的 G0 模板(零訓練成本、4 min)。
2. **stage-0 label 端同源基線救了 gate**:凍結時先驗猜同源=幅度(|r_W|
   分層),零 fit 基線實測 corr(τ*, 有號 r_W)=±0.70 而 |r_W|≈0——
   **路徑時點泛函的同源通道預設是方向不是幅度**(窗內漲→峰靠後是幾何
   必然)。A1 記名修訂(Stage 1 前、零 peeking、方向=收緊)把 GT2 換成
   有號分層,否則 6/6 的 GT2 會是方向洩漏假 GO。**細分/衍生標籤 probe
   標配:凍結 gate 前必跑 label-side 零 fit 同源 corr 表**(L-AL01 的
   同值檢查是模型端版本,本條是標籤端版本,更早更便宜)。
3. L-AL02 二次複現:5-bin τ 的 label-roll MI null 帶 6/6 全負
   (−0.003~−0.008),rank-based 主判準設計預先免疫,零誤讀。
4. 反正弦律是 time-to-extremum 標籤的正確 null 幾何:RW 模擬 bin 邊際
   [0.112,0.185,0.268,0.324,0.111] 與實際 BTC [0.11,0.20,0.30,0.31,0.08]
   幾乎重合——「τ 分佈長這樣」本身零資訊,bins 設計/餵 RL 前先對此校準。

## 經濟層:第九次「統計活經濟死」

三臂對照(FIXED/MARG/TAU)全負且互差 <1.5bps/RT;h60 FIXED(少換手)
反優於一切擇時臂 = 負 edge 下換手即失血。E2 tim ~0.89–0.98(進場流稠密,
c=10/h30-60 argmax 幾乎每 bar 非 0),出場自由度改變不了「進場無 edge」。

## RL / 前進方向

RL NoGo 不變(根因 A)。監督端 OHLCV 單標的九軸(特徵、切分、成本標籤、
標籤形態、不平衡、表徵 v5、weighting×表徵交互、動作型標籤、**出場時點**)
全部窮盡;標籤資訊面(端點 r_h + 路徑 τ)雙面關閉。唯一 defensible 前進
方向維持:**新資料模態(order book L2 / on-chain / cross-asset)先過
離線 oracle-MI gate**。τ 通道的 +0.085 獨立成分若未來要用,歸宿是監督
工作流的次要特徵(如持倉期間風險調整),不是獨立軸。

## 檔案索引

- 凍結設計:[design.md](design.md)(d6e55fa;A1 修訂 baab943,Stage 1 前)
- 原始數據:[results_stat.tsv](results_stat.tsv)(24 stat cells)、
  [results_econ.tsv](results_econ.tsv)(40 econ rows)、
  [cosource.tsv](cosource.tsv)(16 同源基線)
- 詳報:[reports/gbdt_tte_001.md](reports/gbdt_tte_001.md);
  gate 輸出:[reports/gate_output.md](reports/gate_output.md)
- 前四輪:[../btcusdt_1min_gbdt_3class/closure.md](../btcusdt_1min_gbdt_3class/closure.md)、
  [../btcusdt_1min_gbdt_3class_v5/closure.md](../btcusdt_1min_gbdt_3class_v5/closure.md)、
  [../btcusdt_1min_gbdt_3class_w1v5/closure.md](../btcusdt_1min_gbdt_3class_w1v5/closure.md)、
  [../btcusdt_1min_gbdt_actionlabel/closure.md](../btcusdt_1min_gbdt_actionlabel/closure.md)
