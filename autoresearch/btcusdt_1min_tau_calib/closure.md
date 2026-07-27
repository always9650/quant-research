# btcusdt_1min_tau_calib — closure

**判定:NoGo(L-TC01,預註冊判定樹分支一)= isotonic 校準單一門檻
calib_pi0.5107 在 test 面敗於 R1-a②(net_clu@tk10 med₄ −1.48 < 0);
依凍結判定樹不立案、不回頭換 π̄,R1-b tape 零消費,R-DC01 維持唯一存活。**

design FROZEN 2026-07-27(dcb8bb8);HGB fits 0/0 如預登記;smoke 錨
S1–S5 全 bit-identical(第九度零事故);test 面消費 = 單一具名點
battery + π̄±δ 鄰點 + insample 同框臂,僅此。

## 一句話

把 R-TH01 的 per-fold τ* 選點換成零自由度單一校準門檻 π̄=0.5107 之後,
test 面 maker 域**全維度變好**(clu med₄ +0.795→+6.53、Q1₄ −1.58→+3.73、
bar med₄ +10.43→+15.32、正折 2/4→3/4、容量地板 4/4 過)——但 taker 壓力臂
(叢集單位 tk10)med₄ 仍 −1.48,凍結判準即敗:**校準修的是選點自由度,
修不了成本域結構**;監督鏈第五面(選點層)以「更好但仍不夠」關閉。

## 判定依據(closure 數字)

- **冠軍**:calib_pi0.5107,τ(π̄)=[0.605, 0.475, 0.645, 0.645](零自由度,
  Phase 0 已定案,本輪 bit-identical 重導出)。
- **test 星點**:net_clu@mk2 [+7.48, −1.79, +17.40, +5.57],Q1₄ +3.73,
  med₄ +6.53;net_clu@tk10 med₄ **−1.48**;n_clu [2401, 7024, 117, 298];
  bar@mk2 [+13.52, −1.10, +29.65, +17.13]。
- **R1-a:①✓ ②✗ ③✓ ④✓ → 敗**;R1-a′(≥ R-TH01 +0.795)以 +6.53 過。
- **鄰點**:π 空間 π̄±0.005 多數折落同一 P_GRID 點(isotonic 平台,design
  預先合法化);τ 空間 ±0.005 med₄ +5.19 / +7.26 同號——不貼懸崖。
- **insample 臂**:同一點 [+22.48, +13.64, +50.56, +77.22],Δ(ins−test)
  +15~+72 bps——零自由度選點也擋不住 insample 面虛報(三面紀律第三度自證)。
- **預註冊兩問**:(i) f1 仍負(−1.79,τ(π̄)≈τ*);(ii) f0 容量 20×
  (342→6,949)攤薄至 +7.48 但穩正、未死。

## L-TC01(lesson)

1. **選點層軸關閉,但方向與前四面相反**:這不是 heldout→test 泛化破裂
   (那是 L-LR01/L-XD01 的死法),而是「泛化改善、經濟門檻不變」——
   零自由度校準門檻是 saga 首個在 test 面優於 per-fold heldout 選點的
   選點規則;per-fold τ* 的折間自由度在 test 面是負資產,π 座標把它收掉。
   未來任何 τ 選點宣稱應繼承單一校準門檻,而非 per-fold 選點。
2. **校準修不了成本域**:maker 域(mk2)四條全過、taker 域(tk10)死——
   與 R-L201(僅 maker-chain 存活)、R-DC01(tk10 comb −0.56)同構。
   選點規則再優化,gross per cluster ~+8.5bps 的天花板不動,taker 10bps
   成本就是打不平;此為訊號層天花板,非選點層可解。
3. **isotonic 平台效應**:π 空間 ±δ 鄰點多數折映回同一 τ(平台),鄰點
   檢定需配 τ 空間描述臂才有內容——本輪雙臂同號,通過為實。
4. **判準演進的透明記錄**:R1-a② 用叢集單位 tk10(= mk2 − 8),比 R-TH01
   GT-F′ 的 bar 面 tk10 嚴;若套 GT-F′ 原四條本點 4/4 過。凍結不事後改,
   NoGo 維持;但這條差異說明 L-TC01 的「敗」是壓力判準升級後的敗,
   不推翻「校準選點優於 per-fold 選點」的方法學事實。

## 誠實邊界

- π̄ 僅驗證了一個點(0.5107 = Phase 0 median π*);「單一校準門檻」族的
  其他成員(mean π*、逐折收縮等)未探索——heldout 面已消費完,本 saga 內
  不得再探;此為方法學遺產,不是重開理由。
- f1(MTF 死區折)第六次同型出現:任何 pool 全折的宣稱都被 f1 拖 med/Q1;
  「排除 f1」不是本 campaign 合法操作(事後選擇),僅記錄。
- clu tk10 med₄ −1.48 距 0 僅 ~1.5bps:若未來執行面證明叢集單位成本
  < 8bps(如 R-L201 maker-chain 實測 2/6bps),此點的部署經濟另計——
  但那是 tape 面問題,本輪 R1-b 依樹零消費,不越界宣稱。

## 終局狀態(saga)

監督鏈五面圍死:L2 執行(R-L201 已裁決)、出場(L-XO01)、組合(L-PD01)、
標籤(L-LR01)、**選點(L-TC01,本輪)**。唯一存活操作點 = R-DC01
(maker-chain med+mean 雙正)。前進選項不變:新資料模態先過離線
oracle-MI gate(≥0.3)再投任何算力。

## 產出物

| 檔 | 內容 |
|---|---|
| `design.md` | FROZEN 設計(零自由度預註冊、R1 判準、判定樹) |
| `results_test.tsv` / `results_insample.tsv` | test 單讀 + 三面偏置臂 |
| `reports/test_read.md` | 全數字報告 |
| `tools/feature_diagnostics/gbdt_taucalib_probe.py` | 零 fit 探針(smoke 錨 + battery 消費模板) |
