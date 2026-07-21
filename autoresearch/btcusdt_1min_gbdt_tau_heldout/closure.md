# closure.md — btcusdt_1min_gbdt_tau_heldout(gbdt 監督 probe 第十一輪,2026-07-21 結案)

**判定:R-TH01(記錄件/立案)= 持出段選點可部署,GT-F′ 4/4 PASS
——saga 首次部署誠實選點 gate 通過;R-TQ01 operating point 定義
升級為(inner-val 選點,p_side 絕對座標);L-XD02 未觸發。**
design FROZEN 2026-07-21(commit 6805fd8,裁決點 A–J 全預設);
新 fits 僅 8;bit-identical 錨四組全過(第八度零事故)。

## 1. 一句話

L-XD01 的處方(選點段與 fit 零重疊)有效:inner-val(= 第十輪
train-tail 同段 bars,fit 樣本改為 inner-train 343,560)選出的
τ* = [0.700, 0.480, 0.620, 0.600] 在 test 面 bar 會計下 Q1 +4.53
/tk10 med +2.43/容量全過/鄰點同號——「train 側經濟門檻」的誠實
答案是 **held-out 面 med≥+10bps @ τ≈0.600**(test 事後真值 0.620,
差一格),而 in-sample 面虛報的 0.450 差 4 格;同段配對直測出
in-sample 偏置 +8.79→+63bps 隨門檻單調放大——L-XD01 偏置首個
逐點刻度。

## 2. R-TH01 立案內容與三個誠實邊界

**立案**:v3_C00 凍結錨 × h60 × p_side × 選點規則 literal
(min{τ: inner-val net@mk2 ≥+10bps 且 n≥200})× bar 會計 maker2。
τ* 單點 test:net@mk2 [+30.62, −1.29, +14.39, +6.47] Q1 +4.53;
tk10 med +2.43;n [342, 29871, 523, 2510];鄰點 lo/hi med
+7.40/+6.87 同號(貼懸崖排除)。

**邊界(全部入 R-TH01 附註,後續驗證必讀)**:
1. **映射誤差貼線**:med|E| 0.075 vs held-out 折間 IQR 0.070,
   形式上 LARGE(L-XD02 觸發式限定 fail 分支,PASS 下記錄)。
   誤差主源 = f1:held-out curve 自 0.480 單調 ≥+10,test 卻
   0.400–0.620 全負、0.650 才 +17.75——**held-out 化修 fit 重疊
   偏置,修不了 fold 間 regime 差異**;立案是組合層(Q1/med)
   保證,不是逐折保證。
2. **叢集去重會計 2/4 折正**:τ* 點 net_clu@mk2 [+24.72, −1.45,
   −1.97, +3.04] Q1 −1.58。部署單位(一叢集一單)下立案強度
   顯著減弱;與 R-XD01 出場腿同族 = bar 會計與可交易之間的縫隙
   屬執行層,L2 裁決。
3. **f1 不可預示**:選點承諾 [+13.06, +11.67, +14.05, +12.38] →
   test 實現 [+30.62, **−1.29**, +14.39, +6.47];f1 τ* 塌到 0.480
   (26k bars)且其 test 面 τ† 0.650 全網格最深。MTF 死區折
   (L-TQ01/L-HP02 世系)第五次同型出現。

## 3. Phase 1 主命題數字(描述性,無論 gate 都成立)

| face | med≥+10 最小 τ | τ† per fold |
|---|---|---|
| heldout | **0.600** | 0.700/0.480/0.620/0.600 |
| insample | 0.450(幻覺) | 0.480/0.400/0.450/0.400 |
| test | 0.620 | 0.600/0.650/0.600/0.650 |

- in-sample 偏置(同段 bars 配對 Δ,4 折 med):τ0.400 +8.79 →
  τ0.700 +63.10 bps,單調放大;h30 同型 +6.64→+52.44。
- **方法學定論:三面同框協定(heldout/insample/test)= 未來任何
  「部署時選 τ」宣稱的標準模板**;in-sample 面永久只當偏置量測
  對照臂,不當選點來源。
- h30 transfer:τ*₍h30₎ → test [+12.92, −0.07, +24.62, +9.96]
  3/4 正,與 h60 同構(記錄)。

## 4. 幾何紅利與資產

- **inner-val ≡ 第十輪 train-tail 同段**(343,560+1,440+115,000
  = 460,000)→ heldout/insample 逐 bar 配對,偏置量測零混淆;
  `pos_iv == pos_tr` 8/8 assert 為證。
- npz 8 件補 `p_iv/r_iv/pos_iv` → **三面 p 流齊備**,未來選點/
  校準研究零 fit(消費 `autoresearch/btcusdt_1min_gbdt_topq/preds/`)。
- h30 inner score_ic 新錨 [+0.12857, +0.12195, +0.12614, +0.06176]
  (`results_inner_h30.tsv`;第七輪僅 h60 調參,h30 首 fit)。
- 工具:`gbdt_tauheldout_probe.py`(3 stages)+
  `gbdt_tauheldout_gate.py`;battery/座標函式全部 import 第十輪
  凍結工具零改動。

## 5. 狀態與下一步

- **R-TQ01 + R-TH01**:訊號層凍結錨的 maker 域深尾,現在有了
  部署誠實的 operating point 選法;仍**不加冕、不可交易宣稱**——
  剩餘不確定性全部在執行層:出場腿計價(R-XD01 L2 規格書)+
  叢集去重單位弱化(本輪 §2.2)。
- RL/sizing/已關 13 軸不重開;L-XD01(train-tail 面)不因本輪
  復活——本輪正是其處方,兩者並立。
- **唯一前進**:(a) L2 執行裁決案(裁決對象 = v3_C00 凍結錨
  + R-TH01 選點,出場時刻 bid/ask 優先、aggTrades 免費可先行,
  一併裁決去重單位);(b) 新資料模態過離線 oracle-MI gate。
