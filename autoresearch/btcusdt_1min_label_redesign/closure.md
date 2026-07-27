# btcusdt_1min_label_redesign — closure

**判定:NoGo(L-LR01,預註冊判定樹分支一)= 標籤層進場母體重設計在 v3-94/HGB
觀測下不可轉移——heldout med₄ +19.17 的冠軍在 test 面容量崩(n_clu 38/36 < 50
於 2/4 折)且 f1 均值轉負(−1.21);R1-a 敗即終局,tape/競爭檢定零消費,
R-DC01 維持 tape 基線不動。**

design FROZEN 2026-07-27(裁決點 A–M 用戶確認);fits 46/46 如預登記;
test 面消費 = 單一具名冠軍 battery + ±一格鄰點 + insample 同框臂,僅此。

## 一句話

把「方向先錯、熬過波動、h60 僥倖為正」的型態 (a)(實測佔 R-TH01 進場母體
29–38%,`results_bridge.tsv`)在標籤層用 SL barrier 殺掉、用 hysteresis 壓制
型態 (c) 之後,「乾淨」進場母體的選點在 heldout 面漂亮(med₄ +19.17)、在
test 面死(容量崩 + 均值轉負)——(a) 型混雜是**事實**但不是**可移除的損耗**;
標籤重定義只是重新切分同一塊不可分離的機率質量(L-3C05 的標籤層版本)。

## 判定依據(closure 數字)

- **冠軍**:tb1.5x1.5_cu0_uw1 k=3(對稱 1.5σ√60 barrier、CUSUM OFF、
  uniqueness on、hysteresis 3),τ*=[0.680, 0.480, 0.600, 0.580]。
- **test τ* 單點**:net_clu@mk2 [NaN(38), −1.21(2125), NaN(36), +7.85(237)];
  Q1 −22.89 / −41.45;R1-a ①③ 雙 FAIL(④ 鄰點方向不一致)。
- **insample 同框臂**:f1 +27.53 / f3 +61.09 vs test −1.21 / +7.85——
  in-sample 選標籤族會加冕 +60bps 級假黃金(三面協定的標籤層確認)。
- **Phase 0(零 fit)**:τ* spread 0.220 → 校準座標 π* spread 0.096(≥0.05
  預註冊線)——τ* 折間不穩定**非主要**校準漂移;但 f1–f3 π* 聚 [0.494,0.525]
  (spread 0.031 ≈ 純漂移)、f0 真離群(π* 0.590);單一校準門檻 π̄=0.511
  四折 heldout net 全正 [+5.59,+11.38,+19.42,+32.73] 但容量重分配 10×。

## L-LR01(lesson)

1. **標籤軸(triple-barrier/CUSUM/uniqueness/hysteresis)對 v3-94+HGB 關閉**:
   路徑感知標籤在 heldout 面製造 +19bps 級改善、test 面歸零——是選擇層
   多重性(30 config × 3 k × 12 τ)吃掉 heldout 自由度,不是可轉移 edge。
2. **CUSUM event 抽樣(訓練/部署同框)只砍容量不加 edge**:Stage A top-4
   全為 OFF 臂;uniqueness 加權中性。
3. **hysteresis k 是 heldout 過擬合磁鐵**:30 config 的 best-k 系統性落在
   k=3,test 面 n_clu 崩至 38/36——連續確認條款把叢集切碎,對薄容量折致命。
4. **型態 (a) 橋接教訓**:目視審計看到的母體混雜(29–38% SL-first)是真的,
   但「殺掉壞型態→留下好母體」的因果推論不成立;混雜型態與 alpha 型態
   共享同一機率質量,標籤層不可分離(對照 L-XO01:出場層同樣不可分離)。
5. **方法學沉澱**:(i) 標籤族選擇必須配 test 單讀 + 容量地板——n_clu floor
   50 在本輪兩折擋下假加冕;(ii) insample 面永久只當偏置對照臂的紀律再次
   自我證明(Δ+29~+53bps);(iii) t9 叢集定義(sgn-agnostic)與同向 run 語意
   的分歧已量化(僅 f1 +27/6231),未來 hysteresis 類會計以此為對照錨。

## 誠實邊界

- Stage A 領先者 tb2x1_cu0_uw0(fold0 +27.90)死於 f2 選點不存在——
  不對稱緊 SL 臂未被完整探索(f2 是 MTF 死區折,歷史上最難);本輪不救活。
- 競爭檢定/tape 未跑:判定樹 R1-a 敗即終局;若未來另有標籤族過 R1-a,
  R1-b/c 判準與 L-PD01 模板已在 design §7 凍結可直接用。
- Phase 0 的「單一校準門檻四折全正」是 heldout 面讀數,未經 test 驗證;
  若要立案「isotonic 校準 τ 選點」需新 campaign 走完整三面協定。

## 條件式後續(不立案)

R2(exit_oracle 重跑)/ R3(sizing 序列性)/ R4(oracle-MI gate)之前置
條件(R1 加冕)未達成,全部不立案。監督端前進選項維持 saga 總表結論:
L2 執行裁決已完(R-L201)、出場軸死(L-XO01)、組合層關(L-PD01)、
**標籤層關(L-LR01,本輪)**——v3-94/HGB 監督式 probe 鏈至此四面圍死,
唯一存活操作點 = R-DC01(maker-chain med+mean 雙正)。

## 產出物

| 檔 | 內容 |
|---|---|
| `design.md` | FROZEN 設計(裁決點 A–M、R1 判準、46-fit 預算) |
| `results_phase0_calib.tsv` + `reports/phase0_calibration.md` | Phase 0 校準讀數 |
| `results_stageA.tsv` / `results_heldout.tsv` / `champion.json` | 篩選與冠軍命名 |
| `results_test.tsv` | 冠軍 test 單讀(星點+鄰點+insample 臂) |
| `results_bridge.tsv` | 型態 (a) 橋接讀數 |
| `reports/phase1_report.md` | 全數字報告 |
| `tools/feature_diagnostics/gbdt_labelcalib_probe.py` | Phase 0 探針(可重用 isotonic 三面模板) |
| `tools/feature_diagnostics/gbdt_labelredesign_probe.py` | 標籤引擎 + smoke 錨 + hysteresis 會計(可重用) |
