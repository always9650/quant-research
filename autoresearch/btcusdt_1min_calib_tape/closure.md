# btcusdt_1min_calib_tape — closure

**判定:R-CT01(立案,預註冊判定樹第三分支)= calib_pi0.5107 在
maker-chain 部署會計下 G1(部署經濟)+ G2(打敗 R-DC01 E2 基準)全過;
部署首選換為 calib_pi0.5107,R-DC01 保留為唯一 med+mean 雙正載體/備援。
仍不加冕、不可交易宣稱。**

design FROZEN 2026-07-27(813b32f);HGB fits 0/0 如預登記;smoke 錨
T1(test 面叢集 4/4 bit-identical)+ T2(r2 summary 與 m1m4 全
byte-identical)全過(第十度零事故);tape 消費 = E3 單一預註冊具名點
單讀,僅此。

## 一句話

L-TC01 誠實邊界第三條兌現:clu tk10 med₄ −1.48 的「差 ~1.5bps」在
實測成本域(maker-chain 2/6bps)下不存在——calib_pi0.5107 全量 9,398
事件 tape 單讀 **chain_med 4/4 正、med₄ +8.324 > R-DC01 的 +7.481、
chain_mean med₄ +5.385 > +2.651**,兩個 med₄ gate 皆以正差通過,樣本
約 E2 的 2×;但 f1 mean 仍負(−2.112),R-DC01 的「med+mean 4/4 雙正」
性質未被繼承——**選點層的 test 面優勢(L-TC01 方法學遺產)如實轉移到
部署會計層,監督 saga 以一個更大容量的部署首選收尾**。

## 判定依據(closure 數字)

- **具名點**:calib_pi0.5107,τ(π̄)=[0.605, 0.475, 0.645, 0.645]
  (L-TC01 定案,本輪 bit-identical 重導出,零自由度)。
- **E3 母體**:叢集頭 9,840 → 跨日界剔除 442(4.5%)→ 9,398 events /
  264 全事件日(無 cap、無抽樣)。
- **chain_med [+14.369, +3.805, +6.668, +9.980] med₄ +8.324**;
  **chain_mean [+6.242, −2.112, +18.140, +4.528] med₄ +5.385**;
  chain_q1 [−14.4, −21.1, −27.4, −45.1];n_ev [2308, 6684, 117, 289];
  進場排除率 3.5–12.2%;fill 率 ent 0.88–0.97 / exit 0.94–0.97。
- **G1:①✓②✓③✓;G2:① +8.324 > +7.481 ✓、② +5.385 > +2.651 ✓
  → R-CT01 立案**(G2 = label_redesign §7 R1-b ①② 凍結判準逐字)。

## R-CT01(record)

1. **部署首選 = calib_pi0.5107(maker-chain 會計)**:兩個 med₄ 彙總
   皆優於 R-DC01 E2 讀數,且為全量母體(9,398 vs 4,598 cap 抽樣);
   容量 2× 下彙總經濟更好,不是容量換 edge。
2. **R-DC01 不removed**:它仍是唯一 chain_mean 4/4 正(med+mean 雙正)
   的載體;E3 f1 mean −2.112。均值面穩健性要求高的部署(如不能容忍
   單折長期負期望)仍應選 R-DC01;closure 雙報,選擇權留給部署層。
3. **成本域是勝負手,不是統計層翻案**:tau_calib test 面(Close 會計)
   的 mean 面結論(f1 負)在 tape mean 面原樣重現;改變的是成本
   (tk10 的 8bps 叢集單位成本 → 實測 maker-chain 2/6bps + fill 組成)。
   L-TC01 的 NoGo(tk10 壓力臂)與本輪 R-CT01(實測成本域)並立不矛盾:
   前者是成本壓力測試,後者是部署會計實測。

## 誠實邊界

- **f1(MTF 死區折)第八次同型**:chain_med +3.805 過線但 mean −2.112
  ——肥左尾拖累均值依舊,maker-chain 只救回中位數經濟。任何把
  calib_pi0.5107 部署到 f1 型 regime 的宣稱都須帶此註記;「排除 f1」
  仍非合法操作。
- **G2 判準範圍**:本 campaign G2 = §7 R1-b ①②(兩個 med₄ 門檻)逐字;
  §7 原文另有 ③「chain_mean 4/4 > 0」——若套完整四條,E3 敗 ③。
  凍結即凍結(campaign 開題即以 ①② 立 G2),不事後加嚴、也不隱藏:
  此為 R-DC01 保留雙正性質註記的根據(判準演進透明記錄,同 L-TC01
  lesson 4 慣例)。
- **多重性**:本 fold 幾何第三次 tape 消費(E1=R-TH01、E2=R-DC01、
  E3=本點);E3 為單一預註冊具名點、判準先於讀數凍結、無 tape 面選擇。
  多重性風險止於「同一 tape 被三個假說觸碰」,如實記錄。
- **協定不對稱**:E2 讀數帶 50/day cap 抽樣(seed 凍結),E3 全量無 cap
  ——基準比較用的是 E2 凍結 literal(預註冊即如此),cap 差異記錄不重跑。
- **肥左尾未解**:chain_q1 −14 ~ −45(L-TM01 原樣);tail 管理軸已關
  (L-TM01),sizing/風控外掛屬部署工程,不在監督 probe saga 內。
- **fill 模型上界註記沿用 R-L201**:definite-fill 基於 spot aggTrades
  價格穿越,佇列位置未建模;touch-only 帶為上界,bookTicker 面 L-MO19
  不免費結論不變。

## 終局狀態(saga)

監督鏈五面圍死不變(L2 執行、出場 L-XO01、組合 L-PD01、標籤 L-LR01、
選點 L-TC01——各軸關閉判定全部維持)。改變的是**部署層**:存活操作點
從一個變兩個——**部署首選 calib_pi0.5107(R-CT01:med₄ 雙 gate 勝、
容量 2×)、R-DC01 備援(唯一 med+mean 雙正)**。前進選項不變:任何新
訊號宣稱先過離線 oracle-MI gate(≥0.3)再投算力;部署工程(sizing/
風控外掛、live paper-trade 驗證)不屬本 saga、不自動執行。

## 產出物

| 檔 | 內容 |
|---|---|
| `design.md` | FROZEN 設計(E3 單讀、G1/G2、判定樹) |
| `results_e3.tsv` / `results_e3_m1m4.tsv` | E3 summary + per-event 明細 |
| `results_e3_events.tsv` / `results_e3_manifest.tsv` | 事件母體 + 日檔清單 |
| `results_smoke.tsv` | T2 byte-identical 標記 |
| `reports/e3_read.md` | 全數字報告 |
| `tools/feature_diagnostics/gbdt_calibtape_probe.py` | 零 fit 探針(plan/fetch/smoke/read) |
