# exit_oracle 報告 — 出場自由度 oracle 預檢（2026-07-21）

design FROZEN commit bda09a3（裁決點 A–L 全預設，含 K1）；
code commit b117e2d（smoke 6/6 全過）；results commit 580de18。
零 fit 零訓練；全程 numpy，計算 <5 分鐘。

## 1. 判定：出場軸紙上死（前置 guard 觸發）→ RL 第三度 NoGo，零算力結案

```
guard:  U60 樂觀格 ORACLE premium med₄ +34.51 ≤ vol-matched null p95 +37.26 → DEAD
        （real 落在 null 分佈 p50 +34.32 正中；悲觀格 +30.79 甚至 < p50 +30.84）
主 gate:cond1 min(G)=+30.79 > B_w=3.72 PASS;cond2 G > null gap p95 FAIL
rule 分支:rule_best[U60]=ts60(=frozen 自身,premium≡0)→ 無基線升級
```

完美事後出場（知道未來 60 bar 全部 OHLC 的 argmax 出場）相對 frozen
（h60 Close 出場）的 premium，被「同容量、同 vol 分佈、off-signal 隨機
叢集」的 null 帶**完全吸收**——訊號叢集內的出場自由度全部是波動窗
noise selection premium（L-TT01 機制），不含任何叢集特定資訊。

## 2. 四讀數數字

### 讀數 1：ORACLE_max（B 面，per-fold premium med → med₄）

| universe | grid | f0 | f1 | f2 | f3 | med₄ |
|---|---|---|---|---|---|---|
| U60 | opt | +35.83 | +38.22 | +24.11 | +33.19 | **+34.51** |
| U60 | pess | +31.11 | +33.60 | +21.62 | +30.46 | **+30.79** |
| U240 | opt | — | — | — | — | +68.45 |

**√W 縮放證據**：+34.51 × √(240/60) = 69.0 ≈ U240 實測 +68.45——
premium 隨窗寬按 E[max]~σ√(2W/π) 精確縮放，純噪音幾何。
frozen 絕對值（B 面 opt mk2 med）[+11.23, +14.76, +17.13, +5.77]；
oracle 絕對值 [+38.10, +49.65, +39.44, +42.20]。

### 讀數 2：rule 家族（92 檔預登記網格，A 選 B 驗）

- **rule_best[U60] = ts60 = frozen 自身（premium 0）**：W≤60 內沒有
  任何 trailing/TP/SL/breakeven 檔位在 A 面中位數上打敗持有到 60。
  多檔寬水位 TP/SL 與 ts60 平手（med premium=0：中位 episode 從未
  觸發），但 Q1 全數 ≤0——只增尾部損傷、無中位增益；緊停損最傷
  （tr10 −9.95、tp20_sl15 −9.73、tr20 −8.83 bps med₄）。
- per-fold 對照臂 4/4 折同選 ts60（選擇端零分歧）。
- rule_best[U240] = tp100_slinf_T240（A 面 +22.09 → B 面 +11.14），
  但 **+11.14 < 其 volmatch null p95 +15.01**：延長 horizon 的增益
  連隨機進場同 rule 都拿得到 = 純 horizon/vol 效應，非出場技巧。

### 讀數 3：null 兩支

| 統計量（U60 comb） | real | volmatch p50 | volmatch p95 | capacity p95 |
|---|---|---|---|---|
| oracle_prem opt | +34.51 | **+34.32** | +37.26 | +30.71 |
| oracle_prem pess | +30.79 | **+30.84** | +33.52 | +28.13 |

- **vol-matched null（裁決點 F 強化）是本輪裁決主力**：capacity-only
  帶 p95 僅 +30.71，real 會假 GO;vol 分層把帶抬高 +6.55/+5.39 bps
  （= vol-selection premium 的直接定量），real 即落回帶內正中。
  L-TT01「oracle 恆正陷阱」首次被 off-signal vol-matched 叢集 null
  完整量化。
- null(b) 第九輪 offset null（f0 net1_maker2 p95 +3.09）為 refit 型
  引用件，與本輪 premium 座標不同幣別，並列記錄不入 gate。

### 讀數 4：sizing 先驗（僅資訊）

| fold | n(B) | Spearman ρ（p_side 五分位 vs med net） | Δbps（加權−等權） |
|---|---|---|---|
| f0 | 195 | −0.70 | +3.91 |
| f1 | 3120 | +0.70 | +2.08 |
| f2 | 258 | −0.60 | +1.36 |
| f3 | 556 | −0.60 | −1.67 |

**3/4 折單調性為負**（τ* 以上 p_side 更高 ≠ net 更高），加權 Δbps
微正但不穩——p_side 條件 sizing 先驗**偏死/混合**，未來 env 設計
不應以 p_side 強度作 sizing 主軸（與 R-TH01「τ* 單點以上再分層無
一致增益」相容）。

## 3. 具名讀數 SL-f1（K1 受控 test 唯讀,零選擇回饋）

frozen test 叢集 mean@mk2 = [+24.72, −1.45, −1.97, +3.04]（4/4 對
R-TH01 literal 逐位,test 路徑免費錨）。SL 子家族（U60 opt,39 檔）：

- f1 救回正值者 13/39,最佳 tp20_sl100_T60:f1 −1.45 → **+1.10**;
  但 worst-other-delta **−16.22**（f0 +24.72→+8.50）;前五名 worst-
  other-delta 全部 ≤ −9。
- **結論:SL 檔位能把 f1 擦回微正,但無一不重傷其他折**——rule 救
  不了 f1;而 guard 已裁定 f1 內的 ORACLE headroom（opt +38.22,
  四折最高）同樣是 vol 噪音（f1 = 2019-08~10 崩跌段 = 高 vol 段,
  正是 vol-matched null 最能解釋的折）→ **RL 專屬地盤主張不成立**。

## 4. 機制解讀

1. **出場自由度 = 波動的函數,不是資訊的函數**。√W 縮放 + null p50
   重合雙證據:ORACLE−frozen 的每一 bps 都能由「同 vol 的隨機時點」
   複製。gated executor 在叢集內能看到的出場資訊,OHLC 粒度下不存在。
2. **rule 家族零增量與其同構**:若出場資訊存在,至少某些 path-
   dependent 檔位應在 A/B 兩面穩定为正;實測全負或平手(Q1 皆負)。
3. **與 R-XD01/R-TH01 拼圖一致**:出場腿的不確定性是「計價縫隙」
   (worst-in-bar vs Close,B_w=3.7bps)而非「決策空間」;本輪把
   後者正式關閉,前者仍屬 L2(bid/ask/aggTrades)。

## 5. 誠實邊界

1. **Close 系觸發語意**:bar 內停損實際觸發頻率被低估(悲觀格以
   worst-in-bar 出場計價補償)。sub-bar 粒度的 rule/RL 價值本輪
   無法裁決——但那是 L2 微結構資料的問題,不改變「OHLC 粒度下
   出場軸死」的結論。
2. **null 的 side 指派**為隨機 ±1(多空比 matched):null 叢集不帶
   方向技巧。premium 為 oracle−frozen 同 episode 配對差,方向效應
   大部分對消;殘餘方向×出場交互若存在,幅度上限 = real 與 null
   p50 之差 ≈ 0.2bps,可忽略。
3. **f0 容量貼下限**(A=210/B=195,MIN_CLU=50 之上但單折噪音大);
   判準為四折組合層,單折讀數僅記錄。
4. cond1(gap > B_w)形式上 PASS 但被 guard 支配——guard 是判定樹
   第一層,「gap 大」在 oracle 本身即噪音時無意義(gap≡oracle_prem
   因 rule_prem≡0)。

## 6. 產出與下一步

- 三分支中落在「出場軸死」= **最便宜版本的 RL 第三度 NoGo**(前兩度:
  根因 A spot 全損、MCTS oracle-MI ≪0.3)。RL 重啟方向(角色 2
  gated executor)**取消立案**;gated-episode env 設計輪不進行。
- 唯一前進不變:(a) **L2 執行裁決案**(bid/ask L1 + aggTrades;
  裁決對象 = R-TQ01/R-TH01 的計價縫隙與去重單位,出場「決策」軸
  已死、不再是 L2 的研究對象);(b) **新資料模態過離線 oracle-MI
  gate**(順序:先模態、後才有 executor 的資訊基礎)。
- sizing 先驗混合偏死:未來任何 env 設計不以 p_side 作 sizing 軸。

## 7. 稽核附錄（2026-07-22,用戶質疑 null 計算後的獨立驗證）

三層驗證,判定不變:
1. **實作正確性(bit-level)**:raw npy 樸素迴圈重算 f2 premium 與
   TSV 逐位一致;`_bar_readouts` 800 cells 抽查 <1e-9 全同;null
   樣本 0 筆落在 live bar;vol 十分位 draw≡real 逐格相同。
2. **窗重疊污染探針(排除帶變體,off bar 距 live >60)**:f0/f2/f3
   (池健康)real 全在帶內或低於 p50;f1 表面超 p95(+38.22 vs
   +34.97)但屬 artifact——±60 排除帶把 f1 池吃到 5%(2948 bars),
   頂端 vol 十分位池=0(需 312 筆)整層丟棄,draw vol 中位數比
   real 低 8% → null 帶機械性壓低。
3. **概念層**:排除帶變體=過度保守的問題重定義(把「同 regime
   隨機時點」換成「沙漠時點」);且可捕捉性(rule=0、tte 時點
   不可預測)獨立關死 RL 立案,不依賴 null 帶的毫米級位置。

**方法學沉澱:vol-matched null 的任何變體必附池退化診斷**(per-
decile pool size + draw vs real vol 中位數),池枯竭時的「real 超
p95」是配對失效訊號而非發現。

## 8. 討論輪補充讀數(2026-07-22,zero-fit post-hoc,gate 禁用)

1. **出場 headroom 與自信度深度零相關**(B 面 real episodes):
   corr(p_side, oracle_prem) 四折 [+0.09, +0.01, −0.03, +0.03] ≈ 0;
   corr(trailing RV, oracle_prem) 四折 [+0.19, +0.22, +0.19, +0.13]
   一致為正;p_side 嵌套(全部→top50%→top20%)premium med 四折
   方向不一致(f0 35.8→45.6 升 / f2 24.1→17.7 降)。
   → 深化 top-n 不會創造 RL 出場地盤,headroom 由 vol 驅動。
2. **W-sweep(10~1440,自洽 frozen=hold-to-W,B 面)**:
   med₄ = [12.7, 16.3, 18.1, 20.8, 34.5, 55.6, 68.1, 86.8, 105.7,
   116.4, 160.7](W=[10,15,20,30,60,120,240,360,600,720,1440]);
   **med₄/√W 恆定於 4.0–4.6**(W 跨 144 倍)——無任何 horizon
   出現訊號專屬結構的鼓包;W=60/240 兩點有完整 null 驗證。
3. **概念澄清(問答輪定稿)**:
   - premium 與絕對淨值解耦:真實叢集漂移分量 +11~+17bps(訊號
     為真)vs null ≈ −cost;重合的只有出場 premium 分量。
   - premium=max−終值,對路徑**形狀**敏感:real≈null p50 同時排除
     了「系統性衝高回吐」形狀,不只排除尺寸。
   - 「有機可尋」的收割已在真實 episode 上直測(92 rule 條件化
     收割=0;tte 監督學極值位置=期望收縮死)——null 是量尺不是
     教材,學習難度不對稱不影響「獎品=噪音」的裁決。
   - +34.5 非普世常數:量級=σ_bar×√W×係數,capacity-only 同池
     即 +28.6,跨折隨 vol 同向變動;可移植的是構造法不是數值。
