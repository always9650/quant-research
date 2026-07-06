# tw_1min_actsizing — Closure（2026-07-06 結案）

**Campaign**：tw_1min_l3session「未來工作 (1)」——h60 activity/vol-clustering 成分接
sizing/vol-targeting 軸（離線監督式，不投 RL）。40 檔 1min v3 基底、train-internal 3 時折
（pre-2022）。T001 目標/基線地圖 → T002a/b 特徵增量 kill gate（+季節性校正）→ T003 解析
經濟 bound → **T004 frozen 未跑（H4 kill 觸發；test 期完好未動，仍只被 ff T004 用過一次）**。

## 預登記判定問題的答案

1. **(a) activity/vol 對 trailing 基線有無真增量——有（統計層）**。T002a 表面增量含
   intraday 季節性混淆（101 集帶 hour/minute、M0 無 tod；rvnext 無 tod 變異 Δ 僅 1/6 為
   旁證）；T002b（M0′=14 trailing/EWMA/HAR-session 預測子 + tod/bars_left/weekday）校正後
   存活 ~65%：rv60 Δqlike_trim **−0.0254~−0.0273**（null [−0.006,+0.004]、1.7× power 尺標、
   63% leak posctrl）、act60 ΔR² **+0.051~+0.055**（≥posctrl）、rvnext −0.006（統計過、
   量級小）。六臂全複現。**BTC「vol 可預測但對 Trailing_RV 零增量」教訓在 TW 1min 不複現**。
2. **(b) 經濟 bound 是否過成本牆——否，決定性**。Moreira-Muir 式上界（常數μ、pooled s、
   最佳臂、30bps 單邊、S_carrier=1.0 全慷慨）：bar 路徑 cost/gain 11–32×（net −28~−59%/y）、
   session 路徑 4.8–22×（net −0.67~−2.5%/y）。**結構矛盾**：增量載體在 60min 尺度——兌現須
   小時級調倉（換手 10×），省換手改日調則增量縮到 rvnext 的 +0.007。唯一 net>0 = 指數期貨
   執行（範圍外：per-symbol 預報在指數層可能對消；上界 +0.09%/y ≈ 零）。
3. **(c) sizing 軸在 TW 1min 就此關閉——關閉（股票執行域）**。saga 級互補結論：
   **BTC sizing 死在統計層（零增量），TW 1min 活在統計層、死在經濟層（成本牆）**——
   「1min activity 訊號無經濟殘值」補完 sizing 軸地圖。RL NoGo 不變。
4. **(d) fill_before_normalize processor 級實作——不立案**。預登記條件（部署級 GO）未達；
   且 T002 H3 否證臂敏感性：cacheref/rank1350/prefill 對 sizing 全等價（Δ 差 ≈ null 帶寬）、
   stable101≈full111（漂移特徵不誤導 sizing，與方向軸 h5 反轉對比）。現行部署預設
   cacheref×stable101 維持，零 pipeline 改動。

## 冠軍（deliverable，非交易 alpha）

- **方法學協定**（可重用）：(i) 水位型目標（RV/activity）的增量判定主判準 = ΔQLIKE_trim
  （tercile-MI 依賴 panel 寬度，3 檔 smoke 連 posctrl 都負）；(ii) `VOL_FLOOR=1e-5`（稀疏
  標的零 RV 窗產 −18σ 離群）；(iii) **季節性歸屬紀律：intraday tod 結構屬於基線不屬於特徵集**
  （T002a→b 增量砍 35%）；(iv) 增量 null = feature-block roll（與 delta 同向）。
- **基線地圖**：rv60/rvrest 最強單一 = ewma_rv_120；rvnext = ewma_rv_600/all_combo；
  基線吃掉 const floor ~80% QLIKE gap（R² 0.59–0.78）。
- 工具：`act_sizing_probe.py`（targets/increment 兩 stage）、`act_sizing_bound.py`（解析
  bound）；`--baseline-extra tod` flag-gated 預設關。

## 飽和軸

- TW 1min sizing/vol-targeting（股票執行）：統計增量真實但經濟 bound ≤ 0（5–32×），勿再投
- L3 臂 × sizing：cacheref/rank1350/prefill 等價，勿掃
- bar 級 vol 預報兌現路徑：60min 尺度增量 × 30bps 單邊結構性不相容

## Open threads（低先驗）

- 指數層 vol 聚合：per-symbol 預報聚合到 index/futures 執行域（3bps）唯一 net>0 格，
  但上界 ~0.1%/y 且聚合對消未測——僅在未來出現指數層 campaign 時作先驗參考，不獨立立案
- rank1350 h60 MI 增量（l3s open thread）已在本 campaign 兌現檢驗完畢（H3 否證臂差異），退役

## baseline.md diff

§C-5 新增 **L-AS01**；§C-6 campaign 索引新增 tw_1min_actsizing 條目。
