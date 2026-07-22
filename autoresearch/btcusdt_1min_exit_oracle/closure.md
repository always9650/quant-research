# closure.md — btcusdt_1min_exit_oracle（gated executor 前置 oracle 預檢,2026-07-21 結案）

**判定:L-XO01（NoGo,前置 guard 分支）= 出場軸紙上死——完美事後
出場 premium 落在 off-signal vol-matched null 帶 p50 正中,RL 角色 2
（gated executor）第三度 NoGo,於零訓練算力達成;rule 家族同步零
增量（rule_best[U60]=ts60=frozen 自身）,無基線升級。**
design FROZEN 2026-07-21（commit bda09a3,裁決點 A–L 全預設含 K1）;
零 fit 零訓練;bit-identical 錨三組全過（saga 第九度零事故:heldout
叢集 n_clu/net_clu 4+4、raw↔v3 Δ=100、slf1 test 面 R-TH01 net_clu
literal 4/4）。

## 1. 一句話

R-TH01 叢集內的「出場自由度」每一 bps 都能由同 vol 的隨機時點複製
（U60 real +34.51 vs vol-matched null p50 +34.32/p95 +37.26;√W 縮放
34.51×2=69.0≈U240 實測 +68.45）——出場不是決策空間而是波動幾何;
92 檔預登記 rule 無一在中位數上打敗持有到 60（緊停損最傷 −10bps,
寬水位平手但 Q1 全負),SL 檔位可把 f1 擦回 +1.10 但 worst-other
−16.22——RL exit agent 沒有地盤,連 rule 都沒有。

## 2. L-XO01 內容

- **出場軸（OHLC 粒度、叢集內 W≤240）終局關閉**:ORACLE_max −
  frozen ≤ null p95 於兩格兩 universe 全成立;premium 純 σ√W 幾何。
- **vol-matched off-signal 叢集 null = oracle 類讀數的標準 null**
  （L-TT01 疫苗的完成態）:capacity-only 帶會假 GO（p95 +30.71 <
  real +34.51）,vol 十分位分層抬帶 +6.55bps 即完全吸收 real——
  未來任何 oracle/headroom 宣稱必配 vol-matched null,capacity-only
  只當對照。
- **rule 家族零增量**:trailing/TP/SL/breakeven × {60,240} 全部
  med premium ≤0（A、B 兩面一致;per-fold 對照臂 4/4 同選 ts60）;
  U240 的 TP-only +11.14 亦在其 null 帶內（+15.01）= horizon/vol
  效應。h60 Close 出場維持唯一基線。
- **sizing 先驗（讀數 4,僅記錄）偏死**:p_side 五分位單調性 3/4 折
  為負,加權 Δbps 不穩(+3.9/+2.1/+1.4/−1.7)——未來 env 不以
  p_side 作 sizing 軸。
- **SL-f1（K1 受控 test 唯讀）**:13/39 SL 檔位救 f1 回正（最佳
  +1.10 vs frozen −1.45）但全部重傷其他折(≤−9);f1 headroom
  (opt +38.22 四折最高)正是 vol-matched null 最能解釋的高 vol 段
  → RL 專屬地盤主張不成立。test 消耗範圍 = 預登記檔位單次唯讀分解
  （reports/slf1_test_decomposition.tsv),零選擇回饋。

## 3. 誠實邊界

1. Close 系觸發語意低估 bar 內停損頻率（悲觀格 worst-in-bar 計價
   補償);sub-bar 粒度價值屬 L2 資料問題,不改變 OHLC 粒度結論。
2. null side 隨機指派:方向×出場交互殘餘上限 ≈ real−null p50 ≈
   0.2bps,可忽略。
3. f0 容量貼線（B=195);判準在四折組合層。
4. 主 gate cond1 形式 PASS（gap>B_w）但被 guard 支配——rule_prem≡0
   使 gap≡oracle_prem,「gap 大」在 oracle 即噪音時無意義。
5. **2026-07-22 稽核附錄**（report §7）:用戶質疑 null 後三層獨立
   驗證(樸素迴圈 bit-identical/排除帶污染探針/池退化診斷)——
   判定不變;f1 排除帶「超 p95」= vol 池枯竭 artifact。沉澱:
   vol-matched null 變體必附池退化診斷。

## 4. 對 RL 重啟方向的裁決

- **角色 2 gated executor 取消立案**;gated-episode env 設計輪不進行
  （reward=相對 rule 增量、sizing 動作維度、D3 同質性等議題全部
  無需展開）。RL 第三度 NoGo 的三次死因閉環:①觀測缺方向訊號
  （oracle-MI ≪0.3,MCTS）②降曝險/成本軸窮盡仍全損（根因 A,
  OQ-34）③**出場自由度=噪音（本輪）**——RL 在此載體上「進場、
  倉位、出場」三個決策面全部無資訊基礎。
- **唯一前進不變**:(a) L2 執行裁決案（bid/ask L1 + aggTrades;
  對象=R-TQ01/R-TH01 計價縫隙+去重單位;出場**決策**軸已死,不再
  是 L2 研究對象）;(b) 新資料模態過離線 oracle-MI gate。

## 5. 方法學資產（可複用）

- **零訓練 RL 預檢模板**:ORACLE 上界 → 預登記 rule 家族 → vol-
  matched off-signal null → 絕對 gap 雙條件;三分支皆明確產出,
  <1 天投影實際 <5 分鐘計算。未來任何「RL 能不能做 X」先過此模板。
- vol-matched 分層抽樣 null 構造（`stage_null`,per-bar 預計算 +
  draw 只做索引抽樣,56780 bar×240 窗×200 draws 秒級）。
- 92 檔 rule 引擎（Close 系觸發+雙格計價,`rule_exit_col` 純函式)。
- 工具:`tools/feature_diagnostics/gbdt_exitoracle_probe.py`（4 stages)
  + `gbdt_exitoracle_gate.py`;凍結鏈 import 零改動。
- 免費錨:slf1 的 frozen 叢集 mean ≡ R-TH01 net_clu literal（test
  路徑 bit-identical 自檢,未來 test 面工具可複用此不變式)。

## 6. 檔案

design.md / results_oracle.tsv / results_rules.tsv / results_null.tsv /
reports/{exit_oracle_report.md, sizing_readout.tsv,
slf1_test_decomposition.tsv} / research_tree.md;
commits:design bda09a3 → code b117e2d（merge 878c2b3)→ results
580de18 → report/docs（本 commit 系列)。
