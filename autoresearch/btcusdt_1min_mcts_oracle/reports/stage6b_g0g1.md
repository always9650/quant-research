# Stage 6b — 標籤重建＋G0＋G1 離線裁決報告

**執行：2026-08-26 ｜ spec：[PROMPT_stage6b.md](../PROMPT_stage6b.md)（預註冊
27c660b，判準執行前寫死）｜ smoke 46/46 全過（合成三條件 brute-force＋規則
entries 截斷不變性 ×3 截點×3 源＋標籤獨立重算抽查 800 筆）｜ 資料 dev
< 2022-01-01，frozen test 未觸。**

**一句話總結：144 教材臂 G0+G1 存活 123/144——kill 全部來自密度 gate
（18 個 demo d1W60 臂「太密」>1200（P-S6b-2 兌現：κ×R 寬容忍下死因側翻轉）＋
3 個 engulf_he_d1W60_n5 <30），G1 全深度 ±j∈{1..4} 決策格容錯零 kill；
κ 擴充（存活<20）不觸發。報告層兩個核心讀數：(a) wall-clock 雙報揭示 d1 臂
wc60m 全轉負＝L-S5-01「容錯=段長」三度複現；(b) donch/zz he 族 36/36 臂 −j 提前側
retention > 1（r_m4 1.06–1.38）＝G3 通道 A「提前」有正空間的首個離線量尺。**

---

## 1. 儀器記錄（kill 判準未動）

- 開發期攔截（commit 前）：`shift()` 負向分支索引誤取尾端（`t[j:]` j<0），
  合成 smoke「+j/−j 互逆」check 攔下修正（`t[-j:]`）；spec 判準無涉。
- demo 錨臂壞觸發 span＝原 S5 段 span（保持 S5 claim 結構；spec §2 規則源
  span=[s,s+W) 之 demo 對應精確化，構造 docstring 記載）。
- 可執行參考變體以 1min grid 單檔物化（d15 路徑 `np.repeat` 展開；additive
  會計等價）。

## 2. 標籤重建（[stage6b_label_stats.tsv](stage6b_label_stats.tsv)）

144 教材臂 × F1–F4 × train/valid 全物化（`Datas/s6b_labels_*` ×16、觸發表
`s6b_trigs_*` ×16、可執行變體 `s6b_exec_*` ×8）。構造 assert（每 ±1 段
R≥B、MAE≤κR、len≥L_min=9）於 G0 全量獨立重算通過。

**好/壞觸發分解（pooled valid，vio 依 ①成本→②潔淨度→③持單下限序）**：

| src | exit | 觸發 | good | bad① R<B | bad② MAE>κR | bad③ <9格 | good% |
|---|---|---|---|---|---|---|---|
| donch | he | 32,067 | 5,367 | 24,603 | 2,097 | 0 | 16.7% |
| donch | mfe | 32,145 | 8,116 | 17,505 | 3,653 | 2,871 | 25.2% |
| zz | he | 27,666 | 5,008 | 20,919 | 1,739 | 0 | 18.1% |
| zz | mfe | 27,769 | 7,380 | 14,831 | 3,135 | 2,423 | 26.6% |
| engulf | he | 18,774 | 3,389 | 13,902 | 1,483 | 0 | 18.1% |
| engulf | mfe | 19,028 | 5,250 | 9,942 | 2,413 | 1,423 | 27.6% |
| demo | he | 106,185 | 77,314 | 0 | 28,871 | 0 | 72.8% |
| demo | mfe | 191,478 | 171,897 | 0 | 8,570 | 11,011 | 89.8% |

- **規則源 72–83% 觸發為壞觸發**＝active-0 教 0 母體充足（G3 通道 B 教學
  對象即此）；主違反項＝①成本（R<B 含方向錯），②潔淨度佔 6–11%。
- demo 源無 ① 違反＝S5 構造保證（gross≥B）兌現；κ 濾除 demo he 27%、
  mfe 4%（mfe 出場在極值、路徑天然乾淨——S5 容錯排序 he>mfe 的鏡像面）。

## 3. G0 — 密度 gate（[verdicts](stage6b_verdicts.tsv)）＋可執行參考變體

**K-6b-D [30, 1200]（±1 教材段/fold，valid 4-fold 平均）21 kill**：

| cell | 密度範圍 | 裁定 |
|---|---|---|
| demo he/mfe **d1W60**（18 臂全滅） | 1,381–5,008 | **> 1200 上限**——κ×R 容忍遠寬於 S6 κ·B，「太疏」死因不復現、側翻轉回「太密」（P-S6b-2 兌現） |
| engulf_he_d1W60_n5 ×3κ | 23.0–26.2 | < 30 下限（engulf 1.52/day × n5 嚴閘＝教材量不足） |
| 其餘 123 臂 | 42–761 | 帶內 |

- 規則臂密度 42–173（d1W60）／45–107（d15W300）段/fold＝觸發頻率錨定，
  全帶內（P-S6b-2 後半句 3 臂例外於下限）。demo d15W300 帶內（345–761）。
- **144/144 臂 valid 4/4 folds net0 > 0**（未來驗證標籤的構造必然；
  非經濟宣稱——全教材臂 future_gate=true）。
- **可執行參考變體（ATR 閘 (a)，報告層）全負**：pooled valid net −7,959
  ~−42,553 bps、**0/4 folds 正、18/18 全負**；且 n2≈n3 讀數幾乎同值＝ATR
  閘在 BTC 波動下幾乎不 binding（預期波幅恆超 n×c_rt）。→ ATR 閘救不回規則
  （L-S6-01 一致）；**G3 capture 分母為負＝通道 B 否決是唯一翻正路徑**。

## 4. G1 — 全深度 ±j 容錯（[shift](stage6b_g1_shift.tsv)）

**K-6b-J{1..4} 零 kill**：全 144 臂（含後被密度殺者）±j∈{1..4} 決策格
全深度 net > 0（規則臂 +j 側；demo 臂 ±最壞側）。median retention：

| src × dw | r_p4（+4 格） | r_m4（−4 格） | wc60m 淨值符號 |
|---|---|---|---|
| demo d15W300 | 0.60 | 0.42 | ＋（保留 67–72%） |
| demo d1W60（已密度殺） | 0.74 | 0.54 | he −（mfe wc30m 已 −） |
| donch d15W300 | 0.60 | **1.10** | ＋ |
| donch d1W60 | 0.65 | 0.86 | −（wc30m he 尚＋） |
| zz d15W300 | 0.60 | **1.07** | ＋ |
| zz d1W60 | 0.66 | 0.88 | − |
| engulf d15W300 | 0.56 | 0.66 | ＋ |
| engulf d1W60 | 0.70 | 0.83 | − |

兩個報告層核心讀數：

1. **wall-clock 雙報揭示座標真相**：±4 決策格對 d1＝±4min（淺）、對 d15＝
   ±60min（深）。同臂族 wall-clock {15,30,60}min 平移下 **d1W60 臂 60min
   全轉負**（mfe 臂 30min 即轉負）、d15W300 臂 60min 仍保留 55–80%——
   **L-S5-01「容錯本質=段長對延遲的重疊率」第三度逐字複現**；G1 決策格 kill
   量的是 BC 標籤時點誤差韌性（全過），不是 wall-clock 執行韌性（d1 淺）。
2. **G3 通道 A 離線量尺（−j 提前側，規則臂報告層）**：donch/zz he 族
   **36/36 臂 r_m4 > 1**（1.06–1.38；mfe 族 0/36）——提前 4 決策格進場
   **優於**觸發時點＝通道/zigzag 觸發滯後於機會起點，「RL 提前」通道有正
   空間；engulf（事件錨定反轉）r_m4 0.66–0.83 < 1＝事件時點即最優，無提前
   空間。此分裂與 G2' MI 族分裂（nowcast 狀態 vs 事件錨定）同構。

**κ 擴充裁定：存活 123 ≥ 20（觸發門檻），{0.4–0.7} 擴充波不啟動。**

## 5. P-S6b 裁定（G0/G1 部分；G2 部分見 stage6b_g2_mi.md）

| 預測 | 裁定 |
|---|---|
| P-S6b-1（d1 存活率 >80%；d15 存活集中 he；κ 擴充不觸發） | **部分**：G1 容錯面 144/144 全過（>80% 成立於容錯軸）；但含密度 kill 後 d1 整體 51/72=70.8% <80%（死因在密度非容錯）。「d15 存活集中 he 族」**反預測**——d15 he/mfe 全存活無分化（κ×R+L_min 已剪走脆弱 mfe 短段）。κ 擴充不觸發 ✓ |
| P-S6b-2（demo d1W60 密度上限出局；規則臂全帶內） | **主張兌現**：demo d1W60 18/18 臂 >1200 出局（且非僅 κ=0.5——全 κ 格點）＝死因側翻轉確立；「規則臂全帶內」小幅反預測（engulf_he_d1W60_n5 ×3 <30 下限） |
| P-S6b-3/4/5 | G2 執行中，於 stage6b_g2_mi.md 裁定 |

## 6. G2 桌面（依 spec §5 預註冊規則自動接續，無中途裁決）

代表臂 14（16 cells − 2 個 demo d1W60 空 cell）＋κ-sweep 2
（donch_he_d1W60_n3_c30/c50 對 c40）：[stage6b_g2_arms.json](stage6b_g2_arms.json)。
smoke（stride 20）316s 全過後全量執行。

## 7. 資產

- 工具（worktree s6b-hybrid）：s6b_labels.py／s6b_g01_replay.py／
  s6b_g2_mi_probe.py／test_s6b_smoke.py（46 checks）。
- 資料（本地，gitignored）：Datas/s6b_labels_*×16、s6b_trigs_*×16、
  s6b_exec_*×8。
- 報表：stage6b_label_stats.tsv／stage6b_g0g1.tsv／stage6b_g1_shift.tsv／
  stage6b_verdicts.tsv／stage6b_survivors.json／stage6b_g2_arms.json。
