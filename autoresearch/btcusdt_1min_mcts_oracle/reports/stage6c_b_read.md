# Stage 6c-B — mfe exit cell 聚焦審計報告

**執行：2026-08-31 ｜ spec：[PROMPT_stage6c.md](../PROMPT_stage6c.md) §6
（預註冊 1767e05，預測 P-6CB-1..3 執行前凍結）｜ 工具
`tools/mcts_oracle/stage6c_b_cells.py`（harness 沿 `stage6c_cells.py` 逐字：
同 v5 特徵 cache、同 F3 切分、同零 lookahead 對齊（未動）、同 GBDT_KW、
同 99-offset 等距 circular-shift null；4 值標籤 collapse 3→0 同前）｜
純離線，零訓練；F3 only；frozen test 未觸。**

**紅線聲明（§6.3）**：mfe 出場由未來路徑定義（`future_exit=true`）——
**永不入執行路徑**；本審計為純認識論量測（標籤可重建性），不構成任何可執行
報酬宣稱。先驗：L-XO01（出場 oracle premium = vol-matched null 正中）＋
L-XT01（極值 nowcast 洩漏前科）。

**一句話總結：mfe 使 exit cell 首次非退化（run 長分佈 [9,60]、persistence
baseline 0.70–0.79）——「出場可預測性」saga 首次被乾淨量測。讀數：d1W60
超額 +0.029~+0.067 浮出 shift-null（p=0.010），但 B3 紀律分解下完整塌縮
——Δsign = +0.0000（3/3 臂，run 方向零邊際）且 vol-proxy+duration 追平全觀測
（Δvolgap ≤ +0.0141 < 0.02，3/3）＝**超額全為 vol-clock（vol 條件化的
hazard 修正），非 sign-carried**；預註冊條件步（主臂脫 null → 開 d15W300）
觸發執行，超額不隨視窗增強反而歸零/轉負（+0.002/−0.018/−0.032）＝S5 mfe
大窗 pedigree 於出場可觀測性層面**不獲支持**；ctrl good/bad（mfe 淨損益
口徑）6/6 臂 null（p ≥ 0.09）。P-6CB-1/2/3 全兌現（P-6CB-2 走第二分支）→
§6.5「全兌現」形狀：6c 收口由構造性論證升級為**實測完備**，七類/出場軸
關閉維持。**

---

## 1. 儀器記錄（判準未動）

- 開發期修正（commit 前）：`runlen_row` 觸頂判定初版硬編碼 `L==60`，d15W300
  （cap=20 決策格）會誤報 frac_cap=0——改為 `w_cap` 參數化後全量重跑；
  spec 判準無涉。
- ctrl 浮出時歸因儀器預接（B3 紀律的 ctrl 版）：`auc_dir_only`（score=觸發
  方向，牛市方向邊際 artifact 檢查）與 `auc_volproxy`（31/38 條 vol 家族欄
  單獨 fit）兩欄無條件出列。
- **預註冊條件步觸發記錄**：§6.1 寫死「僅當主臂 exit cell 脫 null 時開
  d15W300」。主臂 donch_mfe_d1W60 exit HGB 0.7656 > shift-null p95 0.5395
  （p=0.010）＝條件成立 → d15W300 三臂全 battery 已執行（`--d15`）。
  d15 特徵對齊沿既有 `align_features(15)`（backward searchsorted 最後已完成
  15min bar，staleness <30min，G2 同款）。

## 2. Run 長度分佈審計（[stage6c_b_runlen.tsv](stage6c_b_runlen.tsv)）

| arm（F3） | split | n_runs | min/med/max | p25–p75 | frac_cap |
|---|---|---|---|---|---|
| donch_mfe d1W60 | train | 887 | 9 / 35 / 60 | 19–50 | 6.9% |
| donch_mfe d1W60 | valid | 175 | 9 / 30 / 60 | 18.5–46.5 | 4.6% |
| zz_mfe d1W60 | train | 737 | 9 / 35 / 60 | 19–50 | 6.5% |
| zz_mfe d1W60 | valid | 147 | 9 / 35 / 60 | 20–50.5 | 8.2% |
| engulf_mfe d1W60 | train | 505 | 9 / 41 / 60 | 25–52 | 6.1% |
| engulf_mfe d1W60 | valid | 103 | 9 / 44 / 60 | 32–55 | 11.7% |
| donch_mfe d15W300 | train/valid | 568/112 | 9 / 15 / 20（blocks） | 12–19 | 15.5%/19.6% |
| zz_mfe d15W300 | train/valid | 512/100 | 9 / 16 / 20 | 13–19 | 21.5%/18.0% |
| engulf_mfe d15W300 | train/valid | 533/81 | 9 / 16 / 20 | 13–19 | 19.9%/16.1% |

- **P-6CB-1 檢核**：mfe run 長度確為可變（[9,60]，下限 = L_min=9 構造 gate；
  上限 = W 觸頂），觸頂質量存在但小（d1 4.6–11.7%、d15 15–21.5%）＝
  persistence baseline **非退化**（見 §3 AUC 0.70–0.87 ≠ 1.0）。「大量觸頂」
  分層條款未達（<12% d1），分層列仍照出（診斷）。

## 3. B1b-mfe exit cell（[stage6c_b_cells.tsv](stage6c_b_cells.tsv)）

### 3.1 主讀數（hold bars；y = run 於 ±2 決策格內終結）

| arm | n_tr | n_va(±) | HGB(obs+dur) | persistence | **超額** | null p95 | p |
|---|---|---|---|---|---|---|---|
| donch d1W60 | 29,336 | 5,409（350+） | 0.7656 | 0.6985 | **+0.0670** | 0.5395 | 0.010 |
| zz d1W60 | 24,577 | 4,895（294+） | 0.7816 | 0.7162 | **+0.0654** | 0.5430 | 0.010 |
| engulf d1W60 | 18,318 | 4,127（206+） | 0.8167 | 0.7875 | **+0.0292** | 0.5511 | 0.010 |
| donch d15W300 | 7,475 | 1,466（223+） | 0.8434 | 0.8414 | **+0.0020** | 0.5446 | 0.010 |
| zz d15W300 | 6,933 | 1,344（199+） | 0.8407 | 0.8584 | **−0.0177** | 0.5522 | 0.010 |
| engulf d15W300 | 7,263 | 1,097（162+） | 0.8325 | 0.8646 | **−0.0320** | 0.5616 | 0.010 |

（n_va 括號內為正例數；分層診斷列（uncapped/capped）見 TSV：capped 子集
persistence = HGB = 1.0（迷你 he 退化，符合構造）；uncapped 超額 d1
+0.024~+0.060、d15 −0.011~−0.044。）

### 3.2 B3 紀律分解（浮出讀數的歸因；3/3 d1 臂全塌縮）

| arm（d1W60） | HGB 全觀測 | dur-only | **vol-proxy+dur** | +run方向 | **Δsign** | **Δvolgap** | long/short bars AUC |
|---|---|---|---|---|---|---|---|
| donch | 0.7656 | 0.6981 | 0.7687 | 0.7656 | **+0.0000** | **−0.0032** | 0.7613 / 0.7693 |
| zz | 0.7816 | 0.7170 | 0.7807 | 0.7816 | **+0.0000** | **+0.0009** | 0.7722 / 0.7894 |
| engulf | 0.8167 | 0.7844 | 0.8026 | 0.8167 | **+0.0000** | **+0.0141** | 0.8372 / 0.8023 |

- **sign 檢核**：加入 run 方向特徵 AUC 增量 = +0.0000（3/3 臂精確為零）；
  多/空 bar 子集 AUC 對稱（差 ≤ 0.035，無方向偏載）→ **非 sign-carried**。
- **vol/timing 檢核**：31 條 vol-proxy 欄＋duration 追平（donch 甚至反超）
  全 139 欄觀測（Δvolgap −0.0032 / +0.0009 / +0.0141，全 < 0.02）→
  超額的觀測內容 = **vol 條件化的出場 hazard 修正（vol-clock）**：高/低 vol
  下極值首現時點的 hazard 曲線不同，觀測讀出的是這個，僅此而已。與 L-XO01
  （出場 premium = vol-matched null 正中）同構——vol 配對後出場「可預測性」
  無剩餘。
- d15 對照（TSV `B1b_mfe_decomp` d15 列）：dur-only 0.841–0.857 已≥全觀測
  （zz/engulf 全觀測反低於 dur-only＝觀測負邊際）；Δsign 同樣 +0.0000/
  +0.0001/+0.0006。**超額不隨視窗增強，反向歸零/轉負**——S5 mfe_d1W300
  pedigree（唯一歷史超 null 交集讀數，量的是進場交集非出場）在出場可觀測性
  層面不獲支持。

## 4. ctrl good/bad（mfe 淨損益口徑重定義）

good := 窗 (s, s+W] 內 v·D 極值首現出場之實現淨損益（c_rt=14bp）> 0；
pre-trigger flat bars（t ∈ {s−2, s−1}）複測：

| arm | n_va(±) | AUC | null p95 | p | dir-only | volproxy（p） |
|---|---|---|---|---|---|---|
| donch d1W60 | 784+/246− | 0.4902 | 0.5281 | 0.680 | 0.4471 | 0.4990（0.55） |
| zz d1W60 | 696+/194− | 0.5174 | 0.5519 | 0.260 | 0.4828 | 0.5284（0.17） |
| engulf d1W60 | 450+/114− | 0.5439 | 0.5554 | 0.090 | 0.4549 | 0.4587（0.89） |
| donch d15W300 | 640+/182− | 0.5001 | 0.5543 | 0.510 | 0.5318 | 0.5162（0.37） |
| zz d15W300 | 534+/148− | 0.5168 | 0.5609 | 0.320 | 0.4417 | 0.5596（0.05） |
| engulf d15W300 | 429+/88− | 0.5305 | 0.5605 | 0.280 | 0.4388 | 0.5639（0.04） |

- **6/6 臂主讀數 null（p ≥ 0.09）**：mfe 口徑類平衡翻轉（多數觸發淨正——
  60min 極值 ≥ 14bp 容易）也不改變結論：進場品質於進場點不可分，he 口徑
  （6c ctrl）、κ×R 口徑（G2 Part C）、mfe 淨損益口徑三口徑一致。
- 附註：zz/engulf d15 之 volproxy 子欄 p=0.05/0.04 邊緣讀數（12 個子欄
  比較下的預期噪音水位；且 vol 捷徑家族即使真實也非進場品質鑑別）；主讀數
  null，無裁決影響。smoke（stride 20）曾見 donch d1 ctrl 0.572 浮出，全量
  訓練後消失（0.490）＝小樣本欠擬合 artifact，記錄以供 stride 紀律參考。

## 5. P-6CB-1..3 逐條裁決

| 預測（凍結） | 裁決 |
|---|---|
| **P-6CB-1** mfe run 長度可變（[1,60]），baseline 非退化；存在部分觸頂質量 | **兌現**：分佈 [9,60]（下限 9 = L_min 構造 gate，非 1）；persistence AUC 0.70–0.87 ≠ 1；觸頂 4.6–21.5% |
| **P-6CB-2** 超額落 null；或浮出但經分解塌縮為 vol/timing | **兌現（第二分支）**：d1 超額 +0.029~+0.067 浮出 shift-null（p=0.010），但 Δsign = +0.0000（3/3）且 vol-proxy+dur 追平（Δvolgap < 0.02，3/3）→ 完整塌縮為 vol-clock；d15 超額歸零/轉負＝不隨視窗增強。**非 sign-carried——反轉條款未觸發** |
| **P-6CB-3** ctrl good/bad（mfe 口徑）維持 null | **兌現**：6/6 臂 p ≥ 0.09，AUC 0.49–0.54 全在 null p95 內 |

## 6. §6.5 裁決形狀套用

三預測全兌現（P-6CB-2 走預註冊的第二分支）→ **6c 收口由「構造性論證」
升級為「實測完備」**：出場可預測性首次被非退化量測，結果 = duration hazard
＋vol-clock 之外無觀測增量、無 sign、無進場品質鑑別；**七類/出場軸關閉
維持**。P-6CB-2 反轉且 sign-carried 的呈報條款未觸發，無開訓資格事項。
全族掃描（選項二）依用戶另行裁決。

**Lesson（一行入 baseline 索引）**：
L-S6C-02 — mfe 使 exit cell 首次非退化：出場「可預測性」= duration hazard
＋vol-clock（Δsign 精確 0、vol-proxy 追平全觀測、d15 大窗歸零/轉負），與
L-XO01 vol-matched null 同構；good/bad 於 he/κ×R/mfe-淨損益三口徑一致
不可分；出場軸實測完備關閉。
