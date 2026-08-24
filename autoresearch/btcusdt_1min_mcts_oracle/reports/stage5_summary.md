# Stage 5 成本倍數 demo — 全漏斗階段總結（回顧文件）

**撰寫日期**：2026-08-24 ｜ **狀態**：G3 續跑佇列於 ft_d1W60_n2 邊界暫停（用戶裁決，維持暫停）
**性質**：回顧總結，非新裁決。所有數字引自下列報告與 TSV，未新增任何讀取或計算性裁決；
文中明確區分「**預註冊判準的裁決**」（spec 執行前 commit 寫死）與「**事後診斷排序**」（執行者裁量／機制歸納）。

**來源錨點**：
- spec（含 §7/§8 addendum）：[PROMPT_stage5_costmult_demo.md](../PROMPT_stage5_costmult_demo.md)
- G0/G1：[stage5_g0g1.md](stage5_g0g1.md)（[主表 tsv](stage5_g0g1.tsv)・[jitter tsv](stage5_g1_jitter.tsv)）
- G2：[stage5_g2_mi.md](stage5_g2_mi.md)（[tsv](stage5_g2_mi.tsv)）
- G3：[stage5_g3.md](stage5_g3.md)（[results](stage5_g3_results.tsv)・[intersect](stage5_g3_intersect.tsv)・[agreement](stage5_g3_agreement.tsv)）
- Lessons：[baseline.md](../../baseline.md) §C L-S5-01～03；[research_tree.md](../research_tree.md) Stage 5 三節點
- 資料面：36 標籤集 `Datas/s5_labels_{fold}_{split}_d{Δ}.parquet`（16 檔）、600-kline 樣本 [stage5_demo600.csv](stage5_demo600.csv)

---

## 1. 研究動機（對 L-S4-04 的回應）

Stage 4 p3 的終局讀數（L-S4-04）：Δ=1 下 BC 錨把 DP demo 克隆到 **98%**，但 **36/36 ckpt 破產、
train 段重放亦負**——「教得會」與「付得起」完全解耦。死因機制：DP demo 為**最優**而設計，每段
利潤邊際貼近零容錯，克隆後 ~2% 殘差不一致 × 14 bps/回合成本 × 高頻換倉即足以破產。

Stage 5 的設計回應：把 demo 從「最優」改為「**為容錯而設計**」——只在未來視窗內能付得起
**n 倍來回成本**時才給方向，每段自帶 **(n−1)×c_rt** 的犯錯預算，讓克隆殘差有 buffer 可吃。

**定位聲明（spec §1，預註冊）**：因與 L-LR01（標籤重設計軸已關閉）碰撞，本 campaign **不宣稱**
成本倍數標籤可監督預測，只宣稱它是**比 DP demo 更好的行為先驗**（BC 注入用）。判準看經濟與
交集，不看克隆率——克隆率只作機制診斷指標。

## 2. 36 臂標籤宇宙設計（spec §2）

**36 = 3 出場定義 × 4 (Δ, 視野) × 3 n**：

- **成本座標**：7 bps/leg（taker）→ 來回 c_rt = 14 bps；障礙 B = n × c_rt，n ∈ {2, 3, 5} →
  28 / 42 / 70 bps。
- **觸障座標**：gap-zeroed 1× 報酬的 additive 前綴和 S（與 `replay_1x` 單利會計同座標）；
  Close 判定、無 intrabar 先驗；縫界跳空對標籤與重放一致不可見（保守）。
- **(Δ, 視野) 2×2，wall-clock 60/300 分鐘對齊**：d1W60、d1W300（1min 格）；d15W4、d15W20
  （15min block 格）。
- **出場定義**：first_touch（ft，先碰哪邊算哪邊、觸障即出場可立即再進場）、MFE（mfe，取窗內
  較大向極值、出場於 argmax bar）、horizon_end（he，只看 t+W 點對點 |D| ≥ B、持滿固定視窗）。
- **路徑構造**：貪婪順序掃描逐 bar 持倉 {−1, 0, +1}；逐 (fold × split) 段獨立計算不跨界。
  構造保證：每段 gross ≥ B ⇒ 每段 net ≥ (n−1)×c_rt > 0。
- **物化**：16 檔 parquet；裁決儀只消費 parquet（重算 r 後 assert ts 對齊），保證裁決對象 =
  物化標籤。

## 3. Gate 漏斗：判準與結果

### G0 — demo 自身重放（sanity，**非 gate**；預註冊）

- **判準（預註冊）**：每段 gross ≥ B − 1e-9 的構造 assert；違反 = 實作 bug 停工修復。
- **結果**：assert **288/288 全過**（smoke 13/13）。pooled 4-fold valid net0 **+0.40M～+2.55M bps
  ≈ 550～3,500 bps/day**（oracle 座標，不宣稱可執行）；多空平衡 long_share 0.497–0.533。

### G1 — jitter 容錯（**真 gate**；K1/K2 預註冊）

- **判準（預註冊，執行前寫死）**：
  - **K1（主 kill）**：任一 valid fold net(j=1) ≤ 0 → 臂紙上關閉。
  - **K2**：pooled valid 逐段 jitter j=2 mean ≤ 0 → 臂紙上關閉。
  - 存活 = K1+K2 同過；**必要非充分**（存活≠升格，僅取得 G2/G3 入場券）。漏段測試 (c) 為
    線性 sanity 非 kill。
- **裁決結果（預註冊判準）**：**36/36 形式存活——K1/K2 未 bind**。成本倍數標籤自帶 oracle 級
  gross，j=1 平移遠不足以轉負；「net(j=1) 轉負」型 kill bar 對高毛利標籤過鬆（→ L-S5-01 方法
  教訓：容錯 gate 應以 wall-clock 化深延遲 + retention 門檻設計）。
- **事後診斷（衰減曲線，非 gate）**：辨識力全在 retention。出場家族 pooled valid r_sj10：
  **he 0.709 > mfe 0.491 > ft 0.363**；容錯冠軍 **he_d1W300_n{2,3,5}**（r_sj10 = 0.97–0.98，
  sj10 後仍 ≈ +0.39M bps ≈ 530 bps/day，逐 fold＋train 段全正）；脆弱端 ft_d15W4 等在 j=5
  （75min）全 fold 轉負、ft_d1W60_n2 在 j=10 僅剩 4%（F3 轉負 −43k）。
- **預登記預測 P-S5-1 兩項皆反**：G0 最漂亮與衰減最陡的都是 ft 非 mfe。機制修正（事後）：
  脆弱性主源不是出場點是否 oracle 極值，而是**段長對延遲的重疊率＋每段邊際貼近 B**——
  「容錯的本質是低換手」，與 Stage 4「慢頻帶存活（h240）、快頻帶死」同構。
- 跨 Δ wall-clock 對齊雙報（spec 要求）：bar 座標下 d15 看似更陡，wall-clock 對齊後反轉——
  同 wall-clock 延遲下粗決策格較穩。漏段線性 retention/(1−x) = 1.000–1.006 → 無單段集中。

### G2 — MI probe（**期望校準，非否決 gate**；spec §3 + §7 addendum 預註冊）

- **判準（預註冊）**：無 kill。mi_nat + mi_bal 雙報各配 20-offset circular-roll null；one-vs-rest
  AUC；probe 的 valid 交集率 = **G3 預測天花板**——G3 若超出，歸因 BC 行為先驗而非可預測性。
  臂集 = 全 36 存活臂（§7 用戶裁決）×F1–F4 = 144 cells。
- **結果**：
  1. **MI 統計顯著、量級極微**：|mi_nat| ≤ 0.065 nats（距 oracle-MI gate 0.3 差 5–50 倍），但
     幾乎全臂 4/4 folds 超自身 null（excess +0.02～+0.30）；AUC 0.53–0.71。**根因 A 第五度背書**。
  2. **交集天花板 = null 水位、經濟全滅**：**144/144 cells pred_net < 0、capture 全負**（d1 臂
     −0.9～−2.9——倒虧 demo net 的 1–3 倍）；hit 超 shift-null p95 僅 42/144，全集中 d15 短窗臂
     （excess 僅 3–7pp，段密度效應）；**G1 容錯冠軍 he_d1W300 hit 0.04–0.09 < null 0.07–0.13
     （0/4 folds）**。
  3. 破碎機制：demo 段稀疏（he_d1W300 每 fold ~570 段）vs probe argmax 路徑碎成 ~16k 段；
     進場延遲中位 190–278 bar；高頻翻倉燒成本。「統計活／經濟死」= L-DH01/L-FF01/L-AS01 家族
     簽名重現。
  4. **G1×G2 反向結構（事後洞察）**：G1 量 demo **可執行性**、G2 量 demo **可預測性**，兩軸
     正交——容錯排名與交集排名幾乎相反。
- **事後診斷排序（非 gate）**：G3 臂選擇仍以 G1 容錯為主軸（he_d1W300_n3 首發）；G2 交集最高
  的 ft_d15W4_n2 不建議入 G3（G1 無 buffer，L-S4-04 風險）。

### G3 — PPO + BC（spec §3 + §8 addendum 預註冊；sequential、F3 先行 gate）

- **判準（預註冊）**：錨配方 = L-S4-01（λ_BC 1.0→0.1@1.5M 恆值不歸零）；config 與 s4 p3
  逐欄一致（單變數 = demo 內容 + BC 加權路徑）；臂序 = G1 sj10 retention 降冪；**F3（seed 42）
  過 gate 才展開 F4 + seed 複製**；正讀數宣稱前置 = L-S2-04 三件套 + 經濟 gate（AL、shift-null、
  集中度 <50%、鄰點穩定）；交集統計 = 活躍區間 ⊆ demo 段（±2 bar）且區間重放為正、
  circular-shift null 必配、多空分開報。BC 加權：0 類降權 cap 1.0（只降不升）、flag-gated
  （`dqfd_bc_use_weights` 預設 off，off 時與 Stage 4 bit-for-bit 同行為）。
- **首發三臂裁決（2026-08-22，F3 全 NoGo，依 §8 無一展開 F4/seed）**：

| 臂 | G1 sj10 | demo 段數/fold | 克隆終態 | valid 經濟（bps/day） | 破產 | 交集 vs null |
|---|---|---|---|---|---|---|
| he_d1W300_n3（gate 0/76） | 0.980 | ~510 | **99.8%** | best −28.8（孤立尖峰 +6.4） | **無** | ≤ null |
| mfe_d1W300_n3（gate 0/74） | 0.762 | ~1,058 | 99.4% | best −58.1 | 晚期解除 | **+4–7pp 超 null** |
| he_d1W60_n3（gate 0/75） | 0.898 | ~2,796 | 99.2% | −189～−485 | 全破產 | ≤ null |

  - 臂 1 細節：克隆 mid 89.2% → final 99.8%（基線 ~50%）、換倉間隔中位 57 → 244 bar；唯一
    正值 ck2.46M +6.4 為孤立尖峰（shift-null p=0.085 不過、鄰點 −28.8/−57.7）；train 段重放
    −10.2 且破產截斷 → 三件套 (c) 敗。對照：AL +27.9、TSMOM +2.3、demo 面值 +806.1 bps/day。
  - 臂 3 細節：best hit 0.251 > null p95 0.209、final 0.197 > 0.179，且高於該臂 G2 監督天花板
    （probe hit 0.064 < null 0.104）→ 依 §8 預註冊歸因框架，此 +4–7pp 屬 **BC 行為先驗的可測
    定位貢獻**（G3 全 campaign 首個非零正讀數）；但 capture −0.027/−0.042——定位超額不足以
    覆蓋錯位段損失＋2,588 段換手成本。
- **續跑佇列（用戶裁決；累積 17 個 d1 臂，於 ft_d1W60_n2 邊界暫停）**：
  **econ gate 累積 0/1258 裁決列；valid 正值僅 2/1258**（he_d1W300_n3 +6.4、he_d1W300_n2
  +2.8，皆為已裁定孤立尖峰）。臂級排序與機制曲線**零例外**：he_d1W300 觸零帶（max +6.4/+2.8）
  → mfe_d1W300 → 60min 家族（−100～−400）→ **ft 家族崩潰帶（median −1,100～−1,754）**；
  家族內 n↓ → 段密 → 更負，單調。he_d1W300_n2/n5 與 n3 同型 → 預註冊「n 同質」主張兌現。

## 4. 機制終局

1. **「教得會 ＋ 付得起 ≠ 找得到」三分離**：
   - **教得會**：克隆 99%+ 三臂皆成（BC 錨史上最強克隆，終態不回退）。
   - **付得起**：僅最稀疏臂（~510 段）兌現——buffer 切斷「克隆殘差 × 成本」破產迴路，
     L-S4-04 死因正面解除；段密臂 buffer 被攤薄，破產迴路在高換手端復現。
   - **找得到**：G2 已判 demo 段位置對市場 obs 不可預測；policy 攜帶的慢頻行為先驗與 valid
     段獲利段錯位（進場延遲 med 218–256 bar ≈ 一整段長度），錯位 × 成本 = 淨值卡在 AL 之下。
2. **經濟排序跟隨 demo 段密度（換手）單調，非 G1 retention**（事後歸納，17 臂零例外）：
   510 段 → 觸零不破產；1,058 段 → −58；2,796 段 → 全破產；ft 家族（最高換手）→ 崩潰帶。
   克隆後殘差成本 ∝ 換手；buffer 每段固定 (n−1)×c_rt，段愈密攤愈薄。
3. **完備性論證（事後機制論證，非預註冊判準）**：餘 33 臂中任一臂的 (G1 retention, 段密度)
   組合皆劣於或等同已測臂 → 預測全數落在已測負值包絡內；續跑屬窮盡性支出非資訊性支出。
   G3 報告據此**建議注入軸關閉（NoGo）**，最終裁決權在用戶。

## 5. 正資產（入庫）

- **(a) 容錯 buffer 對破產迴路的切斷（工程上可測）**：對比 L-S4-04（98% 克隆 → 36/36 破產），
  he_d1W300_n3 以 99.8% 克隆達成不破產、最佳點觸零、cover 180.4 天全段——「每段自帶
  (n−1)×cost 犯錯預算」的設計目標兌現。
- **(b) mfe_d1W300 行為先驗定位超額 +4–7pp**：首個超 shift-null 且超 G2 監督天花板的交集
  讀數——BC 歸納偏置的定位貢獻非零、可測，但量級不足以變現（capture −0.03）。
- **(c) 方法論（L-S5-01/02）**：高毛利 oracle 系標籤的容錯 gate 須以 wall-clock 深延遲 +
  retention 門檻設計（「net(j=1) 轉負」型 kill 不 bind）；G1 可執行性與 G2 可預測性為正交
  兩軸，須分儀器量測；跨 Δ 比較必 wall-clock 對齊。

## 6. 未完成項（佇列暫停狀態，2026-08-24）

- **ft_d1W60_n2 一臂**（d1 佇列最後一臂；demo 已物化）：全網格最高換手臂之一，機制上預測
  落於已測 ft 崩潰帶包絡內。
- **6 個 d15W20 臂**（需 15min env 擴充）：依 spec §8「G1 無 buffer 臂（sj10<0.4）不投」，
  ft_d15W20_n{2,3,5} 排除（pooled valid sj10 = 0.142/0.232/0.364，本總結由
  [g0g1 tsv](stage5_g0g1.tsv)＋
  [jitter tsv](stage5_g1_jitter.tsv) 計算補充），
  待跑 6 臂 = **mfe/he_d15W20 × n{2,3,5}**（sj10 0.46–0.48 / 0.76）；機制上 retention 與段
  密度皆介於已測臂之間，預測同落負值包絡。
- 兩者皆屬窮盡性覆蓋，非資訊性缺口；是否續跑待用戶裁決。

## 7. 與 saga 根因 A 的關係

根因 A（MCTS Oracle Phase 2 結案）：**observation 缺訊號**——市場 obs 對可獲利結構的
oracle-MI ≪ 0.3，RL 結構性 NoGo。Stage 5 的位置：

- **G2 = 根因 A 第五度獨立背書**：換了標籤定義（成本倍數容錯段 vs DP 最優），市場 obs 對
  標籤的 MI 仍距 gate 5–50 倍。
- **G3 把根因 A 從「觀測層」延伸到「注入層」**：Stage 4 證明注入可解「學不會」（BC 錨 vs
  on-policy 侵蝕）、Stage 5 證明容錯設計可解「付不起」（buffer vs 破產迴路）——但兩者都
  解不了「找不到」：行為先驗只能刻入**行為結構**（低換手、慢頻），無法提供 **valid 段的
  位置資訊**，因為那份資訊在 obs 裡本來就不存在。三分離的第三環正是根因 A 在注入軸的
  表現形式。
- 與 saga 既有結論拼合：監督鏈四面圍死（L-LR01 等）、注入軸 Stage 4+5 窮盡後關閉、唯一
  前進路徑維持「新模態先過離線 oracle-MI gate 再投 RL」。
