# Stage 5 — G3 PPO+BC 逐臂裁決報告（進行中）

**spec**：[PROMPT_stage5_costmult_demo.md](../PROMPT_stage5_costmult_demo.md) §8（訓練前預註冊）
**協議**：1MIN env、obs=1min v5 cache 139 特徵、config `btcusdt_1min_s5.yaml`
（= s4 p3 逐欄一致，單變數 = demo 內容 + BC 加權路徑）、3M steps、臂序 = G1
retention 降冪、sequential。裁決 TSV：[results](stage5_g3_results.tsv) ·
[agreement](stage5_g3_agreement.tsv) · [intersect](stage5_g3_intersect.tsv)

---

## 臂 1 — he_d1W300_n3（G1 容錯冠軍）× F3 × s42（2026-08-22 裁決）

**結論：NoGo on F3——克隆成功、存活成功、定位失敗。經濟 gate 0/76；
F3 未過 → 依 §8 協議不展開 F4/seed，直接進次臂。**

### 經濟面（valid，AL = +27.9 bps/day、demo = +806.1、TSMOM = +2.3）

- **76 個 (ckpt × executor) 讀數全部 econ_gate FAIL**。唯一正值 =
  ck2.46M argmax **+6.4 bps/day**：shift-null p=0.085 不過、鄰點
  ck2.29M −28.8 / ck2.62M −57.7 = 孤立尖峰（L-S2-04 (b) 刷掉）。
- best（@2.29M，valid 選出）argmax −28.8；final −73.8；τ 遲滯執行器
  全劣於 argmax（τ↑ → 段更碎 → 成本更重）。
- **train 段重放 −10.2 且破產截斷** → 三件套 (c) 不過。
- 軌跡形態：ck163k −256 → ck491k −425（谷底）→ 單調回升 → 2.3–2.5M
  觸零附近 → 終態回落——on-policy 侵蝕的 Stage 4 形態複現，但**幅度
  大幅縮小**（p3 Δ=1 DP demo：−236～−472 且 36/36 破產；本臂晚期
  ckpt 破產解除、cover 180.4 天全段）。

### 機制面（BC 錨 + 容錯 buffer 都有兌現）

- **demo 一致率（train 段）：mid 89.2% → tail 99.1% → final 99.8%**
  （獨立基線 ~50%）——BC 錨史上最強克隆，且終態不回退。
- 換倉間隔中位隨訓練 57 → 244 bar 單調變慢——300min 慢頻結構刻進 policy。
- **容錯 buffer 可測**：對比 L-S4-04（98% 克隆 → 全滅破產），本臂
  99.8% 克隆 → 不破產、最佳點觸零。每段 (n−1)×cost 犯錯預算確實把
  「克隆殘差 × 成本」的破產迴路切斷。

### 交集面（G2 天花板逐字兌現）

| ckpt | hit | null p95 | capture | 進場延遲 med | bar_cov |
|---|---|---|---|---|---|
| best | 0.150 | 0.197 | −0.036 | 256 bar | 0.518 |
| spike(2.46M) | 0.154 | 0.183 | +0.008 | 218 bar | 0.533 |
| final | 0.180 | 0.208 | −0.092 | 230 bar | 0.532 |

- **三顆全部 hit ≤ 自身 shift-null p95**：行為先驗在 valid 段的段落
  定位貢獻 = 0（G2 預測天花板 hit null ~0.07–0.13 級別，實測同水位）。
- valid bar 覆蓋率 52% ≈ 隨機（demo 多空各半下 chance ≈ 50%）；模型
  路徑 791–1177 段 vs demo ~510 段 = 1.5–2.3× 碎裂；多空 hit 對稱。

### 定性

**「教得會 + 付得起 ≠ 找得到」**：BC 錨把 train 段 demo 克隆到 99.8%，
容錯 buffer 把破產迴路切斷（L-S4-04 的死因解除），但 valid 段的 demo 段
位置不可預測（G2 已證），policy 攜帶的慢頻行為先驗與新資料的獲利段錯位
（延遲 med 218–256 bar ≈ 一整段長度），錯位 × 成本 = 淨值卡在 AL 之下。
Stage 5 的容錯設計解決了 Stage 4 的「付不起」，暴露出更底層的「找不到」
——與根因 A（obs 無訊號）完全一致。

---

## 臂 2 — he_d1W60_n3 × F3 × s42（2026-08-22 裁決）

**結論：NoGo——buffer 不足，破產迴路回歸。gate 0/75。**

- valid 全 21 顆 ckpt argmax **−189 ～ −485 bps/day 且全部破產截斷**
  （cover 31–83 天）；train 段 best +44.0 屬 in-sample 且同樣截斷。
- 克隆依舊成立：一致率 mid 97.9% / final 99.2%（基線 47%）。
- 交集：best/final hit 0.108/0.145 ≤ null 0.156/0.186、capture
  −0.10/−0.18、bar_cov 46–49% ≈ 隨機。
- 60min 視野的段密度（F3 valid 2,796 段 vs he_d1W300 510 段）把每段
  (n−1)×cost buffer 攤薄至無法吸收克隆殘差——L-S4-04 破產迴路在
  高換手端復現。

## 臂 3 — mfe_d1W300_n3 × F3 × s42（2026-08-22 裁決）

**結論：NoGo——首見超 null 交集（行為先驗定位貢獻非零）但經濟仍負。
gate 0/74（valid 0 正）。**

- best −58.1 / final −88.4 bps/day；晚期 ckpt（2.3M+）破產解除、
  地板 −11 ～ −64 全段覆蓋；克隆 mid 96.0% / final 99.4%。
- **交集為三臂唯一超 null**：best hit 0.251 > null p95 0.209、final
  0.197 > 0.179（+4–7pp），且**高於 G2 監督天花板（該臂 probe hit
  0.064 < null 0.104）** → 依 §8 歸因框架，此超額屬 BC 行為先驗的
  可測定位貢獻——G3 全 campaign 首個非零正讀數。
- 但 capture −0.027/−0.042、bar_cov 53%：定位超額不足以覆蓋錯位段
  損失＋2,588 段換手成本。「找得到一點點，付不起全程」。

---

## 跨臂總結（三臂收口）

**G3 主判準（經濟＋交集）三臂全 NoGo；F3 gate 全敗 → 依 §8 無一展開
F4/seed。** 機制圖像完整：

| 臂 | G1 sj10 | demo 段數/fold | 克隆終態 | valid 經濟 | 破產 | 交集 vs null |
|---|---|---|---|---|---|---|
| he_d1W300_n3 | 0.980 | ~510 | 99.8% | best −28.8（尖峰 +6.4） | 無 | ≤ null |
| mfe_d1W300_n3 | 0.762 | ~1,058 | 99.4% | best −58.1 | 晚期解除 | **+4–7pp 超 null** |
| he_d1W60_n3 | 0.898 | ~2,796 | 99.2% | −189～−485 | 全破產 | ≤ null |

1. **經濟排序跟隨 demo 段密度（換手）單調，非 G1 retention**：
   510 段 → 觸零不破產；1,058 段 → −58；2,796 段 → 全破產。克隆後的
   殘差成本 ∝ 換手；容錯 buffer 每段固定 (n−1)×cost，段愈密攤愈薄。
2. **三件事分離**：教得會（克隆 99%+，三臂皆成）、付得起（僅最稀疏臂，
   buffer 兌現、破產迴路切斷=對 L-S4-04 的正面修正）、找得到（G2 已判
   不可預測；臂 3 行為先驗擠出 +4–7pp 定位超額，經濟不足以變現）。
3. **完備性論證**：其餘 33 臂中，任一臂的 (G1 retention, 段密度) 組合
   皆劣於或等同已測三臂之一（he_d1W300_n2/n5 與臂 1 預註冊同質；其餘
   臂密度更高或 retention 更低）→ 機制上預測全數落在已測負值包絡內。
   續跑屬窮盡性支出，非資訊性支出。
4. 對照組：AL +27.9、TSMOM +2.3 bps/day（F3 valid 全段）——三臂無一
   接近 AL。

**建議：Stage 5 G3 注入軸關閉（NoGo）**；容錯 demo 設計的兩項正資產
入庫——(a) buffer 對破產迴路的切斷（工程上可測）、(b) 臂 3 的行為先驗
定位超額（首個超 G2 天花板的讀數，量級 +4–7pp 不足以變現）。待用戶
裁決：接受關閉／指定續跑臂集（如 he_d1W300_n2/n5 seed 複製或 15min 臂）。

## 對照組數字（F3 valid 全段）

- always-long：+27.9 bps/day
- crypto_universal TSMOM（4H、L=168h）：+2.3 bps/day
- demo he_d1W300_n3 面值：+806.1 bps/day（oracle 座標，不可執行）
