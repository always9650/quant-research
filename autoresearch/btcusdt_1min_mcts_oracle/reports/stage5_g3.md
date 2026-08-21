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

## 臂 2 — he_d1W60_n3 × F3 × s42（訓練中）

（G1 sj10 retention 0.898 次階臂；60min 視野、段更密——檢驗「視野縮短
是否改善定位、或只是加速成本燒蝕」。）

## 對照組數字（F3 valid 全段）

- always-long：+27.9 bps/day
- crypto_universal TSMOM（4H、L=168h）：+2.3 bps/day
- demo he_d1W300_n3 面值：+806.1 bps/day（oracle 座標，不可執行）
