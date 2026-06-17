# cross_asset_alloc Campaign — 20 分鐘口頭簡報（定稿）

> 結案 2026-06-17。配套：closure.md（終態）、baseline.md §cross_asset_alloc、reports/cae_alloc_000–015。

---

## 【0:00–2:00】開場：我們在問什麼

本 campaign 叫 **cross_asset_alloc**，承接 cross_asset_equity——我們已知「美股+crypto 的 TSMOM 籃子，
固定等權/vol-parity 配置」近最佳。所以問題很尖銳：**「模型能不能打贏這個啟發式『配置』本身？」**

關鍵設計：**方向不讓模型碰**（saga 已反覆證明 ML 不勝規則方向），固定用零參數 TSMOM 規則；**模型只決定配置**。
池=34 標的（25 美股+9 crypto，日線）。兩條路徑：**Path A 選股**（單倉輪動重押）、**Path B 組合權重**
（保留分散、做小幅 tilt），各跑 supervised ∥ RL 對照。誠實先驗：預期多數 NoGo，價值在乾淨 frozen test。

---

## 【2:00–4:00】Stage 0：第一個意外

光算 benchmark 就翻轉前提：**vol-parity 是池裡最弱的合理 benchmark**，equal-weight 6/6 窗壓過，
vol-parity 甚至落在隨機亂配中位數之下（inverse-vol 砍掉高風險調整報酬的高波動 crypto 腿）。
→ **把主對手從 vol-parity 改成 equal-weight**——真正難打的是等權。

---

## 【4:00–7:00】Path A：選股全軍覆沒

- supervised GBDT 選股：兩切法最好只**追平** equal-weight。
- 用戶問「特徵太薄？」→ 餵**完整 V3 109 特徵（=RL obs）**重測：train IC 0.47→0.82 更過擬合、valid IC 沒升
  → **否證「特徵太薄」**。
- RL proxy（policy gradient）：同樣打不過，且過擬合差 6 倍但 valid IC 收斂同一 **~0.05 天花板**。
- **這道牆是訊號的性質，與學習器、範式無關。**

---

## 【7:00–10:00】診斷深潛：為什麼是 0.05？

用戶兩個到位的方法學問題：

**Q：valid IC 低是不是 train/valid 分布差太大？** → 三聯診斷（domain-AUC + PSI + IC train-vs-valid 變號）：
covariate shift 只中度（AUC 0.64-0.69），真兇是 **concept drift**——2022 熊市 valid 有 4/10 強特徵 IC 變號。
valid IC 追隨「關係穩定度」非「輸入相似度」。根因 = **訊號 regime-conditional + 池內只 1 個熊市，無法訓練熊市選股器**。

**Q：換 walk-forward 還有分布差嗎？rolling window 大小影響？** → 實測**修正我自己的直覺**：相鄰 fold
domain-AUC 高達 0.94，**換 WF 消不掉分布差**；但 IC 與分布差**解耦**（確認 concept drift）。window 大小：
**短窗（1-2y）median IC 為負**（過擬合單 regime）、**長窗（3-4y）才轉正**——regime-conditional 訊號要長窗（與常規相反）。

---

## 【10:00–11:30】Path A 收尾：強制重做也是同一答案

用戶下「強制重做」指令。我以 walk-forward 為主協定重評 + 補齊唯一缺口（RL-WF），整合成
**sup × RL × single × walk-forward 2×2 矩陣，四格全部一致**：模型選股無法 robust 贏 equal-weight。
**Path A 確定 NoGo**——不是失敗，是精確告訴我們「選股走不通」，為 Path B 鋪路。

---

## 【11:30–14:30】Path B：轉折點

設計優雅：`w ∝ softmax(分數/τ)`，**τ=∞ 即 equal-weight、τ→0 即 Path A 硬選股**。掃 τ = 問「往模型預測 tilt
有沒有任何幅度能贏？」結果清晰**劑量反應**：小-中度 tilt（τ=1.5-3）**贏**、過度集中**崩**。

對抗驗證：跨 4 窗 100% 正、長窗 Δ+0.19~0.34 遠超雜訊地板、**fold 勝率 64-73% + per-fold 中位 Δ 正**（廣泛非少數驅動）。
→ **saga 第一個 robust 贏 equal-weight 的結果。** 為何 B 成 A 敗：硬選股全押 regime-conditional 弱訊號→翻就崩；
軟 tilt 用分散當地板、弱訊號當小加成→不賭身家。**equal-weight 可超越，但方式必須保留分散。**
補 RL 臂：又一次 **RL≤supervised**（edge 在 predict→tilt，不在 RL）。

---

## 【14:30–16:30】Frozen Test：加冕

預先鎖定贏家（W=48, τ=1.5），test split（2024 起）**只評一次**、rolling walk-forward 嚴格無未來。

> **tilt Sharpe +0.645、Sortino +0.755、日勝率 54%、fold 勝率 71%、年化 +24.2%、MaxDD −38.9%** ★ GO ★

最強紀律訊號：**dev Δ+0.128 ≈ test Δ+0.129，零退化** → 乾淨泛化，非過擬合。**saga 首個 OOS-confirmed 配置 edge。**

---

## 【16:30–18:00】⚠️ 退一步：這是 alpha 還是 beta？（最該誠實面對）

我加了一條對照——**大盤 buy-and-hold（34 標的恆做多等權、零擇時零模型）**：

| | Sharpe | Sortino | MaxDD | 年化 |
|---|---|---|---|---|
| Path B tilt（冠軍） | +0.645 | +0.755 | −38.9% | +24.2% |
| equal-weight TSMOM | +0.517 | +0.606 | −49.5% | +19.9% |
| **大盤 buy&hold** | **+0.833** | **+1.153** | **−28.9%** | +19.9% |

**驚人結論：純跟大盤的 risk-adjusted 表現勝過我們加冕的冠軍**（Sharpe 0.83 > 0.65、Sortino 1.15 > 0.76、回撤淺一半）。

雙層解讀：
1. **框架內**：tilt 贏 equal-weight TSMOM（Δ+0.13）——成立。
2. **退一步**：整套 TSMOM 擇時+tilt 在這個**多頭**裡輸給 naive buy-and-hold → **campaign 未證明對「大盤」有 alpha**；
   冠軍絕對報酬大半是 **beta**。2024-26 不間斷多頭，**beta 為王**，方向擇時只減損 risk-adjusted。
3. **regime-conditional**：buy-and-hold 無下檔保護、熊市必崩；擇時的避險價值要在**含熊市**的 regime 才浮現（**本次未測**）。

---

## 【18:00–19:00】方法學收穫（含 input 表徵）

- **selection 天花板 model-and-paradigm agnostic**（GBDT≡RL，valid IC 都 ~0.05）。
- **concept-drift 三聯診斷法** + **regime-conditional 訊號要長窗**——可重用於任何 campaign。
- **input 表徵不是瓶頸**：用戶質疑「input 是 snapshot 非序列」→ 實測時序窗 K（堆疊過去快照）：
  K=2 Δ 噪音內、K=3 過擬合崩 → **V3 多尺度特徵已吸收時序訊號，snapshot 充分**。GBDT 必為 2D；
  忠實序列 RL 先驗也難改變結論（綁定約束是 signal 天花板 + regime cycle + 小資料 8.2MB/2290 樣本，非表徵）。

---

## 【19:00–20:00】總結、邊界、下一步

**一句話**：模型**能**贏 equal-weight 的配置，但**唯一**方式是固定方向（規則）+ 保留分散 + 軟權重 tilt。
選股(A)、方向(B2)、RL、時序表徵——都不是價值來源。模型只在 **sizing/權重軸**加值。

**誠實邊界**：① frozen 7 folds 小樣本；② **test 期良性多頭，buy-and-hold 反而更優、熊市未測**；
③ 幅度 modest（+4.3%/yr）、supervised-specific。

**下一步**：live-forward 監測這個 book，累積 OOS（**特別是等下一個熊市**），驗證擇時/tilt 的避險價值是否浮現，
再決定是否部署。**九條 L-CAA Lesson 已升 baseline.md。**
