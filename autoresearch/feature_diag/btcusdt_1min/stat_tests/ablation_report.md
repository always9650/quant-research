# BTC 1MIN v3 穩定特徵集 ablation 訓練驗證 — 結果報告

> 日期：2026-07-07（訓練當日完成 6/6 runs）
> 預登記協定：[`ablation_plan.md`](./ablation_plan.md)（判準於訓練前凍結，未變更）
> 上游：[`feature_stability_report.md`](./feature_stability_report.md)（統計層 stable-47 選集）
> 訓練：`configs/btcusdt_1min.yaml` + baseline.md §A 冠軍參數 + v3 cache，2M timesteps，
> sequential，主信號 tfevents `eval_on_valid_set/*`（valid = pre-2022 內部 30%；**test 未接觸**）

## 一句話結論

**三臂（A 全 94 / B stable-47 / C 僅剔 BB_Width×3）在 RL 訓練端不可分辨：6/6 runs 全部收斂到同一
always-hold 終態（Trades=0、DA=0.5、eval 指標全 0），交易期經濟全負（modal CAGR −1.0）。**
統計層的 stable-47「免費 OOS 改善」**不轉移**到 policy 層——不是因為特徵選擇錯誤，
而是 policy 在 ~0.8–1.0M steps 後放棄任何依賴觀測的行為，觀測子集自然無從產生差異。
根因 A（觀測缺 edge）主導一切，與 L-MO15 / L-SPOT01 dichotomy 完全一致。

## 六 runs 全覽（eval_on_valid_set，每 163,840 steps 一次，共 12 次）

| run | 交易期 evals（Total Trades 序列） | 崩潰時點（首次 Trades=0 後不再回升） | 交易期經濟 | ep_rew_mean 首→末 |
|-----|-----------------------------------|-----------------------------------|-----------|------------------|
| A_s42 | 30 / 14 / 7（evals 2–4） | **819,200** | CAGR −1.0 ×3；Sharpe −116 ~ −3 | −38.6 → −30.3 |
| A_s123 | 24 / 39 / 1 / 1（evals 2–5） | 983,040 | CAGR −1.0；819K lucky eval（1 筆、Sortino cap 100） | −36.7 → −30.4 |
| B_s42 | 4 / 15 / 5（evals 2–4） | **819,200** | CAGR −1.0 ×3；Sortino −5.6 ~ −8.5 | −37.8 → −36.4 |
| B_s123 | 35 / 10 / 1（evals 2–4） | **819,200** | CAGR −1.0 ×3；Sortino +0.9 → −16.4 | −37.3 → −33.8 |
| C_s42 | 20 / 2 / 19 / 12（evals 2–5） | 983,040 | 混合；819K lucky eval（12 筆、Sortino +9.8、CAGR 年化 artifact 5788） | −38.1 → −30.3 |
| C_s123 | 5 / 63 / 26 / 9 / 37（evals 1–5） | 983,040 | CAGR −1.0 ×4；327K lucky（CAGR +40 年化 artifact） | −36.9 → −34.5 |

崩潰後（~1.0M–2.0M steps）所有 runs 的所有 eval 指標恆為 always-hold 簽名
（Trades=0、Sortino/Sharpe/CAGR=0、DA h5/h30=0.5、WR=0、MDD=0），無一在後半程恢復交易。

## 預登記判準逐條判定

1. **B ≥ A？** 終態嚴格相等（兩臂皆 always-hold、指標全 0）。交易期軌跡上 B 也無優勢
   （總交易數 B 70 < A 117，臂內損失幅度同量級）。形式上「B 不劣於 A」成立，
   但**不構成「縮減降噪」的正面證據**——因為 A 本身沒有任何可保留的正訊號。
2. **訊號損失 vs 容量效應**：不適用。B 未劣於 A，且三臂 ep_rew_mean（訓練端 sortino 整形
   reward）皆同步從 ~−37 改善至 ~−30 ~ −36 —— 訓練 reward 與 eval 經濟解耦（重現 L-SPOT01），
   差異全在 reward-shaping 層不在觀測層。
3. **C vs A（BB_Width 零 trade-off 假說）**：終態相等 → 「剔除無損」成立。唯一臂級規律：
   C 兩個 seed 都比 B 兩個 seed 晚一個 eval 崩潰（983K vs 819K）且交易活動最多
   （C 總計 193 筆 > A 117 > B 70），A 橫跨兩種時點（819K/983K）。n=2 下這是暗示性而非結論性；
   且「多交易、晚崩潰」在全虧背景下不是優點，只是 policy 放棄得慢。
4. **Seed variance vs 臂間差異**：A 臂內崩潰時點即橫跨 819K/983K 兩檔（= 臂間全部變異範圍），
   交易數臂內變異（A: 51 vs 65；C: 53 vs 140）與臂間同量級 →
   **依預登記判準 5 判定：臂間無可分辨差異**。
5. **test 純度**：全程未接觸 2022-01 之後資料；亦無做 test 一次性 readout（終態全同、
   無任何選擇要驗證，消費 test 沒有資訊價值）。

## 詮釋（誠實邊界）

- **這不是「stable-47 沒用」，是「RL 這個消費者對觀測層無感」**。統計層三重複現的
  「穩定特徵篩選 = 免費 OOS 改善」在監督式讀出（IC/MI/GBDT probe）上是真的；
  但本系統的 PPO 在 sortino-shaped reward 下 1MIN 頻率找不到超過成本的 edge（根因 A），
  最優 policy 是 observation-independent 的 always-hold——任何觀測子集在這個終態下等價。
- **「IC/MI 非主導」原則的完整閉環**：統計 GO → ablation 訓練主導判準 → 訓練層 NoGo。
  本輪把「統計層 GO ≠ 經濟層 GO」從推論升級為實測：觀測空間縮減一半（94→47）
  對 RL 結果的影響 = 0，特徵工程軸對本 RL 系統已完全鈍化。
- **對後續 campaign 的操作意義**：
  (a) BTCUSDT `drop_column` 維持現行 BB_Width×3 預設即可（C 臂 = 預設；剔除無損已由訓練層背書，
      統計層漂移 + no_power 證據不變）；**不建議**把 stable-47 鎖進 drop_column——
      訓練端無收益，卻會讓未來任何觀測模態實驗少一半通道。
  (b) stable-47 的價值保留在**監督式/統計工作流**（Layer 1 gate、probe 基線、跨市場穩定性比較），
      不在 RL 觀測配置。
  (c) RL Go/NoGo 不變：唯一前進路徑仍是新資料模態（先過離線 oracle-MI gate ~0.1，L-MO19）。
- **協定限制**：2M timesteps（協定下限，非 3M 完整標準）、2 seeds/臂、單一 reward 設計
  （sortino）。但 6/6 runs 終態完全一致且與歷史 3M runs（fix_data、spot_oq34）同構，
  加跑 seed/steps 改變結論的先驗極低。

## 產出物 / 位置

| 項目 | 位置 |
|------|------|
| 本報告 | `stat_tests/ablation_report.md` |
| 預登記協定 | `stat_tests/ablation_plan.md` |
| tfevents（6 runs） | `runs/btcusdt_1min_v3_ablation_{A,B,C}_s{42,123}/` |
| 訓練 stdout | `logs/ablation_{A,B,C}_s{42,123}.out` |
| best_model（勿用於評價：lucky-eval 高水位，L-V01） | `saved_models/btcusdt_1min_v3_ablation_*/` |
| `Fit_Model.yaml` | 已還原 BB_Width×3 預設（ablation 期間逐臂暫時編輯，未提交） |
