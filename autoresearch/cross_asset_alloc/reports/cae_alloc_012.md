# cae_alloc_012 — FROZEN TEST：Path B supervised tilt 加冕 ★★ GO ★★

## 1. 觸發 / 假設

campaign 核心承諾：把 Stage B1 supervised 贏家在**從未動過的 test split（2024-01+）單次評估**。
紀律（_common.md §7.1）：預先鎖定設定（不再看 test 調），rolling walk-forward 穿 test 期、每 fold 只用其前
W 窗訓練（嚴格無未來洩漏）。工具 `alloc_b1_frozen.py`。

**預註冊主設定（鎖定）**：GBDT predict→softmax-tilt **τ=1.5**、長窗 **W=48**。
**判定門檻**：Δ(tilt−equal) > 0.10 且 fold 勝率 > 50% → GO。

## 2. 結果（cae_alloc_012_frozen_test_v3.tsv）

**★ PRIMARY W=48 τ=1.5（2024-01-11→2026-04-09，7 folds）**

| 指標 | tilt | equal | Δ |
|---|---|---|---|
| Sharpe | **+0.645** | +0.517 | **+0.129** |
| 年化報酬 | +24.2% | +19.9% | +4.3%/yr |
| fold 勝率 | 71% (5/7) | — | — |

→ **★★ GO 加冕 ★★**（Δ+0.129 > floor 0.10 且勝率 71% > 50%）

**次要敏感度（附呈）**：W48 τ3.0 Δ+0.070(71%)；**W60 τ1.5 Δ+0.262(86%)**；W60 τ3.0 Δ+0.131(86%)。四設定全正向。

## 3. 判讀

1. **edge 乾淨泛化、零退化**：walk-forward dev Δ（cae_009 W48τ1.5 = +0.128）與 frozen test Δ（+0.129）
   **幾乎完全一致** → §7 test/valid ratio ≈ 1.0（落 [0.7,1.3] 通過帶），無 walk-forward 過擬合。
2. **saga 首個「OOS 加冕」的配置結果**：在真正凍結的 2024-2026 上，模型配置 tilt 贏 equal-weight Δ+0.13 Sharpe
   / +4.3%/yr，71% fold 勝率，且窗/τ 敏感度全一致（長窗更強）。正面回答 campaign 命題：
   **「模型能贏 equal-weight 的配置」= YES，但方式必須保留分散（軟 tilt 非硬選股）。**

## 4. 誠實 caveat（加冕 ≠ 無限上綱）

- **7 test folds = 小樣本**：binomial p(≥5/7)≈0.23 個別不顯著；GO 靠 Δ>floor + 跨設定一致 + dev/test 一致，
  非單一強顯著。信心為「穩健中等」非「壓倒性」。
- **test 期（2024-2026）為 crypto+equity 順風 regime**：無大熊市。cae_005 已證訊號 regime-conditional →
  此 OOS 確認在**良性 regime**，熊市行為未測（誠實上限）。
- **modest magnitude**：+4.3%/yr、Δ+0.13 Sharpe；且 supervised-specific（RL 未複現，cae_011）。

## 5. 決策

`Keep`（**frozen GO 加冕**）。Path B supervised tilt = cross_asset_alloc 的正向結論，也是 saga 首個
OOS-confirmed 的配置 edge。值得 live-forward 監測。下一步：B2 開放方向（multi_longShort）是否加分，
或收 campaign + 升 baseline.md Lesson。
