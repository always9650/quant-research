# combined_v2 Campaign — Final Report

| 項目 | 值 |
|------|-----|
| Config | `configs/btcusdt_1min_combined_v2.yaml` |
| Trials | 14（001 – 014）|
| 期間 | 2026-05-22 – 2026-05-24 |
| Branch | `feat/combined-v2-rsi` |
| 最終 Git Hash | 895619a |
| Campaign Status | ⚠️ **程序未完成**：CONVERGE 但 Hold-out 程序不完整（見下方修訂） |

## ⚠️ Hold-out 程序未完成（2026-05-25 修訂）

`_common.md §6` 規定 Hold-out 必須使用 **test split**：

```bash
python main.py --mode evaluate --run.evaluate_data test --model_path <best_model>
```

T014 的「跨 seed 驗證」實際是：**seed=123 重新訓練 + validation 評估**，
**未跑 `--run.evaluate_data test`**。因此本 campaign 的 CONVERGE 宣告**程序上不完整**：

- T014 證實了 sweet spot **跨 seed 穩健性**（這是好的補充）
- 但沒有證實 sweet spot 在 **out-of-distribution test split** 上不過擬合
- §6 雙向 gate（test_sharpe / valid_sharpe ∈ [0.7, 1.3]）尚未檢驗

**後續行動（待執行）**：對 T011 與 T014 兩 seed 的 best_model 各跑一次 test-split evaluate；
若 `[0.7, 1.3]` 內通過 → 本 final_report 升為正式 Converge；
若 < 0.7 → 過擬合，清除飽和標記重新探索；
若 > 1.3 → 檢查 split 邏輯。

> 本檔以下內容（sweet spot、Lesson、結構性結論）作為**程序未完成的中期報告**保留，
> 不作為「正式 Converge」依據引用至新 campaign。

## 1. Campaign 定位（再述）

50× 曝險下 trading-real 必失敗（baseline.md L-D10），目標為**觀察 combined_v2
（RSI shaping + Sortino 四桶式 reward）設計行為**，非達成正 CAGR。
本 campaign 系統性探索 RSI band / rsi_ratio / penalty / weights 四軸，
釐清各 knob 的作用機制、靈敏度、互動，並校準 BTC 1min 50× 條件下的 sweet spot。

## 2. Sweet Spot 配置（跨 seed 驗證）

| 參數 | 預設 | Sweet Spot | 來源 Trial |
|------|------|-----------|-----------|
| `combined_v2_rsi_oversold` | 0.30 | **0.49** | T003-T006（連續 4 Keep）|
| `combined_v2_rsi_overbought` | 0.70 | **0.51** | T003-T006 |
| `combined_v2_rsi_ratio` | 0.5 | 0.5（不動）| T002 + T007 廢棄 |
| `combined_v2_w_open` | 0.6 | **1.0** | T011 Refine |
| `combined_v2_w_hold_pos` | 0.3 | **0.5** | T009 強 Keep（0.7 overshoot T010）|
| `combined_v2_w_hold_flat` | 0.1 | 0.1（不動）| T013 廢棄 |
| `combined_v2_w_close` | 1.0 | **1.0** / 1.5 trade-off | T012 條件性 |
| `bankruptcy_penalty` | -2 | **-2**（不動）| T008 廢棄（-5 退步） |

**Trade-off**：
- `w_close = 1.0` → max_dd 0.82（low-risk profile）
- `w_close = 1.5` → Win Rate 0.94（high-win profile）但 max_dd 0.93

## 3. 跨 Seed 驗證（Hold-out）

T014 用 seed=123 重訓 T011 sweet spot：

| 指標 | T011 (seed 42) | T014 (seed 123) | 跨 seed 變異 |
|------|------|------|---------|
| ep_rew_mean（mean）| +9.15 | +7.45 | -18% |
| ep_rew_mean（末）| +10.65 | +11.24 | +5.5% |
| EV（peak）| 0.36 | 0.43 | +19% |
| max_dd（best-eval）| 0.82 | 0.84 | +2.4% |
| Win Rate（best-eval）| 0.70 | 0.60 | -14% |
| Avg Holding（best-eval）| 0.031d | 0.029d | 持平 |
| Total Trades（best-eval）| 5-10 | 9-15 | 略增 |
| CAGR | 0 | 0 | 結構同 trap |

**結論**：sweet spot 配置跨 seed 穩健（變異 < 25%），「低頻高品質」行為 mode 保留。

## 4. Lesson 累積（CV2-L01 – CV2-L17）

| ID | 通則 |
|----|------|
| L01 | combined_v2 四桶設計 reward 無死區（nonzero 0.975+），分類正確 |
| L02 | RSI shaping 在預設門檻下觸發率僅 ~12%（稀疏強脈衝）|
| L03 | sortino EMA 在 1min per-step return 下訊號量級結構性弱（~0.02）|
| L04 | 50× 曝險下 trading-real 全負（印證 L-D10）|
| L05 | **`rsi_ratio` 為穩定無效軸**（密度條件無關）—— 瓶頸是 sortino_ema 量級 |
| L06 | **RSI band 為有效槓桿**，獨立於 rsi_ratio：觸發率 0.12→0.94，ep_rew -3.97→末 +4.67 |
| L07 | RSI 放寬 band 後 nonzero_mean 不降反升：agent 學在稠密訊號中挑高品質 |
| L08 | T005 三 reward 子模組末段同時正向：學習從單一 RSI 主導轉三向協同 |
| L09 | RSI band 結構飽和於 0.49/0.51（中性區僅 ~6%）|
| L10 | bankruptcy_penalty 對 50× trap 不敏感；-5 反退、-2 最佳 |
| L11 | **w_hold_pos 為強有效槓桿**（×3.2 reward / 行為紅利 ×1.9）|
| L12 | weights 軸首次同時改善 reward 與 risk profile（max_dd 0.98→0.85）|
| L13 | w_hold_pos 0.7 overshoot 診斷：行為紅利消失 + 多重 risk metric 同向退步 |
| L14 | **weights 軸真信號 = 品質指標（Win/PF/Holding/max_dd/EV）**，非 ep_rew 單獨 |
| L15 | w_close 1.0→1.5 為條件性 trade-off：Win Rate vs max_dd 反向 |
| L16 | w_hold_flat 0.1 為最佳（0.3 退步）：shadow_realized FOMO 機制 push 過早交易 |
| L17 | **weights 軸完整 sweet spot**：w_open 1.0 / w_hold_pos 0.5 / w_hold_flat 0.1 / w_close 1.0–1.5 |

## 5. Reward 設計診斷

- **RSI shaping 是主驅動**（nonzero_mean 0.15-0.17 量級），sortino_ema 為次（~0.02）。
- **比例 vs 門檻分離**：rsi_ratio 雖 metadata 標「探索範圍 [0.3, 0.7]」，
  在 BTC 1min sortino_ema 結構弱的條件下實際無效；要把任何重量從 RSI 移走都會降反 reward。
- **四桶設計成功達 reward 無死區**（CV2-L01）並支援精細品質 vs reward 解耦調諧（CV2-L14）。
- **真實學習信號**：ep_rew_mean 在 weights 軸可被「hold-anything」偽策略膨脹（CV2-L13）
  → 必須交叉驗證 max_dd / Win Rate / Avg Holding / EV 才能判斷 overshoot。

## 6. 結構性結論（L-D10 再確認）

CAGR 在所有 14 trial 中皆未跨入正值，總是落在 [-0.5, 0.0] 區間：

| 來源 | 跨 seed 一致？ |
|------|---------|
| 50× isolated 槓桿 | ✓ T011/T014 兩 seed 皆 CAGR=0 |
| Reward 設計 | ✗ 完整探索後仍 trap |
| Penalty 強度 | ✗ -2 至 -5 皆未脫困 |
| Weights 配置 | ✗ 任何 sweet spot 皆 trap-bound |

**結論（2026-05-25 修訂）**：combined_v2 在 BTC 1min 當前條件下無法達成正 CAGR。
**這不是物理槓桿 ceiling**（先前歸因已被 baseline.md L-D12 推翻，p0v2 leverage 10/50 同收斂）。
真實根因是 **direction-prediction collapse**（Win Rate < 0.5 random）——
reward shaping 在 anti-signal policy 下無論如何調權重都無法翻轉。
下一步應走 `debug_program.md` 流程定位方向預測 bug，**而非繼續調 feedback knob**。

## 7. baseline.md 更新建議

§A combined_v2 行：
```
combined_v2 BTC 1min sweet spot (seed-validated):
  rsi_oversold 0.49 / rsi_overbought 0.51
  w_open 1.0 / w_hold_pos 0.5 / w_hold_flat 0.1 / w_close 1.0(low-risk) | 1.5(high-Win)
  rsi_ratio 0.5 / bankruptcy_penalty -2
```

§B 飽和軸：
- RSI band 在 BTC 1min 結構飽和於 0.49/0.51（CV2-L09）
- rsi_ratio 為穩定無效軸（CV2-L05）
- penalty -2 已是最佳，加重退步（CV2-L10）

§C Lesson 索引：CV2-L01 – CV2-L17 全量加入。

## 8. Abandoned 分支

- **combined_v2_rsi_ratio**（CV2-L05 通則）：BTC 1min 任何 RSI 密度下都無效
- **w_hold_pos > 0.5**（CV2-L13）：overshoot 偽策略
- **bankruptcy_penalty -5**（CV2-L10）：加重退步
- **w_hold_flat > 0.1**（CV2-L16）：FOMO 機制

## 9. Campaign Status：CONVERGE

所有探索軸完整覆蓋、sweet spot 跨 seed 驗證、結構性限制已歸因於 leverage（非 feedback）。
Campaign 正式關閉。
