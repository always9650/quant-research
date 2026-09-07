# Closure — well_gen9（止損柵欄 first-passage meta-label 井）

> **Status: CLOSED — GateFail at Phase 2（2026-09-07）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 87fa19a。
> 把「只止損不止盈」的 triple-barrier 當 **label**（W1 段 24h 內是否先觸 −1.5σ_d，4h High/Low 首觸）而非出場規則：統計上**可預測**（A-path AUC 0.64，路徑家族三折 > A），但預測出的高風險段**正是 W1 損益最高的段**（P 頂十分位 mf +44～+49 bps）→ 棄權 / 縮倉 21/21 格 ≤ null，機械止損零增量。統計可預測 ≠ 經濟可變現（L-WG7-01 / L-WG8-01 第三度同構）。

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | 路徑用 W1 同源 4h npy（OHLC），seg_fwd 恆等零差；基率 0.109 逐年 / 逐幣穩定；觸柵段 −695 vs 未觸 +104 bps；無前視（回看 −0.03 / 未來拷貝 +0.999） |
| P1 | **Apath +0.0061 Go（2/3 折，AUC 0.64）**、A +0.0020 貼線；Apath − A 三折 +0.014 / +0.004 / +0.009；r168_hi 最強（+0.018）；72h / 1.0σ / mae24 更薄；P3 植入只有路徑臂可解（+0.090 vs A −0.038） |
| P2 | Apath abst q0.8 @w1v2 **−0.404** / @nokeep −0.271 / @full **−0.496**（null p95 +0.07～+0.19）；sizing / mae24 回歸 / 交集 / A 臂全負；機械止損 @nokeep −0.110、@full −0.023、@w1v2 +0.144 但 ex-2021 −0.003；歸因線 0.18–0.21 ≪ 0.50 |

## 預測對照（凍結 P-1～P-5）
| 預測 | 結果 |
|---|---|
| P-1 A MI +0.02～+0.05；Apath − A ≤ +0.005 | **兩半不符**：A 僅 +0.002；Apath − A +0.009（路徑家族有增量，來源 = weekend + hl_ratio 的 vol timing） |
| P-2 mae24 A > null；r168_hi 最高 | A ≈ null；r168_hi 成立 |
| P-3 機械止損 ≤ 0；棄權 @W1v2 可能 +0.1～+0.3；@full ≤ null | 機械止損成立；**棄權 @W1v2 反向 −0.40**（非過 gate 而是顯著更差）；@full 成立 |
| P-4 corr(P, fwd) ≈ 0；corr(P, \|fwd\|) > +0.2；corr(P, σ*/σ) < −0.3 | −0.008 成立；+0.150 同號偏小；**−0.065 不成立**：P 與 vol_size 近正交——不是被 sizing 吸收，而是 vol timing 對趨勢載體本就無用 |
| P-5 出水條件 | 僅 Apath − A > +0.005 成立，其餘全敗 → 不出水 |

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**first-passage / MAE 類路徑 label × W1 段級棄權與 sizing**。連同 wg7（vol 狀態）、wg8（段損益符號）：W1 段級「第二模型」三種目標（vol 狀態 / 損益符號 / 不利偏移）皆不可變現，**校準+棄權井對 W1 段級全面收口**。
- Lesson：**L-WG9-01**（見 baseline §C）。

## Open threads
- 路徑家族的資訊 = 週末日曆 + 前 24h intrabar range，皆 vol timing；若要用，只能作**vol 預測**（範圍型），非棄權。反向假設（高 P 段加倉）= 事後生成、等價 vol targeting 反轉，不立案。
- 北極星順序下一井：path-signature（新編碼）→ 多尺度一致。本井已證 summary-stat 路徑特徵（MAE/MFE/首觸）零貢獻，path-signature 井應以**方向以外**的目標或跨標的關係為 label，否則預期同構。
- 5 seed 在此讀出器為確定性：HGB `random_state` 只經 sklearn `early_stopping='auto'`（擬合 > 10,000 筆）生效，wg9 各折擬合 ≤ 8,834 筆 → 逐 bit 相同；wg8 的 seed 離散來自 K0 fold 2（13,296 筆）單折（已補記於 wg8 closure）。後續 well 的 seed 穩健性改以 bootstrap 折界或 HGB 子抽樣 / `max_features` 提供擾動，或明確關閉 early stopping。

## 工具 / 資料
`tools/well_gen/wg9_{common,p0_audit,p1_probe,p2_econ}.py`（flag-gated、獨立於訓練 pipeline；段表 / 讀出器 / 經濟會計以 import 重用 wg7_common / wg8_common）；路徑 `Datas/universal/{SYM}_4hour.npy`。輸出 `reports/p0/`、`reports/p1_main/`、`reports/p2_main/`（arms / seeds / msp_bands / p_deciles / importance / diag）。
