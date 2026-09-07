# Closure — well_gen8（棄權 meta-label 一般化井）

> **Status: CLOSED — GateFail at Phase 2（2026-09-07）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 e800990。
> 把 R-CT01「校準+棄權」推廣為 W1 段級第二模型（y_net / y_mag、K0/K1/K2、校準切片 τ、shuffled-keep null）：對 W1v2（只 vol-size）有 wg2 keep 量級的增量，對 **W1v2_full（含 agree + keep）全 ≤ null** → 一般化 = 重做 wg2 meta-keep，依預登記不立案。副產物：wg2 keep 的 dev 邊際本身對折界 / 模型正則化 / HGB seed 脆弱。

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | y_net 會計逐段 = wg7 basket / wf1 arm_net；purge ≥ 視界；對映零前視；funding 只翻轉 0.47% 段符號；K2 只 fold 1/2 可讀 |
| P1 | **y_net 三臂全 ≤ null**（K0 −0.003、0/3 折；AUC 0.53）；y_mag K0 +0.016（2/3）形式 Go；K1 / K2 邊際 ≤ 0；唯一 > null 分層 = \|r_168h\| **高**三分位；P1_flat +0.41、P3 弱植入 +0.03 三折可讀 |
| P2 | @W1v2：y_net +0.017 ≤ null 0.171；y_mag 棄 loss 類 +0.24～+0.35 過 gate（5 seed 5/5）≈ keep_wg2 +0.27；@**W1v2_full：全 ≤ null**（y_net −0.110 / y_mag −0.140 / msp top1% −0.081；5 seed 0/5）；MSP top 1% 段 +97 bps、正確率 0.64 = 最好的段 |
| supp | wg2 程序（預設 HGB、train τ、年度 WF）+0.27 → 同程序 K=3 折 +0.05 ≤ null → 正則化+校準讀出 ≈ 0；年度 WF 換 seed +0.05～+0.32（gate 3/5） |

## 預測對照（凍結 P-1～P-5）
| 預測 | 結果 |
|---|---|
| P-1 K0 於 y_net 過 null（+0.005～+0.02）；K1 / K2 邊際 < +0.002 | **前半不成立**（−0.003、0/3）；K1 成立（−0.015）；K2 vs K1r +0.008 但兩者皆 ≤ null（無實質） |
| P-2 對 W1v2 Δ ≈ wg2 量級；對 W1v2_full ≤ +0.05 且 ≤ null | **成立**（y_mag @W1v2 +0.24～+0.35；@full −0.14～+0.07 全 ≤ null；y_net 連 @W1v2 都 ≈ 0） |
| P-3 y_mag 不優於 y_net | **反預測於 W1v2**（y_mag 過、y_net 不過：loss 類帶幅度資訊）；於 W1v2_full 兩者同零 |
| P-4 MSP top 1% 不為負、棄之無增量 | **成立**（+97 bps；棄 top 1% 兩載體皆負） |
| P-5 \|r_168h\| 低三分位 K0 MI 最高 | **反預測**（唯一 > null 層 = 高三分位；低層 ≤ null） |

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**棄權 meta-label × W1 段級**（段損益符號不可學；幅度類 label 的棄權 = vol / 延伸濾網，被 vol_size + agree + keep 吸收）。校準+棄權井（R-CT01）不推廣到 W1 段級。
- Lesson：**L-WG8-01**（見 baseline §C）。

## Open threads / 待裁決
- **wg2 meta-keep 脆弱性**：live W1v2 配方含 keep；dev +0.27 為年度折 × seed 0 的一次實現，程序擾動下 +0.05～+0.32。**用戶裁決（2026-09-07）：live shadow 並列監測 keep vs no-keep**（W1v2 = sig × agree × vol_size；agree 單獨 +1.76 vs full +2.03 的差即 keep 的 live 賭注），只記錄不改倉位，零新 frozen 讀取；worktree 已合併（dc1e84e）。
- 北極星順序下一井：path-signature（新編碼）→ 多尺度一致；另一 agent 之 sl_hit first-passage 井已改編 well_gen9。

## 補記：「5 seed 5/5 / 0/5」讀數的意義（2026-09-07，wg9 結案後用戶要求）
- 讀出器 HGB（`probe_three_arm.hgb`）無子抽樣；`random_state` 唯一生效途徑是 sklearn `early_stopping='auto'`——**擬合樣本 > 10,000 時**才啟動並隨機切 10% 驗證集。實測：K0 fold 2 擬合 13,296 筆 → seed 間預測差 max 0.13；fold 0/1（≤ 9,627 筆）與 wg9 全部折（≤ 8,834 筆）seed 間差 **0.0**（逐 bit 相同）。
- 因此 P2 的「5 seed」= **只有 fold 2 的 early-stopping 驗證切分在變**，非五個獨立模型；y_mag @W1v2 +0.24～+0.35（5/5）與 @W1v2_full −0.07～−0.17（0/5）的結論不變（同號），但其離散帶反映的是單折的隨機驗證切分敏感度，不可解讀為「模型層穩健性」。supp (D) 的 wg2 年度 WF keep seed 離散（+0.05～+0.32）同理：wg2 模型 max_iter=200、全期訓練 > 1 萬筆 → early-stopping 切分即為變異來源，「keep 脆弱」的正確描述 = **對 early-stopping 的隨機驗證切分脆弱**（仍屬程序擾動，結論不變）。
- 後續 well 的 seed 穩健性判準改為 bootstrap 折界或 HGB 子抽樣 / `max_features`，或明確關閉 early stopping 以消除此隱性隨機源（wg9 closure 方法學條）。

## 工具 / 資料
`tools/well_gen/wg8_{common,p0_audit,p1_probe,p2_econ,p2_supp}.py`（flag-gated、獨立於訓練 pipeline；讀出器沿用 xasset，段表 / funding 沿用 wg7_common / wf1_run；K2 二階量以 `wg8_common.wg7_oos_probs` 重算 wg7 A 臂 OOS 機率，不引入 ssl 堆疊）。輸出 `reports/p1_main/`、`reports/p2_main/`（arms / supp / msp_bands / p1_deciles / diag）。
