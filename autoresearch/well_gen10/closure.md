# Closure — well_gen10（path-signature 編碼 × 關係型 label 井）

> **Status: CLOSED — GateFail at Phase 1（2026-09-07）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 bc1316a（設計選項由執行 agent 採建議欄，用戶「執行下一步」授權）。
> 把「特徵 = summary statistics」換成 log-signature（level 3、4 通道：t / asset / BTC / vol clock、42 根 4h + 6 根短窗），label 一律關係型（橫斷面超額 cs24 主、alt-vs-BTC ll24、橫斷面 rank 三分位 csrank24；dir24 只作已知 null 參照）。**主 label 三臂全 ≤ null；植入 Lévy-area 順序結構 signature 三折可解（+0.225 vs S0 +0.060）→ 編碼有力、觀測無訊號。**

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | signature 恆等 PASS；BTC 通道無前視；**橫斷面修正**：段表同 ts 只有 2 或 5 個 rebalance 成員（各幣相位不同）→ 改用同 ts U9 全體 24h 前瞻報酬（恆 9 成員，seg_fwd 自身列逐段相等） |
| P1 | cs24：S0 −0.003 / SIG −0.007 / SIG+S0 −0.008（0/3 折；AUC 0.50–0.51）；ll24 全負、BTC 衝擊層更負；dir24 −0.026～−0.055（signature 高維過擬合更深）；csrank24 S0 +0.0035（3/3，橫斷面 7 日相對強弱延續 cs_z42 主導）但 SIG 邊際 −0.001；P1_flat 3/3；P3_levy SIG +0.225 ≫ S0 +0.060（邊際 +0.165 三折） |
| P2 | 未進（主 label 未過 Go；csrank24 為次 label 不觸發） |

## 預測對照（凍結 P-1～P-5）
| 預測 | 結果 |
|---|---|
| P-1 S0 於 cs24 ≈ null；dir24 全 ≤ null | **成立** |
| P-2 SIG − S0 ≤ +0.002；P3 SIG ≥ +0.05、S0 ≤ null | 前半成立；SIG +0.225 成立；**S0 +0.060 未 ≤ null**（Lévy area 與報酬乘積相關，summary 可部分推得，SIG 邊際仍 +0.165） |
| P-3 BTC 衝擊層 ll24 MI 高於全體 | **不成立**（衝擊層 −0.044 / −0.028） |
| P-4 / P-5 | 未進 P2；出水條件第一項即敗 |

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**path/log-signature 編碼 × 4h 橫斷面 / lead-lag 標籤**（順序與交互資訊對關係型標籤零增量；L-XDA01 由日線推廣到 4h 路徑）。
- Lesson：**L-WG10-01**（見 baseline §C）。

## Open threads
- 北極星「新編碼」方向：signature 已測（本井）、自監督嵌入已測（L-SSL01）、跨標的 attention 已測（L-XDA01）→ 價格內編碼軸對方向類**與**關係型標籤皆收口。剩餘未測 = (d) **多尺度一致**（只在多 horizon 同號時算訊號；屬規則載體變體，非表徵）。
- 若再用 signature：取 Lyndon 基底 / level 2 控維（104 維於無訊號 label 校準稅 −0.03～−0.05）；用途限非方向結構（如 P3 型順序偵測）。
- csrank24 薄訊號（+0.003 nats、cs_z42 動量延續）= cross_asset_alloc tilt 已知結構的 4h 影子，不足以撐新井。

## 工具 / 資料
`tools/well_gen/wg10_{common,p0_audit,p1_probe,p1_supp}.py`（純 numpy signature：Chen 恆等式 + 截斷 tensor log；import 重用 wg8/wg9 common）；輸出 `reports/p1_main/`（rows / strata / summary / supp_csrank_importance）。
