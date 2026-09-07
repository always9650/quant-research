# Closure — well_gen11（多尺度一致井）

> **Status: CLOSED — GateFail at Phase 2（2026-09-07）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 315b4b1（設計選項採建議欄，用戶裁決開井授權）。
> 把 W1v2_full 的 agree(168, 720) 一般化為 H={72,168,336,720,1440} 五 horizon 符號投票：主臂 A3 vote 對 W1v2_full Δ −0.003；唯一過 gate 的 A4 band(336∧720) +0.267 在鄰近 horizon（240 / 480 / 960）全敗 = 孤立峰值（選擇效應）→ 不立案。北極星生成清單 (a)–(d) 全部測畢。

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | sig168 / sig720 與段表逐段一致 1.000；五 horizon 全定義；agree720 比例 0.662 |
| P1 | n_agree 5/5 組獨大（+56 bps、Sharpe 2.14；其他組 ≤ +8 bps）；各 horizon 單獨 agree：336h +0.373（貼 shifted p95、ex-2021 +0.42）、720h +0.433（已知）、72h +0.274（貼線）、1440h +0.280（< shifted、ex-2021 負）→ Go |
| P2 | @full（Δ 與 null 對含 agree720 參照；shuffled 於 agree720 分組內、shifted 只平移 720 外 horizon）：**A3 vote −0.003**、A2 +0.161（邊緣）、A1 unanimity +0.453 但曝險 0.267、A4 band +0.267（過 gate）、A5 +0.039、A6 −0.047、A7 +0.186（邊緣）；**A4 鄰域：240h +0.083 ≤ null、480h −0.139、960h −0.201 → 確認失敗** |

## 預測對照（凍結 P-1～P-5）
| 預測 | 結果 |
|---|---|
| P-1 單調；A4 / A5 ≤ null | 單調成立（頂端獨大）；A5 成立；A4 反預測但鄰域確認失敗 |
| P-2 A3 @full ≤ null | **成立** |
| P-3 72h 拖累、A6 > A3 | **反預測**（dev 上 72h +0.274；L-UNI-03 的 72h 失效屬 2025-26 frozen，不可再驗） |
| P-4 unanimity 容量換 Sharpe | **成立**（expo 0.267、ann% −9.5%） |
| P-5 出水 | 否 |

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**多 horizon 符號投票 × W1**（agree720 已吸收可變現部分；額外 horizon 只在孤立點過 gate）。
- Lesson：**L-WG11-01**（見 baseline §C）。
- 記錄件：band(336∧720) 取代 agree720 於 full 載體 Δ +0.267 / 4/4 年 / 7/9 幣，但 horizon 鄰域全敗——**只作 live shadow 並列觀察（零倉位變更）**，與 FOMC 棄權、keep vs no-keep 同列。

## Open threads
- 北極星 2026-09-05 生成清單 (a) vol 狀態 / (b) 棄權 meta-label / (c) path-signature / (d) 多尺度一致 **全部測畢無新井**；W 家族載體變體（agree / keep / vol_size / band）亦飽和。下一步依 §★ 協定 = 回報「當前價格內模態已窮盡」，議新 observation 模態（先過離線 oracle-MI gate）或 live-forward 累積讀數。
- 方法學：規則載體變體的 null 必須對「含既有濾網的參照」構造（分組內置換 / 只平移新增資訊），否則取代型臂會得到負 null 帶而機械過 gate；horizon 型宣稱必附鄰域平滑檢查。

## 工具 / 資料
`tools/well_gen/wg11_run.py --phase p0|p1|p2`（import wg8/wg9 common；零模型）；輸出 `reports/wg11_p{0,1,2}.md`、`p1_horizons.tsv`、`p2_arms.tsv`、`p2_band_neighbourhood.tsv`、總判讀 `wg11_read.md`。
