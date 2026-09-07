# Research Tree — well_gen10（path-signature 編碼 × 關係型 label 井；北極星「新編碼」，用戶裁決順序第三）

ROOT：特徵 = summary statistics → **log-signature（順序 + 跨通道交互）**；label 一律關係型（cs24 橫斷面超額符號主、ll24 alt-vs-BTC / csrank24 次、dir24 已知 null 參照）；臂 S0 / SIG / SIG+S0；P2 為 W1v2_full 橫斷面 tilt。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 bc1316a。

├─✓ P0 | 路徑 / 橫斷面 label 審計 | signature 恆等（level-1 = 總增量、shuffle identity、t 通道 = 1）PASS；BTC 通道對齊無前視（corr(level-1, 未來) +0.07）；**發現段表同 ts 只有 2/5 個成員 → 橫斷面改用同 ts U9 全體 24h 前瞻報酬（恆 9 成員）**；cs24 基率 0.445、corr(cs24, dir24) 0.26 | Keep → [report](reports/wg10_p0_audit.md)
└─✗ P1 | S0 / SIG / SIG+S0 × 四 label × |r_168h| / BTC 衝擊分層（null 20） | **cs24 三臂全 ≤ null（0/3）**；ll24 / dir24 全負（SIG 高維更負）；csrank24 S0 +0.0035 形式過（次 label、橫斷面動量延續、SIG 零邊際）；BTC 衝擊層 ll24 更負（P-3 敗）；P1_flat 3/3；**P3 Lévy-area 植入 SIG +0.225 vs S0 +0.060（邊際 +0.165 三折）= 編碼有力、觀測無訊號** | **GateFail@P1**（P2 不進）→ [report](reports/wg10_p1_probe.md) · [closure](closure.md)
