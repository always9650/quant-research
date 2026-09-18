# Research Tree — well_bcretest1（修儀器重測 BC × raw-vs-feature 可分性 × break-even 篩子）

ROOT：2026-09-18 用戶裁決開井（prompt 48b9042、spec 凍結 217d77a）。承 L-S6B-03（克隆率 0.99 = 起點記憶）/ L-WTS1-01 (e)（好壞觸發只由 vol 決定）/ L-S5-03 / L-LH1-01 / L-SSL01。三段：P1 同一批 6b 好 / 壞觸發換 raw OHLCV 視窗當觀測（vs v5 工程特徵 vs 兩者 + ATR15 vol 基線）→ P2 flag-gated 隨機起點 reset 重訓 demo 臂、轉換層 recall / precision@n 配 chance baseline → P3 W* = 2c/(μ−h) 篩子入 `_common.md`。

├─◐ P1 | raw 走勢視窗是否比 v5 特徵更可分（12 臂 × 4 折 × 9 輸入 + 5 補充） | P0 48/48 逐格對帳；**FEAT ≈ VOL（+0.003）**、σ 標準化的 raw 臂 −0.036～−0.043（14/48 < 帶）= 拿掉 vol 水位後走勢形狀 AUC 0.50–0.51；補回兩個 vol 標量後 raw ≈ FEAT ≈ VOL（−0.004～−0.021 帶內）；COMB 無互補（−0.03）；CNN = GBDT、240 = 60；凍結規則 `mixed`（C-C 差 vol 條款）、機制上 C-A；P1-1 字面 ✗、P1-0/2/3/4/5 ✓ | GateFail → [p1](reports/wbr1_p1_sep.md)
├─⏸ P2 | 隨機起點 reset 後 BC 轉換層 recall@3 ≤ 2× chance？ | 待裁決 | — 
└─⏸ P3 | break-even 篩子入 `_common.md` | 待裁決 | —
