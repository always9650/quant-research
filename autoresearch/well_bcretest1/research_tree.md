# Research Tree — well_bcretest1（修儀器重測 BC × raw-vs-feature 可分性 × break-even 篩子）

ROOT：2026-09-18 用戶裁決開井（prompt 48b9042、spec 凍結 217d77a）。承 L-S6B-03（克隆率 0.99 = 起點記憶）/ L-WTS1-01 (e)（好壞觸發只由 vol 決定）/ L-S5-03 / L-LH1-01 / L-SSL01。三段：P1 同一批 6b 好 / 壞觸發換 raw OHLCV 視窗當觀測（vs v5 工程特徵 vs 兩者 + ATR15 vol 基線）→ P2 flag-gated 隨機起點 reset 重訓 demo 臂、轉換層 recall / precision@n 配 chance baseline → P3 W* = 2c/(μ−h) 篩子入 `_common.md`。

├─◐ P1 | raw 走勢視窗是否比 v5 特徵更可分（12 臂 × 4 折 × 9 輸入 + 5 補充） | P0 48/48 逐格對帳；**FEAT ≈ VOL（+0.003）**、σ 標準化的 raw 臂 −0.036～−0.043（14/48 < 帶）= 拿掉 vol 水位後走勢形狀 AUC 0.50–0.51；補回兩個 vol 標量後 raw ≈ FEAT ≈ VOL（−0.004～−0.021 帶內）；COMB 無互補（−0.03）；CNN = GBDT、240 = 60；凍結規則 `mixed`（C-C 差 vol 條款）、機制上 C-A；P1-1 字面 ✗、P1-0/2/3/4/5 ✓ | GateFail → [p1](reports/wbr1_p1_sep.md)
├─◐ P1 supp-2 | 種植標籤（Y = raw 視窗確定函數）單獨量 φ 損失（用戶裁決） | v5 對位置 / 動量 / 相對 vol 無損（≥ 0.96）；**絕對 vol 水位 0.87、3 根實體 0.91、15 根影線不對稱 0.85 = φ 有損 0.09–0.13**；合 P1 主表 ⇒ 丟掉的形狀與 Y_6b 無關；open thread：保留未正規化 log σ 通道 | Record → [p1 §8](reports/wbr1_p1_sep.md)
├─✗ P2 | 隨機起點 reset 後 BC 轉換層 recall@3 ≤ 2× chance？（flag-gated `run.random_episode_start` 9ed6411、smoke 逐 bit；`s6b_transition_timing --train-windows` 170e331；3M 步 1 次） | **train 10 窗 ρ 中位 0.78–1.06、valid 0.88–1.11、> null ≤ 2/10（P2-1 ✓ 強）**；固定起點前 50k 的 ρ 25.8 / 11.4 → 0.6–1.7、agree 0.90 → 0.31–0.42（P2-2 ✓）；π 轉換/日 2.1–2.7× demo 但 best1310k 0.35×（久抱型，P2-3 部分 ✗）；經濟三口徑 rs = ref（ladder-argmax −60.6 vs −63.8、median 總損益 −15.0k vs −15.6k、破產 17/18 兩邊）；eval initial_balance 10,000 ⇒ Best `2955` = −70 % 非獲利 | GateFail → [p2](reports/wbr1_p2_bc_retest.md)
└─⏸ P3 | break-even 篩子入 `_common.md` | 待裁決 | —
