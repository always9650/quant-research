# Closure — well_bcretest1（修儀器重測 BC × raw-vs-feature 可分性 × break-even 篩子）

> **CLOSED — P1 GateFail（mixed → C-A post-hoc）/ supp-2 Record / P2 GateFail / P3 Keep（2026-09-21）**。零 frozen；P1 零訓練、P2 3M 步一次。spec 217d77a。campaign #68。長文 [p1](reports/wbr1_p1_sep.md)（含 §8 種植標籤）、[p2](reports/wbr1_p2_bc_retest.md)、P3 = [_common.md §3.2](../_common.md#32-p-econ-01-持有長度-break-even-篩子預註冊必報零訓練)。
> 用戶問：克隆率修掉起點記憶剩多少？好走勢被 φ 丟了嗎？短單為何一直死？→ **剩 chance；φ 有丟但與 Y₆ᵦ 無關；W < 2c/(μ−h)。**

## 裁決表
| P1 | P1 supp-2 | P2 | P3 | 結論 |
|---|---|---|---|---|
| P0 48/48 對帳；FEAT − VOL **+0.003**、σ-norm raw −0.036～−0.043、補 vol 標量後 raw ≈ FEAT ≈ VOL、COMB 無互補 → 凍結規則 `mixed`、機制 C-A | φ 對位置 / 動量 / 相對 vol ≥ 0.96；**絕對 vol 0.87 / 3 根實體 0.91 / 影線不對稱 0.85** | 隨機起點後 recall@3 / chance train 10 窗 0.78–1.06、valid ≈ 1×；前 50k ρ 25.8 → 0.6–1.7；經濟三口徑 rs = ref | P-ECON-01 入 `_common.md`、五井死因統一 | **L-WBR1-01** |

## 預測對照
P1-0 ✓、P1-1 ✗ 字面（raw 更差而非更好；補回 vol 後 ✓ post-hoc）、P1-2 邊緣 ✓、P1-3 ✓、P1-4 ✓、P1-5 ✓；P2-1 ✓（強）、P2-2 ✓、P2-3 部分 ✗（best1310k 久抱型 0.35× demo）。

## 可帶走的事實
1. **I(Y₆ᵦ ; φ(X)) ≈ I(Y₆ᵦ ; X) ≈ I(Y₆ᵦ ; vol)**：139 維 ≈ 一個 ATR15；去 vol 的走勢形狀 AUC 0.50。φ 確實丟微結構（0.09–0.13）但 X ⊋ F 與 I(Y;X) ≈ I(Y;F) 同時成立 ⇒ 丟的與 Y₆ᵦ 無關。用戶假設的正確版本：φ 有損，但那不是 6b「好走勢」的載體。
2. **克隆率 = 起點記憶**：固定起點下 π 學 π(a|t)；隨機化後轉換層 ≈ chance、配對延遲無相位。= 1 的推論：π(a|φ(X)) 只能學 P(a|vol)。「教得會」終讀 = 背得起、學不會。
3. **經濟三口徑不動**：ladder-argmax −60.6 vs −63.8、median 總損益 −15.0k vs −15.6k（L-AU1-01 破產下限）、破產 17/18；Best-artifact 6.7× = 選擇假象。eval `initial_balance` 10,000 ⇒ Best 2955 = −70 %。
4. **短單死因 = 一條不等式**：W > W\* = 2c/(μ−h)；型 (i) μ > 0 但 W 太短、型 (ii) μ ≤ h；μ(W) 隨 W 衰減、h 於高費率 regime 可單獨判死。

## P-ECON-01 事後對照（五井）

> 不等式與條款見 [principles/cost_model.md §1](../principles/cost_model.md#1-break-even-持有長度)（權威版本）。本表把 S6 / wsat1 / wts1 / wv1 / s6_maker1 五口短單井的死因寫成同一條事前不等式的事後對照，是 P3 的產出證據，留在本 campaign closure。

| 井 | W (h) | μ_cond (bps/h) ≈ gross/筆 ÷ W | c | h | W\* | 死因型 |
|---|---|---|---|---|---|---|
| S6 15min 反轉族（hammer，L-S6-01） | 1–5 | +6.5 bps/筆 ⇒ 1.3–6.5 | 7 | 0 | 2.2–11 | (i) μ > 0、W 太短：gross 4.7k < 腿 10.3k |
| S6 15min 趨勢 / 突破族（donch_N20） | 1–5 | < 0（whipsaw −30k） | 7 | 0 | ∞ | (ii) μ ≤ h |
| s6_maker1（L-S6M-01） | 1–5 | 同 S6 | 2 → 有效 7–10 | 0 | 同 S6 | (i)/(ii) 不變：maker 不改 c_eff |
| wsat1 PB+ / BO+（L-WSAT1-01） | 0.02–4 | PB+ excess −6～−10 bps/段 @≤30min；BO+ 2–4h +1.3～+3.2 純漂移 | 2 / 7 | 0.02 | ∞ / > W | (ii)：條件 μ 為負或 = 無條件漂移 |
| wts1 順勢 he_W60 cold（L-WTS1-01） | 1 | +3～+4.5 bps/筆 ⇒ 3–4.5 | 7（maker 2） | 0.02 | 3.1–4.7（0.9–1.3） | (i) taker：W = 1 < W\*；maker 兩平 = 逆選擇後死 |
| wts1 順勢 he_W300 | 5 | −5～+2 bps/筆 ⇒ ≤ 0.4 | 7 | 0.02 | ≥ 37 | (ii) μ 隨 W 衰減至 ≈ h |
| wv1 短 vol 反向 bracket（L-WV1-01） | 1–24 | gross ≈ 0（−3～−18 bps/筆全是成本） | 7 | 0.02 | ∞ | (ii) |

讀法：型 (i) 是「有 μ、W 不夠長」——拉長 W 才有機會，但 μ(W) 衰減會把它變成型 (ii)；型 (ii) 是「條件 μ 不存在」——任何 W 都不行。W1 家族（W ≈ 168h ≫ W\* 20–50）是目前唯一穩定落在不等式右側的載體；本篩子的用途是**在花算力之前排除型 (ii)、並要求型 (i) 提案證明 μ(W) 在目標 W 上仍 > h + 2c/W**。

## 儀器產出
- `run.random_episode_start` / `min_episode_len`（flag-gated 預設關，smoke 逐 bit）：**6b / S5 家族後續 BC / DQfD 建議開 `true / 50000`**（記錄、未改 yaml）；開後與舊 G3 臂不逐 bit 可比，eval 不受影響。
- `s6b_transition_timing --train-windows --shift-null`：克隆率標準儀（六類轉換 recall@n + chance + circular-shift null + 多窗）。
- `wbr1_p1_sep.py --supp / --planted`：raw 正規化須把 scale 當標量加回；種植標籤量 φ 損失。
- P2 ckpt 18 顆 + best / final 於主 repo `saved_models/wbr1_p2_demohen3c40_F3_s42_rs`（gitignored）。

## Open thread（不立案）
v5 未正規化 log σ₂₄₀ 通道（φ 對絕對 vol 水位只留 0.87）——只在找到以 vol 水位 / 微結構為載體的 Y 時才開。ASIA maker 複驗屬 wts1，不在本井。

## 飽和軸
6b 教材 BC 三旋鈕（起點 / obs / bc_weight）；raw-vs-feature × 成本倍數標籤。

## 角色反思
三段都是儀器工程師的問題：漏水在哪（φ）、量錯了嗎（起點）、為何一直死（W\*）。答案都對，但都是**往回找漏水、不是往前找水源**——修好的儀器量到的仍是零。下一井換組合經理角度：從已知水源 S（W1 168h、R-CR1-01 carry）往回問 μ↑ / h↓ 的條件，先過 P-ECON-01 再談 φ 與 π。
