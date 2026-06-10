# cs_cost — cost 結構敏感度（coupled vs decoupled；cross-asset alpha 是否在 maker 下可交易）

> **Decision: Keep（conditional GO）— augmented cross-asset gate 在 maker 費率（≤~3bps）下 median net 首次跨 0；
> 但 IQR 可能跨 0 + maker 理想化成交 = 條件式、非乾淨過 gate。**
> core5 + residualize（A2 confirmed-alpha baseline）。D=240、4-fold walk-forward、eval BTC valid。

## 1. 背景

A1/A2/A3 確認 cross-asset = 真 idiosyncratic alpha 但特徵工程飽和於 7bps 成本牆下。binding constraint = cost。
測試降 cost 是否讓已確認的 alpha pocket 跨 net>0。

## 2. 方法學陷阱與修正（重要）

**coupled（`--cost` 同時改 dp 標籤 + 評估）= 錯誤測試**：降 cost → dp_solver oracle 交易更兇、FLAT 暴跌 →
換成「低成本世界的另一個 oracle」，高 τ coverage 崩到 ~0。實測 coupled maker τ0.7 net −1.57（cov **0.001**，
≈不交易）→ 假象「降 cost 無效」。

**decoupled（`--exec-cost`，標籤固定 0.0007 現實 oracle、只降執行費率）= 正確測試**：問「同一個高把握
alpha pocket、換 maker 費率，net 是否跨 0」。

## 3. 結果 — decoupled cost 曲線（augmented τ-gate net）

| exec cost | τ0.6 net (cov 0.48) | τ0.7 net (cov 0.16) | baseline τ0.7 | gross τ0.7 |
|---|---|---|---|---|
| 0.0007 taker | −5.55 | −1.39 | −3.23 | +1.17 |
| 0.0004 | −1.61 | −0.51 | −2.21 | +1.17 |
| **0.0002 maker** | **+1.07** (IQR 1.94) | **+0.27** (IQR 0.82) | −1.45 | +1.17 |

- **單調跨 0**，augmented τ0.7 breakeven exec cost ≈ **3bps/side**（τ0.6 ≈ 3.5bps）。
- **baseline（v5-only）在 maker 下仍負**（τ0.7 −1.45）→ 翻正純粹來自 **cross-asset alpha**（gross +1.17 的增量）。
- 整個 saga（v5 13 gate + cross_asset A1-A3）**第一次** augmented net median > 0 且 coverage 非 trivial（15-48%）。

## 4. 推理（RL 設計要領對齊）

| 原則 ID | 對齊 | 證據 / caveat |
|---|---|---|
| P-RL-03（交易成本 / curriculum） | ✓ | 本 trial 即量化 cost 對 edge 的 binding 程度；maker 是 P-RL-03「降成本讓 edge 顯現」的現實版 |
| P-RL-10（edge 存在） | ✓ | edge 真實（A2/null 已證）且在 maker 下經濟上正——但見 §5 caveat |
| P-METHO-01（離線 gate） | ◐ **conditional** | MI 0.034<0.1 不過；augmented τ0.7 maker net +0.27（cov>10%）過 net>0，但 **IQR 0.82≈3×median → 很可能跨 0**（非穩健）|
| P-METHO-03（對抗驗證） | ✓ | coupled 陷阱已揭示並修正；net>0 標明 2 個 caveat |

## 5. 兩個關鍵 caveat（決定是否進 Phase B）

1. **IQR 跨 0（fold-robustness 未確認）**：τ0.7 maker net +0.27 但 IQR 0.82（≈3× median）→ 跨 fold 很可能
   有負 fold；τ0.6 +1.07 / IQR 1.94 較強但仍 ~1.8× median。**工具只存 median+IQR，未存 per-fold net** →
   「IQR 不跨 0」這條 gate 條件**尚未確證**。需補 per-fold logging 才能定 robust 與否。
2. **maker 成交理想化**：`economic_ceiling` 假設「依 signal 在 exec_cost 成交」，**不模型限價單成交率 / 逆選擇**。
   1-min 方向性訊號掛限價單 = 只在價格逆向來找你時成交（adverse selection）→ 實際 maker net 是**上界**。

## 6. 判讀與下一步

**verdict = conditional GO**：cross-asset alpha 真實、且在 maker（≤3bps）+ 理想成交假設下 median net 跨 0
（taker 下不行）。這是真進展，但**非乾淨過 gate**（IQR 未證不跨 0 + maker 理想化）。

選項（STOP 等用戶定）：
- **A. 補 per-fold robustness + 成交折讓**（便宜，建議先做）：加 per-fold net logging 確認 IQR 不跨 0；
  對 maker net 加 adverse-selection haircut。過 → 乾淨 gate → 進 Phase B；不過 → 結案。
- **B. 直接進 Phase B（maker cost 0.0002 + abstention）**：接受 maker 假設，讓 RL 驗證能否實現此條件 edge。
  風險：理想化成交、IQR 未證穩健。
- **C. 結案 conditional**：記錄「cross-asset = 真 alpha，僅 maker≤3bps+理想成交下可交易」，RL 待執行模型驗證。
