# cae_alloc_013 — Stage B2：Path B 開放方向（模型決定 sign）= NoGo

## 1. 觸發 / 假設

B1 固定方向（TSMOM 規則）+ 模型 tilt 權重 → frozen GO。B2 測**開放方向**：模型也決定 sign，
target 改未定向 signed radj，position = sign(pred)×softmax(|z|/τ)，納入全標的（含 equity 負動量空單候選）。
工具 `alloc_b2.py`。誠實先驗（saga+G2+Path A+cae_006）：模型不勝規則方向、equity 空單腿結構虧 → 預期 B2 ≤ B1。

## 2. 結果（cae_alloc_013_b2_v3.tsv）

| W | τ | B2 Sharpe | equal | **B2 Δ** | B1 同設定 Δ |
|---|---|---|---|---|---|
| 48 | 3.0 | +0.376 | +0.994 | **−0.618** | +0.10 |
| 48 | 1.5 | +0.257 | +0.994 | **−0.737** | +0.13 |
| 60 | 3.0 | +0.477 | +0.441 | +0.036 | +0.14 |
| 60 | 1.5 | +0.406 | +0.441 | −0.035 | +0.23 |

## 3. 判讀

1. **開放方向嚴重扣分**：B2 Δ = −0.62~−0.74（W48）至 ±0.04（W60），全面 << B1（+0.10~+0.34）。
   讓模型決定 sign 後，配置從「贏 equal-weight」崩成「大輸 equal-weight」。
2. **根因（三重一致）**：① 模型方向判斷遠輸 TSMOM 規則（selection IC 天花板 ~0.05，cae_005/Path A）；
   ② 做空 equity 負動量腿結構性虧（cae_006 long_only >> long_short）；③ 多自由度（方向+權重）放大過擬合。
3. **乾淨確認 campaign 設計決策正確**：模型只在**權重/sizing 軸**加值（B1），在**選股軸**（Path A）與
   **方向軸**（B2）皆失敗。**模型贏 equal-weight 的唯一方式 = 固定方向（規則）+ 軟權重 tilt。**

## 4. 決策

`GateFail`（B2 NoGo）。B1（固定方向 + 權重 tilt）為最終配方，B2 開放方向確認不可取。
這與 B2 前置（multi_longShort 開放方向）的 plan 假設一致——但在離線 Path B 框架下已可決定性否證，
無需動 env。

## 5. campaign 意涵

Stage B 完成：B1 = frozen GO（唯一正向）、B2 = NoGo。Path A（選股）+ B2（方向）皆 NoGo →
**模型價值嚴格侷限於「分散保留下的權重 tilt」單一軸**。campaign 達成核心命題的乾淨、有邊界的正面回答。
建議收 campaign + 升 baseline.md。
