# cae_alloc_002 — Stage A1（feature-rich）：完整 V3 processor 特徵餵 GBDT

## 1. 觸發 / 假設

用戶質疑 cae_alloc_001 只用 6 個手工特徵可能「特徵太薄」→ 結論過早。本 trial 改用
**完整 V3 processor 109 特徵（= MultiTargetEnv 每標的 obs 所見，RL 會吃的同一組）** 重測
train-IC / valid-IC，看是否把 valid IC 推過 ~0.05 天花板。

工具：`tools/universal_probe/alloc_a1_features.py`。per-symbol 跑 RealTimeDataProcessorV3.process
→ reindex union 日曆 ffill（causal）→ 組跨資產樣本。兩特徵組：proc_only（109）/ proc_plus_xs（+3 橫斷面排名）。

> P-RL-02 對齊（observation/特徵）：直接以訓練 pipeline 的真實特徵表徵測上游 edge。

## 2. 結果（cae_alloc_002_a1_features_v3.tsv）

| split | featset | n_feat | train IC | **valid IC** | vs 手工基準(0.0475) |
|---|---|---|---|---|---|
| A | proc_only | 109 | **+0.8156** | **−0.0013** | 退化（更糟） |
| A | proc_plus_xs | 112 | +0.8166 | −0.0030 | 退化 |
| B | proc_only | 109 | +0.8031 | +0.0876 | 略升但 regime 依賴 |
| B | proc_plus_xs | 112 | +0.8143 | +0.0683 | 略升 |

## 3. 判讀（決定性否證用戶假設）

1. **更豐富特徵 → 更嚴重過擬合、valid 不升反降。** train IC 從 6-feat 的 0.47 **爆到 0.82**
   （109 特徵記憶力大增），但 valid IC **沒有改善**：split A 從 +0.0475 掉到 **−0.0013**，
   split B +0.0876（proc_only）但 proc_plus_xs 又掉回 +0.068。proc_only 兩 split 平均 valid IC ≈ +0.043
   ——與手工 6-feat 基準（+0.0475）同量級甚至略差，且變異更大。
2. **valid IC 跨 split 變號（+0.088 / −0.001）= regime 依賴，非穩健 edge。** split A valid 含 2022 熊市，
   2018-2021（含牛市）學到的映射在 2022 反轉（regime flip，同 [[project-cross-asset-closure]] L-CA）；
   split B valid 較接近 train regime 才勉強正。
3. **這直接回答「特徵太薄？」= 否。** 餵 RL 等價的完整 processor 表徵，天花板不動（valid IC ~0.04，regime 翻）。
   訊號 ex-post 存在（perfect 上界 cae_001 ~3-4.5）但**任何 OHLCV 衍生表徵都預測不出來**——
   saga 第五度確證（V2/V3 更豐富特徵打不破，同 [[project-ohlcv-composite-ic-ceiling]]）。

## 4. 決策

`GateFail`（確證）。完整 V3 特徵未破 valid IC 天花板，反更過擬合。**A1 selection 訊號層級確定 NoGo。**

## 5. 對 RL 臂的決定性意涵

**proc_only 109 特徵 = MultiTargetEnv 每標的 obs 的字面內容。** 既然這組特徵 valid IC −0.001/+0.088
（avg ~0.04、regime 翻、比手工還差），RL 最佳化同一映射**沒有更好的訊號可榨**，必然同樣過不了
equal-weight gate，且要花數小時 PPO + 帶 always-hold collapse 風險（[[project-network3-regression]]）。
→ **A1 RL 臂建議不投**（supervised 已 powered + feature-complete 否證）。下一步：Path B（組合權重，
保留分散）或重議 campaign。
