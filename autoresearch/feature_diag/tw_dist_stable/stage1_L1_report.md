# Stage 1 — 分佈穩定軸掃描（L1 池組成 / L2 特徵 / L3 normalization）

> Campaign：分佈穩定資料集（誠實 Go/NoGo）。穩定性一律在 **Train 內部時間子折**
> （pre-2022 分 3 等時段，fold0=早 vs fold2=晚），Test 完全不碰。主度量 = **pooled
> domain-classifier（GBDT）AUC**（跨子折 P(x) 漂移，→0.5 為佳；用戶指定高維 KL 不直估
> 改用 domain-classifier）；輔 = 逐特徵 1-d binned KL（mean_kl）、label H(y) drift、
> 條件 sign-flip 率。工具 `tools/feature_diagnostics/dist_stable/domain_diag.py`。

## 資料基礎（Stage 0）
- 全宇宙 1443 檔台股日線 → `Datas/{SYMBOL}_1day_OHLCV.npy`，**total-return back-adjusted**
  （|簡單報酬|>10.5% 公司行為偵測+向前比例調整；716 檔/2435 事件；調整後殘留 0）。
- archetype：other 535 / strong_trend 447 / choppy 283 / calm_lowvol 178。

## L1 池組成軸：NoGo（非槓桿）
| 變體 | n_sym | domain_auc | mean_kl |
|------|------:|-----------:|--------:|
| balanced_incl | 400 | 0.9903 | 0.110 |
| balanced_excl | 400 | 0.9890 | 0.107 |
| full_incl | 1443 | 0.9893 | 0.113 |
| full_excl | 1374 | 0.9893 | 0.113 |

- AUC≈0.99 跨全部變體 → **池組成不是分佈穩定槓桿**（大小 negligible）。
- **late-entry 子軸對 Train 內部度量結構性失效**：晚進場（first_t≥2022）在 Train 期幾乎無
  資料→跳過→full_incl≡full_excl 逐位元相等；其真實效應只在 Train→Test 邊界（Final）可見。
- 行為多樣性全變體未塌（balanced=max archetype 熵；full 覆蓋 (CAGR,vol) 25/25）。

## L2 特徵軸：**強槓桿**（domain_auc 0.99 → 0.81）
固定 L1=full、norm=zscore，掃特徵視窗上限（cap）+ 砍特定高漂移特徵：

| 特徵集 | n_feat | domain_auc | mean_kl |
|--------|------:|-----------:|--------:|
| 全特徵（cap 0） | 109 | 0.9893 | 0.113 |
| cap 50 | 80 | 0.9746 | 0.061 |
| cap 20 | 52 | 0.9713 | 0.051 |
| cap 10 | 27 | 0.9705 | 0.068 |
| cap 5 | 26 | 0.9705 | 0.070 |
| **cap 20 − {weekday, Volatility_Ratio, Gap_Volatility}** | **49** | **0.8068** | **0.0356** |

- 砍長視窗特徵（cap 50→20）把 mean_kl 砍半（0.11→0.05），AUC 降到 ~0.971；更短（cap 10/5）
  不再改善 → 看似 0.97 floor。
- **但 0.97 不是真 floor**：再砍 3 個特徵（weekday=純日曆 artifact、Volatility_Ratio /
  Gap_Volatility=絕對波動水位）AUC 驟降到 **0.807**。floor 是被少數高漂移特徵撐住的。
- 剩餘 0.81 漂移**擴散化**（最大單特徵 KL 僅 0.14，分散在 Body/Upper_Shadow/Lower_Shadow/
  OC_Gap/HL_Gap 等 K 棒形狀特徵）→ 無單一主導，屬 vol-regime 驅動的廣泛 residual。

## L3 normalization 軸：弱槓桿（zscore 最佳，依主度量）
固定 L1=full：

| normalize | 全特徵 domain_auc / mean_kl | 最佳 L2 子集 domain_auc / mean_kl |
|-----------|----------------------------:|----------------------------------:|
| zscore（rolling） | 0.9893 / 0.113 | **0.8068 / 0.036** |
| percentile_rank（expanding 5000，預設） | 0.9985 / 0.200（**更糟**） | — |
| percentile_rank（rolling 250，公平） | 0.9853 / 0.077 | 0.8996 / 0.019 |

- 預設 percentile_rank（rank_window=5000）對日線實為 **expanding rank**，參考集隨時間成長 →
  **注入時間性、反而更糟**（AUC 0.999）。
- 公平 rolling pctrank(250) 比 zscore 在 **1-d marginal** 更穩（mean_kl 0.077<0.113）。
- **但主度量（聯合 domain-AUC）兩者打架**：pctrank250 壓低 marginal KL 卻拉高聯合 AUC
  （0.900>0.807）——rank 化讓邊際均勻但保留/引入可被 GBDT 利用的聯合時間結構。
- 依 campaign 主度量（聯合 domain-AUC）：**zscore + L2 剪枝勝出（0.807）**。

## 階段結論
1. **完全分佈穩定（AUC→0.5）對台股日線不可達**，但**可大幅改善**：最佳資料集 =
   full 宇宙 + zscore + **短視窗(≤20) 特徵子集（去 weekday / Volatility_Ratio /
   Gap_Volatility）**，domain_auc 0.99→**0.807**、mean_kl 0.113→0.036。
2. **L2（特徵選擇）是唯一強槓桿**；L1 組成非槓桿、L3 normalization 弱槓桿（且度量會打架）。
3. 殘留不可消除漂移 = vol-regime 驅動的擴散性 K 棒形狀特徵漂移，呼應 saga 核心
   「瓶頸是 regime 非穩態」——本輪在**分佈層級**（非僅 IC）量化證實。
4. **方法學**：domain-AUC（聯合）與 mean_kl（marginal）可不一致；以聯合 AUC 為主。
   純日曆特徵（weekday）應排除於穩定資料集。

## → Final
最佳資料集（full + zscore + 49 特徵穩定子集）進 **MI_LB + 多 offset label-roll null +
positive control** 掃 h∈{1,5,20}，在 **Test（post-2022）** 做誠實方向 Go/NoGo
（沿用 `sequence_joint_probe.mi_lower_bound` 與 `tw_supervised_lstm_probe` harness 精神）。
