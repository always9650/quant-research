# L4 — 分佈穩定性 vs 頻率階梯（台股，同基底單一變數）

- 基底：**固定 40 檔**（37 `.TW` + 3 `.TWO`），所有頻率共用同一組 symbol（單一變數＝頻率）。
  基底受 1min v3 處理成本上限約束（~267s/檔），呼應 saga「40 檔子集」intraday 先例。
- 頻率：`1DAY / 60MIN / 15MIN / 5MIN`（**1MIN 未跑**：成本 ~8-9hr 且僅延續同一單調線，
  用戶 2026-07-02 拍板停在 5min）。
- processor=v3（**固定特徵定義，叉路 B1**：各頻率同一組 window_sizes/109 特徵，只動頻率）；
  normalize=zscore；clip=hard[-3,3]。
- 分K重採樣：**session-aware（叉路 A）**——每日 09:00–13:30 獨立分桶（ordinal//k），
  60min 末桶為 13:30 的 30 分殘桶，無跨隔夜黏桶；+ 日級 gap back-adjust（公司行為）。
- 度量：domain-classifier AUC（Train 內部早/晚子折，→0.5 為穩）、mean 1-d binned KL、
  Final MI_LB（Test post-2022，20-offset label-roll null + positive control）。
- 工具：`build_intraday.py`（新）、`domain_diag.py --kline-freq`、`final_mi_probe.py --kline-freq`；
  loader `.TWO` bug 已修（anchored suffix strip，3 檔 .two 成功建 intraday 實證）。

## 主結果

| 頻率 | full-AUC (109) | stable-AUC (49) | full mean_kl | stable mean_kl | MI h1 | MI h5 | MI h20 | fit rows |
|------|---------------:|----------------:|-------------:|---------------:|------:|------:|-------:|--------:|
| 1DAY  | **0.9997** | 0.8897 | 0.1214 | 0.0393 | **+0.0004** GO | −0.0265 | −0.0472 | 40k |
| 60MIN | **0.9985** | 0.9013 | 0.0561 | 0.0265 | **+0.0094** GO | −0.0023 | −0.0198 | 82k |
| 15MIN | **0.9373** | 0.8464 | 0.0366 | 0.0156 | **+0.0283** GO | **+0.0127** GO | **+0.0032** GO | 300k |
| 5MIN  | **0.9031** | 0.8703 | 0.0198 | 0.0206 | −0.0160 NoGo | **+0.0250** GO | **+0.0071** GO | 300k |

- Positive control MI_LB 全頻率 ≈ **+1.09**（≈ H(y) 上限 ln3 的 99%，≫ null）→ **probe 全程有 power**，
  所有 NoGo 非 underpowered。
- MI fit/test 各 capped 300k（15/5min 觸頂）；domain-AUC pooled capped 200k。

## 三點發現

### 1. 降頻 → 分佈**更穩**（full-AUC 與 mean_kl 皆單調下降）
full-AUC 0.9997 → 0.9985 → 0.937 → 0.903；full mean_kl 0.121 → 0.056 → 0.037 → 0.020。
**與直覺相反**：更高頻的台股資料在 pooled 早/晚子折上**更難被判別器分開**、邊際漂移更小。
機轉：日線的 domain-AUC 幾近 1.0 是被 **regime 級非穩態**撐起（PAPER §5.5 已證 2022 後多頭低波→
熊市高波的全市場切換）；分K 每根 bar 平均掉跨 session 的 regime 漂移，早/晚子折的可分性隨之崩落。
即 **PAPER §5.2「日線分佈不穩的主因是長窗/regime 特徵」在頻率軸上被再確認**：拉高頻率
稀釋 regime 訊號 = 另一條降 domain-AUC 的路徑（與 L2 砍特徵殊途同歸）。

### 2. 降頻 → 統計 MI **變強**，但那是微結構均值回歸（不可交易）
方向 MI 在日線/60min 僅 h1 勉強 GO；到 **15min 三個 horizon 全 GO**（h1 +0.028）、
5min h5/h20 GO（h1 反轉為 −0.016）。**中高頻出現日線沒有的多 horizon 統計結構**，但：
- 幅度仍極小（15min h1 +0.028 ≈ H(y) 的 ~2.6%）；
- 本質是微結構均值回歸——[[project_tw_supervised_bias_variance]] 已量化 TW 1-min 冠軍全是
  `Close_Position` 負向（均值回歸），幅度 11–27bps ≪ 台股 ~60bps 來回成本 = **bid-ask bounce
  不可交易**。5min h1 翻負正是最細尺度的反持續（anti-persistence）指紋。
→ **降頻同時提升「分佈穩定性」與「統計 MI」，但兩者皆不轉化為可交易 edge**：穩定性提升來自
稀釋 regime（非增加訊號），MI 提升來自微結構雜訊（非可獲利方向）。

### 3. 分佈穩定的 L2 特徵子集 **跨頻率穩健**（stable-AUC ~0.85–0.90 頻率不敏感）
stable-49 AUC 在四個頻率介於 0.846–0.901（vs full-AUC 從 1.00 崩到 0.90），且 mean_kl 皆被
L2 大幅壓低。PAPER §5.2 在日線選出的「短窗、去 weekday/絕對波動水位」49 特徵，其殘留可分性
在 1DAY→5MIN 的 288× 頻率跨度上**大致不變**——**分佈穩定特徵選擇是頻率不變的**（一個免費的
跨頻率泛化性質，延伸 PAPER §6.2）。註：5min stable mean_kl 被單一離群特徵 `MS_BodyRatio_1`
（KL 0.507）拉高——最細尺度的 1-bar body ratio 在 5min 漂移大，屬預期的微結構效應。

## 誠實判定

**L4 = 交易性 NoGo**（所有 intraday 的方向 GO 皆為 microstructure/不可交易），但**分佈穩定性
結構為清楚的正向發現**：
1. 分佈穩定性隨頻率單調改善（daily 最不穩，因 regime 主導）；
2. 該改善不買到可交易性（提升源自稀釋 regime + 微結構雜訊）；
3. L2 分佈穩定特徵選擇跨 288× 頻率不變。
依既有原則，**不加冕、不投 RL**。此結果在**頻率軸**上再確認 saga 核心：瓶頸是觀測資訊量與
regime 非穩態，換頻率只改變雜訊的組成，不產生 OOS edge。

## 限制
- 40 檔小基底（受 1min 成本約束）；MI 在 15/5min 觸 300k pool cap，h1 於細尺度對 pool/null
  取樣較敏感（5min h1 負值部分是此雜訊 + 真實 anti-persistence 疊加）。
- **1MIN 未跑**（成本 ~8-9hr：domain_diag 的 Spearman label-diag 於 ~7.5M 列 + final_mi 不重用
  domain_diag 的 v3 cache 重跑 267s/檔）；4 rung 已定調單調趨勢，1min 為可預測外推。
- 日級 gap back-adjust 僅移除隔夜公司行為跳躍；盤中不受影響（設計）。
- stable-49 子集沿用日線 L2 選擇（未對每頻率重選），此為刻意的單一變數設計。
