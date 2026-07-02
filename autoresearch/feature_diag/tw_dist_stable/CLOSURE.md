# 分佈穩定資料集 Campaign — 結案報告

> 目標（非方向轉 Go）：用原則性方法重建 Train/Valid/Test 分佈差異最小、行為多樣性未塌
> 的台股日線資料集，並對其做**誠實 Go/NoGo**。成功標準 = 乾淨可信的分佈穩定資料集 +
> 誠實判定。工具 `tools/feature_diagnostics/dist_stable/`。

## TL;DR
1. **資料衛生（被忽略的致命問題）**：`tw_daily.bars` 為未還權息 raw 價，99% 標的有
   除權息/分割/減資人為跳躍 → 以 **total-return 比例 back-adjust** 修復（簡單報酬>10.5%
   偵測，調整後殘留 0）。**舊 TW saga 跑的是未還權息資料**。
2. **倖存者偏誤 vs 組成漂移**：DB 幾乎無已下市標的（~7 檔）= 倖存者快照，無法藉「納入已
   下市」消偏誤；真正可量的漂移軸是 IPO 晚進場左截斷（69 檔），但它對 Train 內部度量
   結構性失效（只在 Train→Test 邊界可見）。
3. **分佈穩定軸掃描（domain-classifier 聯合 AUC 主度量，Train 內部時間子折）**：
   - **L1 池組成 = 非槓桿**（AUC≈0.99 跨全部變體）。
   - **L2 特徵 = 唯一強槓桿**（短窗子集去 weekday/絕對波動水位特徵 → AUC 0.99→**0.807**）。
   - **L3 normalization = 弱槓桿**（zscore 最佳；預設 expanding-percentile_rank 反更糟；
     rolling-pctrank 壓低 marginal KL 卻拉高聯合 AUC = 兩度量打架）。
   - **完全分佈穩定（AUC→0.5）對台股日線不可達**；最佳穩定資料集 = full + zscore +
     短窗 49 特徵子集，AUC 0.807 / mean_kl 0.036。殘留 = vol-regime 驅動的擴散漂移。
4. **Final 誠實 Go/NoGo（MI_LB，Test post-2022，20-offset label-roll null + posctrl）**：
   **短 horizon 有統計上真實但幅度極小的方向訊號**；長 horizon NoGo。

## Final MI_LB 方向 Go/NoGo（最佳穩定資料集，1361 檔，49 特徵）

| h | real MI_LB (nats) | null p95 | null mean | posctrl | 判定 |
|--:|------------------:|---------:|----------:|--------:|:--|
| 1 | **+0.0156** | −0.0045 | −0.0051 | +1.092 | **GO** |
| 5 | **+0.0091** | −0.0043 | −0.0047 | +1.092 | **GO** |
| 20 | −0.0007 | −0.0020 | −0.0027 | +1.092 | NoGo |

- **probe 大幅有 power**：positive control（合成 feature-derived label）MI_LB +1.09 ≈ H(y)
  上限（ln3=1.099）的 99%，且 ≫ null（~−0.005）→ NoGo 非 underpowered。
- **h=1/h=5 為統計 GO**：real MI_LB 清過 20-offset label-roll null 的 95th pct **且為正**。
  這是在**還權息乾淨 + 原則性分佈穩定**資料集上的 OOS（Test）結果，比舊 saga 可信。
  呼應 [[project_tw_supervised_bias_variance]]「唯一正 OOS edge 在 h1」，本輪延伸到 h5。
- **h=20 NoGo**：長 horizon 方向死（呼應 saga 全部長 horizon ≤0）。
- ⚠️ **統計 GO ≠ 可交易 GO**：幅度極小（h1 +0.0156 nats = H(y) 的 ~1.4%）。台股來回成本
  ~0.6% 對日頻換手的微弱方向訊號幾乎必然吃光 → **可交易性 gate 未通過/未測**，誠實定位為
  「真實但經濟邊際的短期統計訊號」，非可部署 alpha。

## 穩定特徵選擇是否犧牲 OOS 訊號？→ 否，反而略升

對照「穩定 49 特徵子集」vs「全 109 特徵」的 OOS（Test）direction MI_LB：

| h | stable 49-feat | full 109-feat |
|--:|---------------:|--------------:|
| 1 | **+0.01563** GO | +0.01488 GO |
| 5 | **+0.00908** GO | +0.00552 GO |
| 20 | **−0.00074** | −0.01407（過擬合更負）|

**分佈穩定特徵選擇不但沒犧牲 OOS 訊號，反而略升**（h5 明顯、h20 大幅少負）——砍掉非穩態
長窗特徵 = 移除過擬合 Train/OOS 更差的雜訊。把 saga「更多資料/特徵=OOS 更差」延伸為
**「分佈穩定特徵選擇是免費的 OOS 改善」**——本 campaign 最具方法學價值的正向發現。

## 各階段數據

### Stage 0 — 資料基礎
- 全宇宙 1443 檔（871 .TW + 572 .TWO），back-adjusted（716 檔/2435 事件，殘留 0）。
- archetype：other 535 / strong_trend 447 / choppy 283 / calm_lowvol 178。

### L1 池組成（domain-AUC）
balanced_incl 0.9903 / balanced_excl 0.9890 / full_incl 0.9893 / full_excl 0.9893
（full_incl≡full_excl：late-entry 在 Train 期無資料）。

### L2 特徵（full, zscore）
cap0(109) 0.9893 → cap20(52) 0.9713 → **cap20−{weekday,Volatility_Ratio,Gap_Volatility}(49) 0.8068**。

### L3 normalization（full）
zscore 0.9893 / exp-pctrank 0.9985 / roll-pctrank250 0.9853；最佳 L2 子集上 zscore 0.807 < roll-pctrank250 0.900（聯合 AUC），但 pctrank250 marginal KL 較低（度量打架）。

## L4 頻率階梯後記（事後補充，40 檔固定基底，2026-07-02）

修 `.TWO` loader bug + session-aware 分K 重採樣後，把診斷沿頻率軸重跑（1DAY/60/15/5MIN，
同 40 檔基底、同 v3 特徵；1MIN 因成本 ~8-9hr 停跑）：

| 頻率 | full-AUC | stable-AUC | full mean_kl | MI h1/h5/h20 |
|------|--------:|-----------:|-------------:|:--|
| 1DAY | 0.9997 | 0.890 | 0.121 | +0.0004 GO / −0.027 / −0.047 |
| 60MIN | 0.9985 | 0.901 | 0.056 | +0.0094 GO / −0.002 / −0.020 |
| 15MIN | 0.937 | 0.846 | 0.037 | +0.028 GO / +0.013 GO / +0.003 GO |
| 5MIN | 0.903 | 0.870 | 0.020 | −0.016 / +0.025 GO / +0.007 GO |

- **降頻→分佈更穩**（full-AUC 與 mean_kl 單調降）：日線 AUC 近 1.0 是被 regime 級非穩態撐起，
  分K 平均掉跨 session regime 漂移 → 在頻率軸再確認「主因是 regime」。
- **降頻→統計 MI 變強但不可交易**：15min 三 horizon 全 GO，但幅度小（h1≈H(y)的2.6%）且為
  微結構均值回歸（bid-ask bounce，11–27bps≪60bps 成本；5min h1 翻負=反持續指紋）。
- **L2 穩定特徵子集頻率不變**（stable-AUC ~0.85–0.90 跨 288× 頻率）= 免費泛化性質延伸。
- **判定：L4 交易性 NoGo**；分佈穩定性結構為正向發現。細節見 `l4_frequency_ladder.md`。

## L2 校準選擇器後記（方法嚴謹度升級，2026-07-02）

把 §L2 的肉眼程序（window-cap + 肉眼 KL 斷層 + 手動砍 3 特徵）升級為校準統計程序
（`l2_selector.py` + `mi_frontier.py`，Train-only；細節見 `l2_methods_upgrade.md` 與
PAPER §5.7）。**結論不變、程序可辯護**：

- **單軸選擇器皆退化**：roll-null 漂移門在 n≈1.5M 下 89/89 特徵全「顯著漂移」→ 空集
  （weekday 正控通過）；RFE AUC 單調降無平台。**純穩定性目標由空集最小化**。
- **穩定性×資訊 frontier（晚子折 MI ≥ full-109 floor 中取最低 AUC）在 20 個候選中
  恰好選回 49-set**（0.8068 精確重現）——肉眼選擇的最優性被無肉眼程序重現；MI 斷崖
  在 ~65 特徵。
- **統一正規化否決**（flag-gated `normalize_skip_prefixes`，預設零行為變化）：全特徵
  二次正規化讓 49-set AUC 反升 0.8481、frontier 兩軸被支配——豁免有界特徵是設計 feature。
- **BB_Width ablation**：stable-49 不變（0.8130 vs 0.8068，如預測）；full-109 也不變
  （0.9895 vs 0.9893）→「BB_Width raw 唯一撐 AUC」前提否證（飽和區冗餘）。
- **重現性**：49-set audit 0.8068 與 Final h1 +0.01563/GO 皆精確重現；Go/NoGo 不變。

## 方法學 lessons
- TW 日線研究**必先 total-return back-adjust**（未還權息會污染 label/特徵/製造假漂移）。
- **L4：降頻同時提升分佈穩定性與統計 MI，但兩者皆不轉化為可交易 edge**（穩定來自稀釋
  regime、MI 來自微結構雜訊）；換頻率只改變雜訊組成，不產生 OOS edge。
- 分佈穩定度量：**聯合 domain-AUC 與 1-d marginal mean_kl 可不一致**，以聯合為主；純日曆
  特徵（weekday）須排除。
- MI_LB Go/NoGo 必配 positive control（證 power）+ 多 offset label-roll null（破對齊保邊際）。
- saga 核心「瓶頸是 regime 非穩態」在**分佈層級**獲證（不只 IC 層級）。
- **L-DS-M1**：分佈穩定特徵選擇必須帶資訊保留錨（晚子折 MI floor）——純穩定性目標退化
  （空集最穩），肉眼程序碰巧隱含此錨，校準程序把它顯式化。
- **L-DS-M2**：大 n（~10⁶）下逐特徵邊際漂移檢定全數顯著、無鑑別力；漂移判定要做在
  聯合度量＋效果量 frontier 上（§6.3 的加強版）。
- **L-DS-M3**：roll-null 解耦「漂移幅度」與「特徵自相關」後 raw KL 排序不成立（長窗
  null 肥、短窗 ratio 高）——「KL 斷層」肉眼讀法不可校準不可複現。
- **L-DS-M4**：對已有界/自正規化特徵二次 rolling 正規化不減反增聯合可分性；
  normalization 豁免清單是設計 feature。
- **L-DS-M5**：判別器飽和區（AUC≈0.99）單通道 ablation 讀不出貢獻（冗餘覆蓋），
  「某特徵撐住 AUC」必須在非飽和子集上驗證。

## 結論
**Campaign 成功達成既定目標**：交付了乾淨（還權息）、原則性建構的分佈穩定資料集（full +
zscore + 49 短窗特徵，domain-AUC 0.807，多樣性未塌），並做出誠實 Go/NoGo——
**短 horizon（h1/h5）方向有統計顯著但經濟邊際的訊號，長 horizon NoGo，可交易性未通過**。
不加冕、不投 RL（與整個 saga 一致）。
