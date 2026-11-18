# cross_asset_alloc — Closure（結案 2026-06-17）

> 分支 `exp/cross-asset-alloc`（從 autoresearch）。全離線 npy-first、複用 `tools/universal_probe/`。
> 承接 [cross_asset_equity closure](../cross_asset_equity/closure.md)：固定等權/vol-parity 近上界 → 測「模型能否贏配置」。

## Verdict

**模型能贏 equal-weight 的配置，但價值嚴格侷限於「分散保留下的權重 tilt」單一軸。**
選股（Path A）與方向（Stage B2）模型皆輸給規則/啟發式；唯有 sizing/權重軸（Stage B1，固定方向 + 軟 tilt）
robust 且 **OOS-confirmed** 地贏——**saga 首個 frozen-test 加冕的配置 edge**。

## 冠軍配方（frozen-GO，cae_alloc_012）

| 項目 | 值 |
|---|---|
| 範式 | Path B 組合權重（非選股）；supervised（**非 RL**，RL≤sup） |
| 方向 | **固定 = TSMOM 規則**（equity long_only / crypto long_short，依 cae_006）；**不可開放**（B2 NoGo） |
| 學習器 | GBDT(HistGBR max_depth3/iter200/lr0.05/leaf40/l2=1)，target = 方向化 fwd_radj |
| 配置 | `w_i ∝ softmax(z_i/τ)`，z = 候選集內分數 z-score；**τ=1.5**（小-中度 tilt；τ→0 退化 PathA 即崩） |
| 協定 | walk-forward 長窗 **W≥48 rebalance（≥2.6y）**；V=6；rolling，嚴格無未來 |
| 池/載體 | 34 標的（25 美股+9 crypto）；TSMOM L=120/H=20；成本 crypto 2bps/equity 10bps |
| frozen test | test≥2024-01：tilt Sharpe **+0.645 vs equal +0.517（Δ+0.129）**、+24.2%/yr、fold 勝率 71%；**dev Δ≈test Δ 零退化** |

## 飽和/已決軸（不要重複探索）

| 軸 | 狀態 |
|---|---|
| 選股 / 方向預測（Path A、B2） | **NoGo 封死**：模型方向/選股輸規則；selection valid IC 天花板 ~0.05 regime-conditional |
| RL（PPO/policy gradient） | **NoGo**：RL≤supervised（Path A cae_004/008、Path B cae_011）；edge 在 predict→tilt |
| 特徵豐富化（V3 109 = RL obs） | **飽和**：更多特徵只增過擬合不破 valid IC 天花板（cae_002） |
| input 時序表徵（snapshot vs 序列窗） | **三證封死**：cae_002 特徵豐富化 / cae_015 過去 K 個 rebalance 快照（K=2 噪音內、K=3 崩）/ cae_016 連續日線時序窗 time_freq∈{5,10,20}（Δ 全 < floor、frozen tf=10 NoGo）→ snapshot 充分、序列 RL 先驗無增量 |
| vol-parity 配置 | **劣於 equal-weight**（Stage 0）；inverse-vol 砍高波動 crypto 腿 |
| 過度集中 tilt（τ<0.75） | NoGo（退化成 Path A） |

## Lessons（升 baseline.md）

- **L-CAA01**：跨資產（高波動 crypto + 低波動 equity）TSMOM 池中 inverse-vol **反輸 equal-weight**（砍高風險調整
  報酬的 crypto 腿）；配置 benchmark 真實門檻 = equal-weight（≈ random-null p50），非 vol-parity。
- **L-CAA02**：**模型贏 equal-weight 唯一方式 = 分散保留下的軟權重 tilt**（固定方向）。硬選股（Path A k=1）全押
  regime-conditional 弱訊號→翻就崩（sup∥RL × single/WF 2×2 全 NoGo）；開放方向（B2）模型 sign 輸規則 + equity
  空單腿結構虧 → Δ−0.6。**模型只在 sizing 軸加值，選股/方向軸皆輸規則。**
- **L-CAA03**：完整 V3 109 特徵（= MultiTargetEnv 字面 obs）重測 selection，train IC 0.47→0.82 更過擬合但 valid IC
  未升（regime 翻）→ **否證「特徵太薄」**，確認 OHLCV 衍生表徵 valid IC 天花板 ~0.05。
- **L-CAA04**：selection 天花板 **model-and-paradigm agnostic**——GBDT(train IC 0.82) 與 policy gradient(0.14)
  過擬合差 6× 但 valid IC 都 ~0.05。牆是訊號性質非學習器缺陷；reward 調參榨不出不存在的訊號。
- **L-CAA05（infra）**：MultiTargetEnv 訓練路徑**從未端到端驗證**（obs 含 Date/raw OHLCV、price=最後欄與 V3 衝突、
  datetime/dates 未串，需動 4 shared 檔）。**輕量離線 RL proxy（policy gradient 直接在特徵上）= 不碰 env 補 sup∥RL
  對照的高投報替代**（env 路徑未驗證 + 先驗 NoGo 時）。
- **L-CAA06（方法學）**：判別「valid IC 低 = 無訊號 vs 分布偏移 vs 關係漂移」三聯診斷——domain-classifier AUC
  （covariate shift）+ PSI + **per-feature IC train-vs-valid 變號 / IC(train,valid) 相關**（concept drift）。本案
  AUC 中度但 IC 相關隨 regime 變 → **根因 concept drift 非 covariate shift**；valid IC 追隨「關係穩定度」非「輸入相似度」。
- **L-CAA07（方法學）**：① 時序連續區塊 covariate shift 內生（WF 相鄰 fold AUC≈0.94 比遠切割還高），**換 WF 不消除
  分布差**；但 IC 與 AUC 解耦 → 分布差非 IC 限制因子。② **regime-conditional 訊號的 rolling window 與常規相反**：
  短窗過擬合單 regime（IC 轉負）、長窗（≥3y 跨 regime）才穩且 Δ 隨窗單調強化；綁定約束 = regime cycle 數非樣本數。
- **L-CAA08**：frozen GO = 「框架內贏 benchmark」，**非**「贏大盤」——2024-26 多頭下 buy-and-hold（恆多等權）
  Sharpe 0.83 勝冠軍 tilt 0.65；momentum 擇時在多頭純減損 risk-adjusted（絕對報酬大半是 beta）。**任何配置
  campaign 加冕都應附 buy-and-hold 大盤對照分 alpha/beta**；擇時/tilt 避險價值須含熊市 regime 才可能浮現（未測）。
- **L-CAA09**：小資料 + V3 多尺度特徵已內建時序下，顯式堆疊時序窗只增過擬合不加 edge。**雙路徑 + frozen 三證**：
  ① cae_015 過去 K 個 rebalance 快照（K=2 噪音內、K=3 330 特徵崩）；② cae_016 連續日線時序窗 time_freq∈{5,10,20}
  （Δ 從 snapshot +0.116 掉到 +0.03~0.06 **全 < floor 0.10**、fold 勝率 ↓，最佳 tf=10 frozen Δ+0.094 NoGo 且 MaxDD 惡化）。
  → **GBDT 2D snapshot 與真實序列輸入在此問題上表徵等價**，表徵非天花板，序列 RL（LSTM/Transformer 吃 3D）先驗無增量。

## Open threads

- **⚠️ frozen GO = 框架內贏 benchmark，非贏大盤（cae_014）**：2024-26 多頭下 buy-and-hold（恆多等權）Sharpe
  0.83 / Sortino 1.15 / MaxDD −28.9% **勝過冠軍 tilt** 0.65 / 0.76 / −38.9%；TSMOM 擇時在多頭純減損 risk-adjusted
  （equal-TSMOM Sharpe 0.52 vs buy&hold 0.83、同年化）。冠軍絕對報酬大半是 beta；momentum 擇時價值須含熊市才可能浮現（未測）。
- frozen test 7 folds 小樣本、test 期（2024-26）為良性 regime（無熊市）→ tilt edge 熊市行為未測；待更多 OOS / live-forward。
- 成本壓力測試（tilt 增 turnover）未跑；vol-parity 對照於 frozen test 未呈。
- B1 tilt edge modest（+4.3%/yr）+ supervised-specific；live-forward 監測 2-sleeve + tilt book 是合理下一步。
- 第三 sleeve（商品/FX/債）/ point-in-time universe 解 survivorship（承 cross_asset_equity open threads）。

## 工具

`tools/universal_probe/alloc_{stage0, a1_supervised, a1_features, a1_rl_proxy, a1_shift, a1_walkforward,
a1_wf_gate, a1_rl_wf, b1_supervised, b1_robust, b1_rl, b1_frozen, b2, b1_tempwin, b1_seqwin}.py`（全 flag-free 離線 probe）。
（`b1_tempwin`=過去 K 個 rebalance 快照 sweep；`b1_seqwin`=連續日線時序窗 time_freq sweep + frozen，模仿 env slide_window。）

## 多重比較（multiplicity）註記（結案後追加，2026-11-18）

> 本節是結案後追加的註記，上文各節一字未改。

**做了多少次比較。** 從 Stage 0 第一個 commit（06-16 20:28，`5442144`）到 frozen test（06-17 10:52，`6a4171c`）約 14 小時，
依序跑了 cae_alloc_000～011 共 12 步（003 是基礎設施審查、沒有讀數），frozen test 是第 13 步（012）；結案前後再跑 013～016，
編號合計 17 步。frozen test 之前在 valid／walk-forward 上看過的設定至少包括：Path A 選股的監督式／RL proxy × 單窗／walk-forward
與特徵變體（001～008）、B1 的 τ 掃描 5 值（009）、B1 的 W × τ 網格（010：4 窗 × 3 τ，再加延長窗 5 窗 × 3 τ）、B1 的 RL 臂（011）。
冠軍設定 W=48、τ=1.5 是看過這些讀數之後才鎖定的；GO 的數值門檻（Δ > 0.10 且 fold 勝率 > 50%）和 frozen 結果在同一個 commit
（`6a4171c`）提交，git 無法證明它早於結果。全程沒有做多重比較校正（例如 deflated Sharpe，或對 τ／W 網格做 family-wise 調整）。

**對 +0.645 的解讀有什麼影響。**

1. **dev 讀數帶選擇偏誤。** τ=1.5 是 009 五個 τ 裡 Δ 最大的（+0.128），所以 dev Δ +0.128 偏高，不能當無偏估計。
   W=48 則不是 010 網格裡最好的（τ=1.5 在 W=54～72 的 Δ 為 +0.19～+0.34），W 的挑選不是取最大值。
2. **frozen 讀數不受這個選擇偏誤影響，但只是一次抽樣。** test 窗在設定鎖定後才讀，讀數沒有回頭調參——這是它和 dev 讀數的根本差別。
   但 7 折、binomial p(≥5/7)≈0.23，單看這一次不足以排除「整條搜尋線裡恰好有一個設定在 test 上也過門檻」。
3. **所以 GO 應讀作「搜尋之後的一次獨立確認，方向與 dev 一致」，不是經過家族錯誤率校正的顯著結果。**
   tilt +0.645 對 equal +0.517 的差距（Δ+0.129）在 7 折下的不確定性，比 0.10 的門檻本身還大。
4. **frozen 窗已經不是乾淨的樣本外。** 012 同時呈了 3 個敏感度設定（不參與裁決）；014 在同一窗算完整指標與 buy-and-hold
   （只描述、不選設定）；016 又用同一窗評了第二個候選（tf=10，NoGo）並重跑冠軍（tf=1）。之後任何在 2024-01-11 → 2026-04-09
   上挑選或比較的結果都不能再稱為 frozen test；真正的樣本外只剩前向監測。

**不受影響的部分。**

- 冠軍主設定在 frozen 窗上只評一次，裁決只看這一列（`reports/cae_alloc_012.md` §1 的主設定）；敏感度設定與 016 的候選都沒有改變 GO、也沒有換掉冠軍設定。
- frozen 讀數可重現：016 的 tf=1 重跑得到 tilt +0.646（012 為 +0.645）；之後的前向凍結對帳在重建產物上與 `cae_alloc_012_frozen_test_v3.tsv` 的差全部為 0（`design.md` 的對帳段）。
- 成本已計入（每邊 crypto 2 bps／equity 10 bps）；walk-forward 每折只用該折之前的資料訓練。
- 上文 Open threads 的限制照舊成立，而且比多重比較更限縮結論：buy-and-hold Sharpe 0.83 勝過冠軍、test 期沒有熊市、成本壓力測試未跑。
