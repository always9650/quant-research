# cross_asset_alloc — Closure（work-in-progress）

> Campaign 進行中。結案時填冠軍配置、飽和軸、open threads、baseline.md diff。

## 狀態

- ✅ Stage 0：切分固定（2018 起、A/B 兩切法）、四 benchmark 量齊。
  **關鍵發現**：vol-parity 為池中最弱合理 benchmark，equal-weight 6/6 窗壓過；opt 上界 ~2.0 但集中。
- ✅ 主對手裁示（2026-06-16）：**equal-weight 為主 gate**，vol-parity 降次要參考。
- ✗ Stage A1 supervised（cae_alloc_001）：**GateFail**。GBDT top-k 單倉輪動兩切法皆未顯著贏
  equal-weight，selection power vs null 弱且不一致；perfect 上界 ~3-4.5 幾乎未捕捉。
- ✗ Stage A1 feature-rich（cae_alloc_002）：**GateFail 確證**。完整 V3 109 特徵（=RL obs）train IC
  0.47→0.82 更過擬合，valid IC A −0.001 / B +0.088 未破天花板且 regime 翻 → 否證「特徵太薄」。
- ✗ Stage A1 RL infra（cae_alloc_003）：multi-target 訓練路徑實質未建成（obs/price + datetime 未串 +
  4 shared 檔），用戶裁示改輕量離線 RL proxy（不動 env）。
- ✗ Stage A1 RL proxy（cae_alloc_004）：**GateFail**。full-feedback policy gradient 兩切法皆未贏
  equal-weight（A k5 .484 vs .497；B k5 .723 vs 1.0）、≤ supervised、seed variance 大；policy valid IC
  .002/.043 = 與 GBDT 同一天花板（範式無關）。
- ◆ **Stage A1 整體 NoGo（sup∥RL 雙否證）**。下一步：Path B（組合權重）或重議 campaign（待用戶定）。
- ◐ Stage A1 shift 診斷（cae_alloc_005）：valid IC ~0.05 的真因 = **concept drift（regime-conditional 訊號）非
  covariate shift**——domain AUC 只 0.64-0.69（中度）、99/112 特徵分布穩；但 bear valid 4/10 強特徵 IC 變號、
  IC(train,valid) 相關 +0.25。valid IC 追隨關係穩定度（B +0.43→IC+0.04；A +0.25→IC≈0）。根因精緻化為
  「訊號 regime-conditional + 池內只 1 個熊市（2022）無法訓練熊市選股器」。
- ◐ Stage A1 walk-forward 診斷（cae_alloc_006）：① 分布差**非單切割 artifact**、walk-forward 消不掉（每 fold
  domain-AUC≈0.94 更高，連續區塊本質可分）；② IC 與 shift **解耦**（AUC 平、IC 擺）→ 確證 concept drift；
  ③ **window 大小有實質影響**：短窗 1-2y median IC 負（過擬合單 regime 翻號）、長窗 4y +0.05（跨 regime 較穩）
  → regime-conditional 訊號要**長窗**（推翻「短窗=自適應較好」）；但天花板 +0.05 受 regime cycle 數封頂。
- ✗ Stage A1 walk-forward **實際 gate**（cae_alloc_007）：組合 Sharpe vs equal-weight 在 WF 下 **PASS/FAIL 隨
  W,k 翻轉**（W36 全勉強過但 <noise floor；W48 k1/3 輸、k5 +0.24 過但多重比較不顯著），逐 fold 勝率近 coin-flip
  → 不一致本身即無 robust edge。sup∥RL∥WF-IC∥WF-gate 四路徑一致 NoGo。
- ✗ Stage A1 **強制重做**（cae_alloc_008，用戶指示）：以 walk-forward 為主協定重評 + 補齊 RL-WF 缺口。
  RL-WF（W48）k1/k3 FAIL、k5 +1.014 僅勝 +0.020（<<noise）、fold 勝率 52%。**sup∥RL × single/walk-forward
  2×2 四格全部一致：model 未 robust 贏 equal-weight**。重做以更嚴謹協定確證原結論，Path A 確定 NoGo。
- ★ **Stage B1 supervised（cae_alloc_009/010）= saga 首個 robust 贏 equal-weight 的結果**。Path B 組合權重
  軟 tilt `w∝softmax(z/τ)`：小-中度 tilt（τ=1.5-3.0）跨 4 窗 100% 正、長窗（≥3y）Δ+0.19~0.34 遠超 noise floor
  且隨窗單調強化、fold 勝率 64-73% + per-fold 中位 Δ 正（廣泛非少數驅動）。**為何 B 成 A 敗**：硬選股全押
  regime-conditional 訊號→翻就崩；軟 tilt 用分散當地板、弱訊號小加成→不賭身家。equal-weight 可超越，
  但**超越方式必須保留分散**。`Keep`（候選）。待：frozen test 加冕、成本壓測。
- ★ Stage B1 RL 臂（cae_alloc_011）：`GateFail`。policy gradient→連續權重 **RL≤supervised 全面**（W48 僅
  Δ+0.02、W60 supervised 最強處 RL 反轉負 −0.06）。**Path B edge 在 GBDT predict→tilt，不在 RL**——saga 再證
  「RL/ML 不勝較簡單 supervised」。sup∥RL 對照完成（sup Keep / RL GateFail）。輕微 caveat：RL 直接優化組合
  reward 卻打不過 supervised，frozen test 為最終仲裁。
- ★★ **Stage B1 FROZEN TEST（cae_alloc_012）= GO 加冕**。預註冊 W48 τ1.5，test≥2024-01 單次：tilt Sharpe
  +0.645 vs equal +0.517 **Δ+0.129**（>floor）、年化 +24.2% vs 19.9%、fold 勝率 71%；**dev Δ+0.128 ≈ test
  Δ+0.129 零退化**（§7 ratio≈1.0）；4 設定全正（W60 更強 Δ+0.26/86%）。**saga 首個 OOS-confirmed 配置 edge**。
  caveat：7 folds 小樣本（個別 binomial 不顯著，靠跨設定+dev/test 一致）、test 期良性 regime（無熊市）、
  modest（+4.3%/yr）、supervised-specific。
- ✗ Stage B2 開放方向（cae_alloc_013）：`GateFail`。模型決定 sign → B2 Δ−0.62~−0.74(W48)至±0.04(W60)，
  全面 << B1。模型方向輸 TSMOM 規則 + equity 空單腿結構虧（cae_006）→ **乾淨確認設計決策正確**：
  模型價值嚴格限「分散保留下的權重 tilt」單軸——選股(Path A)+方向(B2)皆 NoGo，唯權重(B1)GO。

## 暫定 Lesson 候選（待結案確認）

- **L-CAA01（暫）**：跨資產（高波動 crypto + 低波動 equity）TSMOM 池中，inverse-vol 配置系統性
  砍掉高風險調整報酬的 crypto 腿 → **vol-parity 反輸 equal-weight**。配置 benchmark 應以
  equal-weight（≈ random-null p50）為真實門檻，非 vol-parity。
- **L-CAA02（暫）**：Path A k=1 單倉輪動 supervised — {strength,vol,rank}→風險調整報酬的 GBDT
  選股**無法贏 equal-weight、selection power vs null 弱且 regime 不一致**；perfect 上界 ~3-4.5 證
  訊號 ex-post 存在但不可預測。第四度確證 saga「ML 不勝啟發式 / OHLCV 衍生特徵天花板」根因。
- **L-CAA03（暫）**：以**完整 V3 processor 109 特徵（= MultiTargetEnv 字面 obs）**重測跨資產 selection，
  train IC 0.47→0.82（更過擬合）但 valid IC 未升（A −0.001 / B +0.088、regime 翻）→ **否證「特徵太薄」**，
  確認 OHLCV 衍生表徵天花板 ~0.04-0.05 valid IC。**方法學**：質疑「ML NoGo 是否特徵不足」時，用
  訓練 pipeline 的完整特徵表徵 + train/valid IC 對照（過擬合 vs 泛化）便宜地一翻兩瞪眼，免跑 RL。
- **L-CAA04（暫）**：selection 訊號天花板 **model-and-paradigm agnostic**——GBDT（regression，train IC 0.82）
  與 full-feedback policy gradient（RL proxy，train IC 0.14）過擬合程度差 6×，但 valid IC 都收斂到同一
  ~0.05（A regime 翻至 0）。**牆是訊號的性質，非學習器/範式缺陷**；reward 調參榨不出不存在的訊號。
- **L-CAA06（暫，方法學）**：判別「valid IC 低 = 無訊號 vs 分布偏移 vs 關係漂移」三因——用 domain-classifier
  AUC（covariate shift）+ PSI（哪些特徵漂）+ **per-feature IC train vs valid 變號 / IC(train,valid) 相關**
  （concept drift）三聯診斷。本案：AUC 中度但 IC 相關隨 regime 變（bear 0.25 / bull 0.43）證**根因是
  concept drift 非 covariate shift**；且 valid IC 追隨「關係穩定度」而非「輸入分布相似度」。可重用於任何
  「OOS 退化是過擬合還是 regime」的歸因。
- **L-CAA07（暫，方法學）**：① 時序連續區塊的 covariate shift 是**內生**的（walk-forward 相鄰 fold domain-AUC
  ≈0.94，比單一遠切割還高），**換 walk-forward 不會消除分布差異**；但 IC 與 domain-AUC **解耦**（AUC 平、
  median IC 隨 W 從 −0.04 擺到 +0.05）→ 分布差異非 IC 限制因子。② **regime-conditional 訊號的 rolling window
  選擇與常規相反**：短窗過擬合單一 regime（median IC 轉負、%pos<50%），**長窗（≥4y 跨多 regime）才穩**
  （+0.05、%pos 69%）；綁定約束是 regime cycle 數非樣本數，故 window 大小無法突破天花板。
- **L-CAA05（infra/方法學）**：MultiTargetEnv multi-target 訓練路徑**從未端到端驗證**（obs 取全欄含
  Date/raw OHLCV、price=最後欄與 V3 佈局衝突、`self.datetime` 未串、dates 未從 DataLoader→make_env 傳入）。
  要跑需動 4 shared 檔。**輕量離線 RL proxy（contextual bandit / policy gradient 直接在特徵上選股）可在不碰
  env 下補 sup∥RL 對照**——當 env 路徑未驗證且先驗 NoGo 時的高投報替代。
