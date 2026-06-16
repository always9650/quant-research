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
- **L-CAA05（infra/方法學）**：MultiTargetEnv multi-target 訓練路徑**從未端到端驗證**（obs 取全欄含
  Date/raw OHLCV、price=最後欄與 V3 佈局衝突、`self.datetime` 未串、dates 未從 DataLoader→make_env 傳入）。
  要跑需動 4 shared 檔。**輕量離線 RL proxy（contextual bandit / policy gradient 直接在特徵上選股）可在不碰
  env 下補 sup∥RL 對照**——當 env 路徑未驗證且先驗 NoGo 時的高投報替代。
