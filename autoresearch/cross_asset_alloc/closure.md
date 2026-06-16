# cross_asset_alloc — Closure（work-in-progress）

> Campaign 進行中。結案時填冠軍配置、飽和軸、open threads、baseline.md diff。

## 狀態

- ✅ Stage 0：切分固定（2018 起、A/B 兩切法）、四 benchmark 量齊。
  **關鍵發現**：vol-parity 為池中最弱合理 benchmark，equal-weight 6/6 窗壓過；opt 上界 ~2.0 但集中。
- ✅ 主對手裁示（2026-06-16）：**equal-weight 為主 gate**，vol-parity 降次要參考。
- ✗ Stage A1 supervised（cae_alloc_001）：**GateFail**。GBDT top-k 單倉輪動兩切法皆未顯著贏
  equal-weight，selection power vs null 弱且不一致；perfect 上界 ~3-4.5 幾乎未捕捉。
- ⏸ A1 RL 臂是否投入待裁示；或跳 Path B（組合權重）。

## 暫定 Lesson 候選（待結案確認）

- **L-CAA01（暫）**：跨資產（高波動 crypto + 低波動 equity）TSMOM 池中，inverse-vol 配置系統性
  砍掉高風險調整報酬的 crypto 腿 → **vol-parity 反輸 equal-weight**。配置 benchmark 應以
  equal-weight（≈ random-null p50）為真實門檻，非 vol-parity。
- **L-CAA02（暫）**：Path A k=1 單倉輪動 supervised — {strength,vol,rank}→風險調整報酬的 GBDT
  選股**無法贏 equal-weight、selection power vs null 弱且 regime 不一致**；perfect 上界 ~3-4.5 證
  訊號 ex-post 存在但不可預測。第四度確證 saga「ML 不勝啟發式 / OHLCV 衍生特徵天花板」根因。
