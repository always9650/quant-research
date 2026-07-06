# tw_regime_conditioning — Closure（2026-07-06 結案）

**Campaign**：分佈穩定資料集研究線的終局檢驗——L1 池死（L-UG01~04）、L2 撞 0.807 殘餘
floor、L3 弱之後，唯一未否證的資料集軸：把 regime 狀態顯式條件化（z），檢驗 within-state
P(x)/P(y|x,z) 是否穩定。981 檔衛生池、日線 v3、train-internal；3 trials；
**test（post-2022）未接觸**（依預註冊 D 規則主動放棄 frozen，維持僅被 ff T004 用過一次）。

## 預註冊判定問題的答案（A–D 全數回答）

1. **(A) within-state P(x) 穩定性——否，且市場級條件化主動變糟**。stable49 加權
   within-state AUC：mkt_vol2 0.8118→0.8504、mkt_quad4 →0.8602（Δ −0.04~−0.05，
   ≈ shuffled-z null = 切 episode 的機械效應）；sym_quad4 +0.004 = 純 null。
   calendar-split 對照 ≈ 相對折（無 L-UG02 幾何 artifact，是真 calendar 漂移）。
   **full109 機制 cell：within-state 仍 0.997+——離散 regime 態吸收不了連續 vol 水位
   座標的漂移**。機制：漂移不是「離散定態的混合」，是態內連續非穩態；市場態切片
   對齊到相異 calendar 世代，within-state 早/晚反而更可分。
2. **(B) P(y|x,z) 是否更穩——否（0/9 cell）**。唯一殘跡 mkt_vol2 Δ 三 h 全正
   （+0.0015~+0.0043，h1/h20 過 8-rep null p95）但 ≪ 0.005 nats 實質門檻（~0.2–0.4%
   H(y)）；h20「較不負」與 universe_gate longhist h20 殘跡同構，null-帶級。
   **global-fit ≥ state-fit（多數 cell）= z 未解鎖全域 tabular 模型學不到的條件結構**
   （模型自己能從特徵學 vol 條件行為，顯式切態只損失資料）。sym_quad4 real Δ 一致
   **低於** shuffled null——真實態邊界（波動轉折處）主動有害。
3. **(C) z online 可用性——否**。episode run length median 4–11 天 ≪ 20 天 gate
   （p25 = 1–2 天，日頻 binary 門檻無 hysteresis 天然抖動）；佔比年級全有/全無
   （VolHigh 2019=0.06→2021=0.95；BearLow 2021=0.000）= 條件化在 calendar 上退化為
   切世代。
4. **(D) 否證出口——生效**：**資料集軸全關（L1 池 / L2 特徵 / L3 normalization /
   L4 頻率 / regime-conditioning 全部窮盡），僅剩觀測模態外移**（跨資產／order book／
   on-chain，dist_stable §7 唯一倖存方向）。RL NoGo、h1/h5 經濟邊際、h20 NoGo 全部不變。

## 交付（非交易 alpha）

- **方法學：shuffled-z null（循環滾動 z）**——條件化比較的正確 null：保佔比與 episode
  run 結構、破壞與 x 對齊，天然 size-matched + calendar-episode-matched（L-UG01 的
  conditioning 版）。本輪三處表面效應（mkt 變糟大半、sym A 的 +0.004、sym B 的
  null>real）全靠它定位。
- **資料事實：raw 宇宙覆蓋斷崖**——僅 ~44 檔回溯 2012，橫斷面 ≥100 檔自 ~2017-06 成立
  （私有雲快照深度）；任何市場級橫斷面量在此宇宙的有效域是 2017-06 之後。
- 工具 `regime_conditioning.py`（zbuild/sweep/mi；per-state 遮罩 + within-state 相對折
  + calendar-split 對照 + shuffled-z null），可重用於任何未來條件化候選。
- ⚠️ cache 衛生：舊 session `5e221c8e` dist_stable_cache 現存一組 2026-07-06 誤建的
  **92-特徵** `{SYM}_v3_zscore.npz`（enable_volume=False；本 session 權限不可刪）——
  消費前必查特徵數，或改用本輪 109-特徵重建版（本 session scratchpad）。

## 飽和軸

- regime-conditioning（MA×ATR 象限語意、市場級與 per-symbol 級、2/4 態）：A/B/C 三判定
  全死，勿再掃離散態條件化；z 平滑/hysteresis 變體不立案（A/B 雙死使其無意義）。
- **資料集軸整體（L1/L2/L3/L4/conditioning）宣告全關**——分佈穩定的可達上限就是
  stable49 的 0.807 floor + 免費 OOS 改善；此線後續不再立案。

## Open threads（不重開本 campaign）

- mkt_vol2 h20 條件增量 +0.0043（過 null 未過實質門檻）——與 longhist h20 殘跡同構的
  「長 horizon 過擬合較少」信號家族第二次出現；僅記錄，量級不可操作。
- 觀測模態外移 = saga 唯一未否證前進方向（跨資產已有 OOS 正結果先例：cross_asset_alloc
  / cross_asset_equity campaign）。

## baseline.md diff

§C-5 新增 **L-RC01**；§C-6 campaign 索引新增 tw_regime_conditioning 條目。
