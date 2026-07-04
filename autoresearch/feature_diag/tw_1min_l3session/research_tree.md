# tw_1min_l3session — Research Tree

**Campaign 問題**：(A) L3 normalization 在 1min 原生重掃——zscore(w=100) 是否仍是聯合 AUC
frontier 贏家？**rank 類變換能否「救回」被拒特徵 MS_BodyRatio_1/5**（granularity 漂移在
rank 空間是否消失）？(B) per-session 效應——1min 序列跨隔夜黏合對 drift 與 MI 各貢獻多少？

**繼承（root，來自 tw_1min_featfilter L-FF01 + tw_dist_stable §5.3/§5.7）**：
- 1min drift 主源 = `MS_BodyRatio_1/5`（單特徵 KL 0.372，tick 粒度/activity 漂移，rolling zscore 救不了分母粒度）
- 穩定 101 集 `msr_short_no_stat` frozen 每 h OOS MI ≥ full、h5 反轉符號（決定性改善）；RL NoGo（經濟量級，根因 A）
- 日線 L3 先驗（未在 1min 驗證）：zscore 勝 rank 的關鍵在**聯合 AUC**（rank 邊際更好但聯合更差）；expanding rank 注入時間性更糟；統一正規化更糟；度量打架以聯合 AUC 為準
- frontier 規則（§5.7）：晚折 MI ≥ full floor 中取最低 domain-AUC；floor 錨 = zscore100 full_v3（AUC 0.9172 / MI mean +0.0446，ff_002）
- L1 池軸非槓桿（L-UG01~04）不碰；window-cap 軸 1min 全平不重掃
- 方法學：label 完整序列先算再 subsample；MI 資格判定全 40 檔；每輪 null band + posctrl

**紅線**：test（post-2022）本 campaign 至多接觸一次且預登記為 confirmatory——**該 test 期已被
tw_1min_featfilter T004 使用過一次，本輪任何 frozen 結果須明示「同一 test 期第二次使用」限制**。
所有 L3/session 規則選擇只用 Train 內部子折。台股 09:00–13:30 連續交易無午休；session = calendar day。

```
root（L-FF01 + dist_stable §5.3/§5.7 繼承；40 檔 1min v3 基底、.diag_cache/tw1min_featfilter/）
├─⌛ T001 | L3 變體原生重掃（full 111 特徵、事後變換共 raw cache）：zscore{30,100,270,1350}/rank{270,1350,5000}/tanh100/zscore100_soft vs cacheref | （待跑） | → reports/l3s_001.md
├─  T002 | 贏家 L3 × L2 交互：{full_v3, msr_short_no_stat, drop_body15} × {zscore100, L3 贏家} — 濾特徵 vs 換正規化 vs 並用的 frontier 支配關係 | （待跑）
├─  T003 | per-session label（跨日 forward return 剔除）MI/label-drift 對比 + 時段分層（開盤/收盤30min/盤中）domain-AUC | （待跑）
└─  T004 | （視 T001–003 是否產生新 winner）frozen confirmatory，一次；同 test 期第二次使用 | （未定）
```
