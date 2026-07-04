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
├─✓ T001 | L3 原生重掃（11 臂、事後變換共 NaN-preserving raw cache）| H1 否證：zscore100 非 1min frontier 贏家、日線 rank 排序反轉（rank270/1350 聯合 AUC 0.788 < zscore 0.914，日線相反）；H2 機制改寫：body1/5 漂移主載體=stale-fill run 結構（pipeline 產物）——prefill_zscore100（先補洞再 normalize）body1_kl 0.372→0.005、AUC 0.9172→0.7464、MI +0.0469≥floor，**不砍特徵到達 ff 冠軍同一 frontier 點**（0.7385/+0.0466）；rank 部分救回（0.03–0.08）含 min_periods gap 容忍成分；長窗 zscore 在 NaN-riddled 特徵退化（body1 恆0/body5 爆炸）；警示：prefill MI margin 僅 2× 復刻噪音、長窗臂 MI 增益疑為注入結構鏡像 | Keep → [report](reports/l3s_001.md)
├─✓ T002 | L3×L2 交互 9-cell 網格：{cacheref,prefill,rank1350}×{full,msr101,drop_body15} | H3 證實：**替代品不疊加**——prefill 下 drop_body15 完全多餘（Δ0.0001）、msr101 下 prefill 僅 −0.0046；兩路同撞 ~0.734–0.75 殘餘 floor（Shadow/Body 擴散，對並用免疫）；**部署含義：修 fill 順序後拒絕清單非必需**（prefill×full 0.7464 ≈ 砍特徵路線）、stat 家族移除是唯一殘存 L2 增量（−0.012）；rank1350 AUC 軸被 prefill 全面支配（其 h60 MI 增量 +0.007 留 sizing open thread）；PICK=prefill×msr101（0.7339/+0.0472，對現任改善幅度小、價值在結構性答案）| Keep → [report](reports/l3s_002.md)
├─✓ T003 | per-session 效應量測（4 種 MI 讀出 + size-matched 時段分層）| H4 半證實半否證：h60 跨界 44%（稀疏標的 ≪270 bars/session）、**sess_pure 標籤使 h60 晚折 MI +70~78%**（msr101 +0.0132→+0.0225；bar_within≈bar_all 證明增益來自標籤協定非讀出組成）、h1/h5 零效應；時段 drift 溫和（open30 0.913>mid 0.897）且 body1 KL 三桶均勻＝granularity 漂移非開收盤集中，**processor session-reset 不立案**；穩定101≥full 第四次複現；絕對量級仍 ~2% H(y) 不改成本牆；交付：h≥60 監督 probe 預設 per-session label | Keep → [report](reports/l3s_003.md)
├─✗ T004 | frozen 不跑，直接結案：prefill×msr101 對現任支配僅邊際（−0.0046 AUC）、sess-label 是協定非資料集、test 已被 ff T004 消耗一次——第二次接觸的證據價值 < test-mining 風險；三個結構性答案皆不需 test 佐證 | → [report](reports/l3s_003.md §5)
└─ CLOSED 2026-07-04：fill 順序=主漂移載體（pipeline artifact）；L2×L3 替代不疊加；日線 L3 排序 1min 反轉；h≥60 per-session label 協定；RL NoGo 不變；L-L3S01 → [closure](closure.md) + [PAPER](PAPER.md)
```
