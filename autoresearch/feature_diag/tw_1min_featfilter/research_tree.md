# tw_1min_featfilter — Research Tree

**Campaign 問題**：`kline_freq=1MIN` 下 v3 的哪些 feature family 造成 train 內部時間分佈落差？
能否只用 Train 內部 walk-forward 子折過濾 feature 降低 drift、保留資訊量？值不值得進 RL？

**繼承（root，來自 tw_dist_stable PAPER）**：
- L2 特徵選擇 = 分佈穩定唯一強槓桿（日線 0.989→0.807）；L3 弱（固定 zscore）；L1 非槓桿（固定 40 檔 1min 基底）
- 純穩定性目標退化（空集最穩）→ selection rule 必帶晚折 MI floor（§5.7 frontier 規則）
- §5.6 頻率階梯：5MIN full-AUC 0.903、top-drift = MS_BodyRatio_1 / MS_*_1440 / Shadow 類；1MIN 因成本未跑 → 本 campaign 補上
- 1min 語意重校：MS_*_1440 ≈ 5.3 sessions（非日線 5.7 年）；Regime VolPct 5000-bar ≈ 3.5 天（非 20 年）——日線結論不得照搬

**紅線**：test（post-2022）僅 frozen 最終驗收一次；所有 selection rule 只用 Train 內部子折。

```
root（dist_stable §5.6 繼承）
├─✓ T001 | pilot 12 檔 family 歸因 | 1min drift 主源=MS_Range/BodyRatio 短period（no_ms_range AUC 0.950→0.736 但丟 h5 MI −0.045）；cap ladder 全平=長窗軸在 1min 失效（日線結論不可搬）；signflip=0（concept 穩）；h≤5 label 29-58% zero-return→h5 MI +0.154 混 activity 語意警告 | Refine → [report](reports/ff_001.md)
├─✓ T002 | 全 40 檔複測 + ms_range 2×2 拆解 | drift 載體=有號短 period BodyRatio（MS_BodyRatio_1 單特徵 KL 0.372；no_msr_short −4 特徵 AUC 0.917→0.741）；level/long 無辜；T001 h5 MI 損失在 40 檔反轉→no_ms_range 成 frontier PICK（0.7395/+0.0462≥floor）；殘餘=Shadow/Body 擴散（同日線 §5.2 結構）；12 檔 MI 排序不可靠（lesson） | Keep → [report](reports/ff_002.md)
├─✓ T003 | 最小砍集 + MI 語意分解 + combo | drop_body15（−2 特徵）AUC 0.7513 = no_msr_body（98% 效果，漂移由 BodyRatio_1+5 聯合攜帶）；MI 分解：h1 主體=dir|move +0.10（不可交易 bid-ask bounce）、h5 對半、h60=activity；被砍特徵兩種語意 MI 零貢獻=高漂移零增量；frontier PICK=msr_short_no_stat（0.7385/+0.0466） | Keep → [report](reports/ff_003.md)
├─✓ T004 | frozen test（唯一一次 post-2022） | winner 全 h GO（+0.042/+0.072/+0.001）；full h5 = −0.069 顯著低於 null band = 漂移特徵 OOS 主動誤導；「免費改善」升級為決定性（0.141 nat swing）；統計 GO 語意=不可交易微結構（成本牆不變）→ RL NoGo | Converge → [report](reports/ff_004.md)
└─ CLOSED 2026-07-03：winner=msr_short_no_stat(101)；MS_BodyRatio_1/5 拒絕清單；L-FF01 → [closure](closure.md)
```
