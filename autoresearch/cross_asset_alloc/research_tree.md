# cross_asset_alloc — Research Tree

> root 繼承自 cross_asset_equity closure：crypto long_short + equity long_only TSMOM vol-parity
> = saga 首個「OOS 正 + 成本穩健 + 可實作」跨資產結果。本 campaign 問「模型配置能否贏啟發式」。

```
● root | cae closure：固定等權/vol-parity 近上界 → 測模型配置
├─✓ cae_alloc_000 | Stage 0 切分+四benchmark | equal-weight 6/6 窗壓過 vol-parity；vol-parity<null p50；opt上界~2.0集中於少數名字 | Keep → [report](reports/cae_alloc_000.md)
│   └─✓ 主對手裁示：equal-weight 為主 gate（vol-parity 降次要參考）
├─✗ cae_alloc_001 | Stage A1 supervised top-k 輪動 | model 兩切法皆未顯著贏 equal-weight（A k5 .529vs.497；B k3 1.004vs1.000）；vs null 弱且不一致；perfect 上界~3-4.5 未捕捉 | GateFail → [report](reports/cae_alloc_001.md)
│   └─✗ cae_alloc_002 | 完整 V3 109特徵（=RL obs）重測 | train IC 0.47→0.82 更過擬合；valid IC A −0.001/B +0.088 未破天花板、regime 翻 | GateFail → [report](reports/cae_alloc_002.md)
│       └─✗ cae_alloc_003 | RL infra 盤點 | multi-target 訓練路徑未建成(4 shared 檔)；用戶裁示改輕量 proxy | → [report](reports/cae_alloc_003_rl_infra.md)
├─✗ cae_alloc_004 | A1 RL proxy（full-feedback policy gradient，不動 env） | 兩切法皆未贏 equal-weight(A k5 .484vs.497；B k5 .723vs1.0)、≤supervised、seed var大；policy valid IC .002/.043=同GBDT天花板(範式無關) | GateFail → [report](reports/cae_alloc_004.md)
│   └─◆ Stage A1 整體 NoGo（sup∥RL 雙否證）；下一步 Path B 或重議 campaign
├─★ cae_alloc_009 | **Stage B1 supervised** Path B 組合權重 tilt w∝softmax(z/τ) | 劑量反應：小-中tilt(τ1.5-3)贏equal Δ+0.10~0.13(達floor)、過度集中(→PathA)崩 | **Keep**(候選) → [report](reports/cae_alloc_009.md)
├─★ cae_alloc_010 | B1 對抗驗證(跨窗×seed×fold勝率×延長窗) | 方向跨窗100%正；長窗(≥3y)Δ+0.19~0.34遠超floor且隨窗單調強化；fold勝率64-73%+中位Δ正(非少數驅動) → **saga首個robust贏equal** | **Keep** → [report](reports/cae_alloc_010.md)
│   └─★ cae_alloc_011 | B1 RL臂(policy gradient→連續權重) | RL≤supervised全面：W48僅Δ+0.02、W60轉負(-0.06)；edge在GBDT predict→tilt非RL；saga再證RL無增量 | GateFail → [report](reports/cae_alloc_011.md)
│       └─⏳ B1 sup∥RL 完成(sup Keep/RL GateFail)；待 frozen test 加冕 supervised 贏家
├─★★ cae_alloc_012 | **FROZEN TEST**（test≥2024-01 單次，預註冊 W48 τ1.5） | tilt Sharpe+0.645 vs equal+0.517 **Δ+0.129**(>floor)、年化+24.2%vs19.9%、fold勝率71%；dev Δ+0.128≈test Δ+0.129 零退化；4設定全正(W60更強Δ+0.26勝率86%) | **GO 加冕** → [report](reports/cae_alloc_012.md)
│   └─◆ **saga 首個 OOS-confirmed 配置 edge**；caveat：7 folds小樣本、test期良性regime、modest、supervised-specific
├─✗ cae_alloc_013 | **Stage B2** 開放方向(模型決定sign) | B2 Δ−0.62~−0.74(W48)至±0.04(W60)全面<<B1；模型方向輸規則+equity空單腿結構虧 → 確認設計正確 | GateFail → [report](reports/cae_alloc_013.md)
│   └─◆ 模型價值嚴格限「分散保留下的權重tilt」單軸：選股(A)+方向(B2)皆NoGo，唯權重(B1)GO
├─◐ cae_alloc_014 | frozen 完整指標 + buy&hold 大盤對照 | tilt Sharpe0.65/Sortino0.76/年化24.2/MaxDD-38.9；**buy&hold恆多等權0.83>tilt0.65(beta為王)**→GO=框架內贏benchmark非贏大盤 | Refine(L-CAA08) → [report](reports/cae_alloc_014.md)
├─◇ cae_alloc_015 | 時序窗K sweep(堆疊過去K個rebalance快照) | K=1+0.128/K=2+0.148(噪音內)/K=3崩-0.119(330特徵過擬合)；valid IC三者~0 → snapshot充分、V3多尺度已吸收時序 | Saturate(L-CAA09) → [report](reports/cae_alloc_015.md)
│   └─◇ cae_alloc_016 | **連續日線時序窗(time_freq)3D→2D sweep+frozen** | tf=1重現Δ+0.116；tf=5/10/20 Δ≤0.063**全<floor0.10**、fold勝率↓≤56；frozen最佳tf=10 Δ+0.094<floor**NoGo**(MaxDD-49.3惡化)、僅tf=1守GO → 密集連續bar亦無料、序列RL先驗無增量 | **Saturate**(強化L-CAA09) → [report](reports/cae_alloc_016.md)
│       └─◆ input時序表徵軸**三證封死**(cae_002特徵豐富化/cae_015 rebalance快照/cae_016連續日線窗)：表徵非天花板，綁定約束=signal天花板+regime cycle數+小資料
├─◐ cae_alloc_005 | A1 診斷：valid IC~0.05 是分布差還是無訊號？ | covariate shift 只中度(AUC0.64-0.69)非主因；真因=concept drift(bear valid 4/10 特徵變號、IC相關+0.25)；valid IC 追隨關係穩定度非輸入相似度 → regime-conditional+regime樣本少(1熊市) | Refine → [report](reports/cae_alloc_005.md)
├─◐ cae_alloc_006 | walk-forward IC × rolling window | 分布差非單切割artifact(wf每fold AUC≈0.94更高)、消不掉；但IC與shift解耦(AUC平IC擺)確證concept drift；短窗(1-2y)medIC負(過擬合單regime)、長窗(4y)+0.05(跨regime較穩)→訊號regime-conditional要長窗；但天花板+0.05受regime cycle數封頂 | Refine → [report](reports/cae_alloc_006.md)
├─✗ cae_alloc_007 | walk-forward 實際 gate(組合Sharpe vs equal) | PASS/FAIL隨W,k翻轉(W36全勉強過<noise；W48 k1/3輸、k5+0.24過但多重比較不顯著)、逐fold勝率近coin-flip → 不一致=無robust edge | GateFail → [report](reports/cae_alloc_007.md)
├─✗ cae_alloc_008 | **Path A 強制重做**：補RL-WF缺口+整合2×2矩陣 | RL-WF k1/k3 FAIL、k5+0.02<<noise、勝率52%；sup∥RL × single/WF **四格全一致未robust贏equal** → Path A NoGo經完整矩陣確證 | GateFail → [report](reports/cae_alloc_008.md)
├─⏸ Stage A2 | Path A 開放方向 multi_longShort（前置 mask 驗證 gate） | (待)
├─⏸ Stage B1 | Path B 組合權重 固定方向 sup∥RL | (待)
├─⏸ Stage B2 | Path B 開放方向 | (待)
└─⏸ Final | 凍結 test 評一次 | (待)
```
