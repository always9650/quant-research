# tw_universe_gate — Research Tree

**Campaign 問題**：能否只用 Train 內部資料建立有統計依據的 Universe Selection Gate（L1），
重新選出穩定、行為不塌、仍保有資訊量的標的物池，並誠實驗證它是否降低 train/valid/test
分佈差距、是否比 L2 stable49 特徵選擇更有效（或只是輔助槓桿）、值不值得進 RL？

**繼承（root，來自 tw_dist_stable PAPER + tw_1min_featfilter PAPER）**：
- 日線 L1 池組成（balanced/full × incl/excl late-entry）= 非槓桿（AUC≈0.99 跨全部變體）——
  但該掃描只測了「組成配比」，未測 per-symbol drift-targeted selection（本 campaign 的缺口）
- L2 特徵選擇 = 唯一強槓桿（0.989→0.807，stable49）；穩定選擇 = 免費 OOS 改善
- §5.5：漂移主體是 within-name regime 非穩態、非組成漂移（gap 0.003–0.006）→ 對 L1 axis 的強先驗不利
- L-DS-M1：純穩定性目標退化（空集/最穩池最小化）→ selection rule 必帶資訊保留錨（晚折 MI floor）
- L-DS-M2：大 n 下逐特徵邊際檢定全顯著無鑑別力 → 判定做在聯合度量 + 效果量 frontier
- 1min featfilter：pilot 只可排 drift、MI 資格判定必須全基底 → per-symbol MI 不可靠，資訊錨一律 pooled

**紅線**：
1. test（post-2022）僅 frozen 最終驗收一次；所有 selection rule 只用 pre-test 資料。
2. selection 用的 per-symbol 統計量只算自 Train 前段（selection window），以 Train 後段
   （selection 未見）驗證 persistence——避免 selection 對 fold 噪音過擬合。
3. 每個 selected universe 必配 size-matched random control（分離「選對股票」vs「池變小」效應）。
4. 防 collapse：archetype entropy + (CAGR,vol) 分位格覆蓋 + liquidity floor，只驗證不控制目標。

```
root（dist_stable L1 非槓桿先驗 + per-symbol selection 缺口）
├─✓ T001 | per-symbol 指標表 + persistence gate | per-symbol 聯合 AUC 結構性飽和(~1.0 無鑑別力=L-DS-M2 鏡像)；KL persistence raw 0.30/0.39 但近半是 n_train_bars confound(ρ−0.49)，n-adjusted 後 0.12/0.20(仍 p<1e-5，precision ~55%)=訊號真實但弱；score⊥liquidity(−0.15 偏高流動性)⊥vol⊥anchor IC | Keep → [report](reports/ug_001.md)
├─✓ T002 | 候選池掃描 11×2（Exp B+C train-internal） | **drift-selection 軸死**：lowdrift400 AUC 0.8184 落 random 帶(0.813–0.822)正中、highdrift 0.8101 同帶內(雙側對照皆不動)=pooled 漂移是全市場 regime 共同分量(§5.5 佐證)；longhist400 0.7931 唯一帶外(coverage 軸=T001 confound 預言的真槓桿)但 MI h5 邊際損失；mifloor 設計錯誤(per-symbol IC 篩反更漂 0.833)；池變小本身升 AUC(full_all 0.8069 低於所有 400 池)；多樣性全未塌；L1 效果量 ~0.01–0.02 ≪ L2 0.18 | Refine → [report](reports/ug_002.md)
├─✓ T003 | coverage 軸機制分離 | 階梯 dose-response 存在（lh200/400/700 Δ vs rand = −0.057/−0.023/−0.015；random 帶隨池縮小單調升=池規模效應）但 **tail-600 calendar 對齊後翻號**（lh400 0.8783 > rand 帶）＝ longhist 優勢是 **fold 幾何 artifact**（per-symbol 相對折把歷史長度混進量到的漂移），非成熟公司更穩；lowdrift200 最強濃度僅 −0.017 仍二階；**longhist200 晚折 MI 全 h 制霸（h20 唯一 +0.0104）非池規模效應**；預註冊 frozen：{full_all, longhist200, rand200_s0}×{full109, stable49} + train→test AUC | Keep → [report](reports/ug_003.md)
├─✓ T004 | frozen test（唯一一次 post-2022） | Rule1：longhist200 train-internal MI 制霸**不轉移 OOS**（h1/h5 反輸 rand200，僅 h20 較不負 0.001–0.003=null 帶量級）；Rule2：Train→Test AUC full109 三池 ±0.006＝artifact 歸因 OOS 確認、stable49 L1 效應 ≤0.02 **vs L2 軸同邊界 −0.21**；stable49≥full109 每池每 h（免費改善第三次複現，h1 +0.01653≈前作 +0.01563）；h1/h5 統計 GO、h20 NoGo、成本牆不變 → RL NoGo | Converge → [report](reports/ug_004.md)
└─ CLOSED 2026-07-04：L1 universe selection = 非槓桿（drift-targeted 死；coverage=fold 幾何 artifact；唯一 defensible 池規則=衛生 floor）；L2 仍是唯一強槓桿；L-UG01~04 → [closure](closure.md)
```
