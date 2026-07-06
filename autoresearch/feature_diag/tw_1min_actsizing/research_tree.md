# tw_1min_actsizing — Research Tree

**Campaign 問題**：tw_1min_l3session closure「未來工作 (1)」——h60 activity/vol-clustering
成分（sess-MI +0.0225、rank1350 h60 增量 +0.007）接 **sizing/vol-targeting 軸**。離線監督式，
不投 RL。核心成敗一問：**穩定 101 特徵集對 trailing 類基線在 per-session realized-vol/activity
預測上有無 OOS 增量**——不是裸 IC/MI。

**繼承（root）**：
- L-FF01：方向軸全線 NoGo（根因 A 經濟量級）；h60 MI 語意 = 純 activity/vol-clustering
  （featfilter PAPER §4.3：h60 activity +0.0158 / direction|move +0.0064）
- L-L3S01：h≥60 監督 probe 必用 per-session 標籤（bar-based 44% 跨隔夜稀釋，sess_pure MI
  +70~78%）；label 完整序列先算再 subsample；40 檔基底、3 時折、null band + posctrl 每輪
- 40 檔雙 cache 重用：`.diag_cache/tw1min_featfilter/*_v3_hm.npz`（zscore100 deployed）+
  `*_v3_rawnf_hm.npz`（NaN-preserving raw，供 prefill/rank1350 臂事後變換）
- **⚠️ BTC sizing 軸 kill 先驗（[[project_exposure_cost_axes_exhausted]] OQ-34 脈絡）**：
  波動「絕對可預測性」不值錢——BTC vol 殘差 IC 0.6-0.8 但對 Trailing_RV 零增量。
  **一切判準 = 增量於 trailing 類基線**。

**紅線**：test（post-2022）至多接觸一次、預登記 confirmatory；該 test 期已被 ff T004 消耗
一次（l3session 主動未碰）→ 本 campaign 任何 frozen 結果 = **同一 test 期第二次使用**，
報告必須明示。新目標變數（realized vol）不豁免。所有基線/特徵集/超參選擇只用 Train 內部 3 時折。

## 可否證假設（預登記）

| ID | 假設 | kill 條件 |
|---|---|---|
| H1 | per-session RV/activity 目標可預測，trailing/EWMA/HAR-session 基線鋪出高 floor（vol-clustering 一階效應） | 無 kill（基線地圖本身是 deliverable）；記錄最強基線 + 目標早/晚折漂移 |
| H2 **（campaign kill gate）** | 穩定 101 集 stacked 於最強基線之上有 OOS 增量：ΔMI_LB > null p95 **且** ΔQLIKE 改善同向 | Δ 落 null 帶內 → **NoGo 結案**（BTC Trailing_RV 教訓在 TW 1min 複現，sizing 軸關閉） |
| H3 | 增量（若有）依 L3 臂而異（rank1350 h60 +0.007 先驗）：{cacheref, rank1350, prefill} 臂 Δ 排序 | 臂間 Δ 差 < null 帶寬 → L3 協定對 sizing 軸無關緊要（單純 ablation 結論） |
| H4 | 經濟 bound：Moreira-Muir 式推導 + TW 60bps + 換手率下界 → overlay Sharpe 改善上界 > 0 | bound ≤ 0 → 不建 backtest 直接 NoGo（即使 H2 過） |

## Trial 計畫

- T001 目標定義掃描 + 基線鋪滿（無 ML 特徵）：4 目標（rv60_sess / rv_rest / rv_next_sess /
  act60_sess）× {trailing-RV 多窗, EWMA, HAR-session} 矩陣；QLIKE/R²(log)/MI_LB per cell；
  最強基線認定 + 目標漂移
- T002 特徵增量 kill gate：{stable101×cacheref, +rank1350 臂, +prefill 臂, full111 對照} ×
  baseline-only GBDT vs stacked GBDT；ΔMI_LB/ΔQLIKE + label-roll null + posctrl（洩漏 h5 前視 RV）
- T003 經濟 bound（純解析，無新訓練）
- T004 frozen confirmatory（**僅** H2 過 且 H4 bound>0；test 第二次使用明示）

```
root（L-FF01 + L-L3S01 + BTC sizing kill 先驗；40 檔 1min v3 雙 cache）
├─✓ T001 | 4 目標×14 基線矩陣（無 ML） | H1 證實：基線吃掉 const floor ~80% QLIKE gap（R² 0.59-0.78，act60 0.39）；probe 雙空間 powered（posctrl MI +0.07~+0.10 ≫ null、reg leak Δqlike −0.017=power 尺標）；協定修訂×3：VOL_FLOOR 1e-5（零RV窗 −18σ 病理）、主判準改 ΔQLIKE_trim（tercile-MI 於水位目標依賴 panel 寬度）、T002 frontier=M0 GBDT 非單一 OLS cell | Keep → [report](reports/as_001.md)
├─✓ T002 | 增量 kill gate：a=trailing 基線、b=+tod 季節性校正 | **H2 過 gate**：a 表面 Δ 大（rv60 trim −0.038）但含 tod 混淆（101 集有 hour/minute、M0 無；rvnext 無 tod 變異 Δ 僅 1/6 為旁證）；b 校正後存活 ~65%——rv60 **−0.0254~−0.0273**（null [−0.006,+0.004]、1.7× 尺標）、act60 **+0.051~+0.055**（≥posctrl）、rvnext −0.006（統計過、量級小）；**BTC Trailing_RV 零增量教訓不複現**；H3 否證：3 臂×2 集全等價（L3 協定對 sizing 無關、stable101≈full111 漂移特徵不誤導 sizing）→ 部署可維持 cacheref×stable101 | Keep → [report](reports/as_002.md)
├─✗ T003 | 經濟 bound（解析、零新訓練）| **H4 kill 觸發**：常數μ+pooled s+最佳臂+30bps 單邊全慷慨仍 net≤0——bar 路徑（ΔR²0.067 但 τ 0.4-0.8/day）cost/gain 11-32×、session 路徑（τ 便宜但 ΔR² 剩 0.007）4.8-22×；**結構矛盾=增量載體在 60min 尺度，兌現須高頻調倉、省換手則增量消失**；唯一 net>0=futures 執行（範圍外、上界 0.09%/y≈0）；test 期完好未動 | Saturate → [report](reports/as_003.md)
```
