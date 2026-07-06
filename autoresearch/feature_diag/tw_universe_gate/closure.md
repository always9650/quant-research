# tw_universe_gate — Campaign 結案（2026-07-04）

> 問題：能否只用 Train 內部資料建立有統計依據的 Universe Selection Gate（L1），降低
> train/valid/test 分佈差距、保留資訊量、不塌多樣性，並勝過或補充 L2 stable49？
> 工具：`tools/feature_diagnostics/dist_stable/universe_gate.py` + `final_mi_probe.py`
> 新 flags（`--symbols-json` / `--train-test-auc`）。4 trials，test 僅 T004 一次。

## 終判：L1 universe selection = 非槓桿（誠實負結論結案）

1. **Drift-targeted per-symbol 選擇死亡（雙側對照證死）**：lowdrift400 與 highdrift400
   的 pooled train-internal domain-AUC 皆落 size-matched random 帶（0.813–0.822）內。
   per-symbol 漂移傾向 persistence 真實但弱（n-adjusted ρ 0.12–0.20），且它 persist 的
   東西不是 pooled 度量所量的東西——pooled 漂移主體是全市場共同 regime 非穩態
   （dist_stable §5.5 的第三次獨立證實）。
2. **唯一帶外候選（longhist/coverage 軸）是量測 artifact**：per-symbol 相對折把歷史長度
   混進漂移量測（KL 亦有 n confound ρ−0.49）。tail-600 calendar 對齊後 longhist 優勢翻號
   （−0.023 → +0.04）；Train→Test 固定日期邊界（天然 calendar-matched）上三池 full109
   AUC ±0.006 = artifact 歸因獲 OOS 確認。
3. **longhist200 的 train-internal 晚折 MI 制霸不轉移 OOS**（h1 0.0259→0.01567，
   反輸 rand200 的 0.01857）——train-internal MI 排序對池比較與對 pilot 特徵比較一樣
   不可靠（featfilter lesson 的池版本）。
4. **量級對比（本 campaign 最重要的一張圖）**：Train→Test domain AUC 上，
   L1 軸效應 ≤0.02（stable49 下 longhist −0.011~−0.021，預註冊規則邊緣）；
   **L2 軸同一邊界 = −0.21**（full109 0.889 → stable49 0.678）。L1 與 L2 差一個數量級，
   連「輔助槓桿」都勉強。
5. **不塌、不丟資訊**：全候選 archetype entropy 1.21–1.39/1.386、grid 25/25；任何子池
   pooled MI ≈ floor（篩池不丟 OOS 資訊，也不增）。
6. **RL 判定：NoGo 維持**（h1/h5 統計 GO ≈1.4% H(y) 經濟邊際、h20 NoGo、60bps 成本牆
   不變；universe 軸不改變 saga 任何結論）。

## 交付的正面結果

- **stable49 免費 OOS 改善第三次複現**：1308 檔 frozen 下 stable49 在每個池、每個 h 的
  Test MI ≥ full109（h20 −0.001 vs −0.015）；full_all×stable49 h1 +0.01653 ≈ 前作 +0.01563。
- **唯一 defensible 池規則 = 衛生性 floor**（非統計 selection）：排除 late-entry、
  coverage ≥600 Train bars、流動性 ≥p25。此為 free（不動任何度量），建議日線工作預設。
- `symbol_metrics.csv`（1308 檔 × 漂移/行為/資訊/流動性指標）可重用於任何後續池診斷。

## 方法學 Lessons（已入 baseline.md §C）

- **L-UG01**：L1 池篩選非分佈穩定槓桿——drift-targeted 選擇雙側落 random 帶；pooled
  漂移是全市場 regime 共同分量，個股 idiosyncratic 漂移傾向（persistence n-adj ρ≈0.12–0.20）
  是二階小量。任何 L1 比較必須 size-matched random control（池變小本身升 pooled AUC）。
- **L-UG02**：per-symbol 相對時間折的 fold 幾何會把「歷史長度」偽裝成「分佈穩定」
  （longhist 假槓桿：calendar 對齊翻號、固定日期 Train→Test 邊界消失）；per-symbol KL
  另有 n_train confound（ρ−0.49，直接虛增 persistence 近半）→ L1 診斷必須
  calendar-matched + n-decile 內 rank。
- **L-UG03**：層級鏡像（L-DS-M2 補完）：pooled 層級「逐特徵 KL 全顯著無鑑別、聯合 AUC
  可讀」；per-symbol 層級「聯合 AUC 結構性飽和（~1.0）、效果量 KL 才可用」。度量可用性
  取決於樣本結構層級。
- **L-UG04**：train-internal 晚折 MI 排序不可用於池資格判定（longhist200 制霸→OOS 消失）
  ——MI 資格判定必須 frozen OOS 或至少多重 control；per-symbol anchor-IC floor 同樣失敗
  （mifloor 候選反更漂）。

## Open threads（不重開本 campaign）

- longhist 池 h20 一致「較不負」（train-internal +0.0104、OOS +0.00007 vs 帶 −0.002~−0.017）
  ——老牌股長 horizon 過擬合較少的殘跡，量級 null 帶級，僅記錄。
- regime-conditioning（非單一池）與觀測模態外移（L2/on-chain/跨資產）仍是 saga 唯一
  未否證前進方向（dist_stable §7 不變）。
- **加註（2026-07-06）**：PAPER §6 未來工作 (3) 的 1min L1 重訪已被 L-L3S01（1min 主漂移
  =fill-order pipeline artifact，應以 prefill 修復而非換池）與 L-AS01（1min 方向+sizing
  雙重經濟 veto）降級為**不立案**。
