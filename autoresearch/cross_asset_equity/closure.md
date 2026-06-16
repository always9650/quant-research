# Closure — cross_asset_equity（美股 × crypto 跨資產 breadth）

> 2026-06-16 結案。分支 `exp/cross-asset-equity`（base autoresearch）。全離線、npy-first、無 RL。
> 承接 [crypto_universal_expand] open thread #2 + saga 主硬牆「OOS 顯著性 / cost 刀鋒」。

## 一句話結論

**saga 首個「OOS 正 + 成本穩健 + 可實作」的跨資產結果**：美股日線慢速 TSMOM 是一條
**beta-neutral、與 crypto 近零相關、成本不敏感**的獨立 alpha sleeve；與 crypto 以 walk-forward
vol-parity 合併，可實作 Sharpe 由 crypto-only ~0.5 抬到 **0.88（long_short）；改用 equity long_only sleeve 更升至 1.10**（cae_006，long_only 交叉相關 −0.016 更低、僅犧牲市場中性）。
**但**增益主來自美股 sleeve 自身品質 + 去相關（非 crypto 載體、非 ML）；逐年 lumpy；不加冕、不投 RL。

## 五道 gate 結果

| Gate | 報告 | 結果 |
|---|---|---|
| G1 edge | cae_001 | 慢速 L≥120d net@maker +299bps、20/25 正；快速全負（慢活快死跨資產）；輸家=刻意納入的 5 檔（survivorship 控制有效）|
| G1b beta | cae_001b | **beta≈−0.05 近市場中性**、residual ann +8.9%/Sharpe 0.42 去牛市存活 → edge 非 equity-beta |
| G2 ML | cae_002 | **NoGo**：零參數規則完勝 ML（rule_be +404/+596 >> cross ML）；ML 未脫 null、MI_LB 全負、transfer<0.7；**XGB≡HGB**（非 artifact）|
| G3 breadth【主獎】 | cae_003 | 交叉 ρ̄ 0.04–0.06（saga 最乾淨）、B_eff 2.6→5.8（2.2×）；per-symbol 等權 breadth≠edge，**2-basket vol-parity 首次可捕捉** |
| Phase 4 成本/WF | cae_004 | equity edge 10bps 成本下幾乎不動（vs breakeven 300bps）；**walk-forward vol-parity 0.74–0.89 略勝 in-sample** → 可實作非 look-ahead |

## 與前兩個 campaign 的決定性差異

| campaign | breadth | edge/cost 結局 |
|---|---|---|
| crypto_universal | OOS Sharpe 0.22 不顯著 | 樣本長度受限 |
| cross_asset（CS） | idiosyncratic alpha 真實 | **effectively NoGo**：maker 刀鋒、+1bp 逆選擇翻負 |
| **cross_asset_equity** | **跨資產類別去相關（ρ̄≈0.05）** | **成本穩健**（10bps vs 300bps breakeven）+ **walk-forward 可實作** |

關鍵：日線股票慢速 TSMOM turnover ~2.6/yr → 成本不再是 binding constraint（1-min 的逆選擇刀鋒消失）。

## 誠實邊界（不加冕的理由）

1. **增益來源**：vol-parity 權重 ~73% 給美股 → 本質是「加入第二條本來就好的獨立 sleeve」，
   非 crypto 載體增強、非 ML（G2 否證）。
2. **逐年 lumpy**：vp_WF 逐年 2018 −0.38 / 2019 −0.07 / 2022 −0.29 三年平負，爆發集中 2021/2024/2025/2026 →
   tail/近期依賴；Sharpe 0.88 非穩態均勻。
3. **無 frozen-OOS 加冕**：載體 L=250 由 G1 全歷史選出（輕微 selection，惟 monthly TSMOM 是寬 family）；
   combine 雖因果，未做一次性凍結 OOS。
4. **survivorship 未消除**：25 檔為今日存活集合（未含 SUNW/NT 等下市）。

## 決策

- **不加冕為冠軍策略、不投 Phase B RL**（G2 確證規則 = 載體、ML 無增量，與 saga 一致）。
- **值得**：2-sleeve（crypto-rule + equity-rule）walk-forward vol-parity 列入 **live forward 監測**；
  成本穩健使其比 crypto-only 更接近可部署。
- 用戶命題「存在多種獲利方式」**首獲正面證據**：美股 TSMOM = 與 crypto 正交的真實第二法門。

## Open threads

1. **frozen-OOS 加冕**：切 pre-2020 dev / post-2020 OOS 重跑 G1 選載體 + G3/G4 一次性評估（含 long_only vs long_short sleeve 抉擇=事後選擇須凍結驗）。
0. **補充探針已做**（cae_005/006）：美股幅度過濾器有料(Q3)；long_only equity sleeve 嚴格更優(合併 vp_WF 1.10)但失市場中性(Q5)。
2. **point-in-time universe 解 survivorship**（需付費資料源或歷史指數成分）。
3. **第三條 sleeve**：商品/外匯/債（TSMOM 文獻跨資產）進一步抬 B_eff。
4. 慢速第二載體（crypto_universal_expand uxp_005 L≥720h）× equity 慢載體去相關疊加。

## 候選 baseline.md Lesson

- **L-CAE01**：跨資產類別（equity↔crypto）TSMOM 訊號交叉 ρ̄≈0.05（saga 最低）；breadth 在 **2-basket sleeve 層級
  vol-parity** 可捕捉，per-symbol 等權層級不可（breadth≠edge 的層級依賴）。
- **L-CAE02**：日線股票慢速 TSMOM 成本不 binding（turnover 2.6/yr、breakeven 300bps、10bps 微損）→
  解除 1-min 逆選擇刀鋒（對比 L-CA03）。
- **L-CAE03**：跨資產類別 ML（XGB≡HGB）仍輸零參數規則（rule_be 6× cross ML）；
  E→X in-class 過擬合反輸 cross-class → 「通用動量真實且簡單，ML 只過擬合」第三度確證。
