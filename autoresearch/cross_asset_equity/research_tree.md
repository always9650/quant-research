# cross_asset_equity — Research Tree

> 美股 × crypto 跨資產 breadth。分支 `exp/cross-asset-equity`。主目標 = G3 breadth B_eff。
> 圖例：✓ 完成 / ▶ 進行中 / ○ 待辦。Gate 詳見 design.md。

A0 資料就緒
└─✓ cae_000 | yfinance 25 檔美股日線 → Datas/universal/{SYM}_1day.npy（drop-in）；25/25 OK，min 14.0y/max 26.4y，無 >7d 缺口 | Keep

A1 G1 美股 TSMOM edge（breadth 前提）
├─✓ cae_001 | tsmom_scan 日線掃 25 檔 | 慢速 L≥120d net@maker +299bps Sharpe 0.36，20/25 正，快速全負（慢活快死跨資產）；輸家=HPQ/INTC/TXN/IBM/ADI（survivorship 控制有效） | Keep → [report](reports/cae_001.md)
└─✓ cae_001b | beta 分解 | **beta 假設推翻**：beta −0.055 近市場中性，residual ann +8.9%/Sharpe 0.42 去牛市存活 → edge 非 equity-beta、B_eff 將是訊號分散 | Keep → [report](reports/cae_001b.md)

A2 G2 跨資產類別 ML 普適
└─✓ cae_002 | leave-one-asset-class-out XGB/HGB 並列【用戶主軸】 | **NoGo：規則完勝 ML**（rule_be +404/+596 >> cross ML +67/+326）；ML 未脫 null、MI_LB 全負、transfer<0.7；XGB≡HGB（非 artifact）；副發現=美股訓→crypto 勝 crypto 自訓(過擬合)但仍輸規則→通用動量真實且簡單 | Keep → [report](reports/cae_002.md)

A3 G3 breadth【主獎】
└─✓ cae_003 | g3_breadth crypto9+美股20 日線【主獎】 | 交叉 ρ̄≈0.04-0.06（saga最乾淨），B_eff 2.6→5.8(2.2×)；per-symbol 等權 breadth≠edge 仍成立，但 **2-basket vol-parity Sharpe 0.5→0.73-0.84 逼近上界=首次 breadth 可捕捉**；增益主來自 equity sleeve 本身好+去相關 | Keep → [report](reports/cae_003.md)

A4 成本 + 結案
├─✓ cae_005 | trend-strength 探針(Q3) | 美股 hit-rate 隨動量強度單調↑(0.518→0.586,Δ+0.068),幅度過濾器有料;crypto 雜亂無料(複現A4) → 修正「幅度沒用」結論 | Keep → [report](reports/cae_005_006.md)
├─✓ cae_006 | long-only vs long_short(Q5) | 美股 long_only dev0.94/OOS1.12 完勝 long_short(0.31/0.86)且不崩;空單腿結構性虧→移除更好,多頭artifact未複現uxp_006;**long_only 合併 vp_WF 1.10>0.88,交叉corr−0.016更低** → 修正 Q5 | Keep → [report](reports/cae_005_006.md)
└─✓ cae_004 | 真實成本 + walk-forward vol-parity | equity edge 10bps 下幾乎不動(breakeven 300bps)；**vp_WF 0.74-0.89 略勝 in-sample=可實作非 look-ahead**；OOS 2022-26 0.648 撐住但逐年 lumpy(2018/19/22 平負) → [closure](closure.md)

## Open threads（暫不做）
- point-in-time 成分解 survivorship（需外部資料源）。
- 美股長歷史 OOS 顯著性（Phase 2 變體；本 campaign 主軸是 breadth 非顯著性，列為後續）。
