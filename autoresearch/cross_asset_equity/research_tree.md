# cross_asset_equity — Research Tree

> 美股 × crypto 跨資產 breadth。分支 `exp/cross-asset-equity`。主目標 = G3 breadth B_eff。
> 圖例：✓ 完成 / ▶ 進行中 / ○ 待辦。Gate 詳見 design.md。

A0 資料就緒
└─✓ cae_000 | yfinance 25 檔美股日線 → Datas/universal/{SYM}_1day.npy（drop-in）；25/25 OK，min 14.0y/max 26.4y，無 >7d 缺口 | Keep

A1 G1 美股 TSMOM edge（breadth 前提）
└─○ cae_001 | tsmom_scan 日線口徑掃 25 檔，per-symbol + pooled net@cost / per-fold / 四檢查 → 哪些標的 edge 正

A2 G2 跨資產類別 ML 普適
└─○ cae_002 | loso_probe 改 leave-one-asset-class-out（crypto↔美股）+ XGB/HGB 並列 + ≥20-offset null + posctrl

A3 G3 breadth【主獎】
└─○ cae_003 | g3_breadth 重算 crypto9 + 美股25 日線 ρ̄ / B_eff / 組合 Sharpe vs crypto-only

A4 成本 + 結案
└─○ cae_004 | 股票日線真實成本校準 + 逐十年/去牛市 robustness → closure

## Open threads（暫不做）
- point-in-time 成分解 survivorship（需外部資料源）。
- 美股長歷史 OOS 顯著性（Phase 2 變體；本 campaign 主軸是 breadth 非顯著性，列為後續）。
