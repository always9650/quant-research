# Research Tree — well_gen12（新 observation 模態 gate；價格內模態窮盡後的第一口「價格外」候選井）

ROOT：北極星生成清單 (a)–(d) 全測畢（L-WG7-01 / L-WG8-01 / L-WG9-01 / L-WG10-01 / L-WG11-01），依 `_common.md` §★ 末段協定注入價格外 observation 模態——C1 Deribit DVOL / C2 CFTC COT / C3 DefiLlama 穩定幣 / C4 blockchain.info 鏈上 / C5 Binance Vision 強平 + 簿深，五模態同框單一預登記；每模態特徵 ≤ 6 預先指定、對齊 W1 段決策時刻 ts+4h、PIT 規則明示；基線 K1（wg8）；label y_net / cs24（主）/ vs5（只報）；讀出 wg8 HGB + temperature；報讀 +0.005 且 > null p95 ≥ 2 折、立案 +0.01 且 3/3；同構 null = 各幣內循環平移 30–90 段。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。spec 凍結 88abcf8。

├─✓ P0 | 抓取 + PIT / 覆蓋審計 | C1–C4 + C5 bookDepth 可得（免費、無 key）；**C5 liquidationSnapshot 不可得**（Vision daily / monthly 目錄皆空）→ C5 剩簿深 2 特徵；PIT 自檢全 PASS（COT 自持倉日 ≥ 96h、日線 ≥ 24/28h、C1/C5 bar 收盤 ≤ dec）；覆蓋 C2/C3/C4 ≈ 全 dev、C1 2021-04 起（fold 0 無 train）、C5 2023-01 起（fold 1 valid 47%、fold 2 全）；冗餘 R²_K1 最大 C3 0.49 / C2 0.47 / C1 0.40 / C4 0.14 / C5 0.16 | Keep → [report](reports/wg12_p0_audit.md)
