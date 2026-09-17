# tw_stock_microstructure — research tree

> 立案 2026-09-17（分支 `worktree/tw-futures-w1`）。四項獨立量測 / 設計：W1 個股期可行性清點、W3 制度性自然實驗事件表（只設計）、W2 台股 Layer 1 特徵地圖、W4 監督式上界 probe。**不重開** tristate 任何臂。規格 [design.md](design.md)（§3 W1 已凍結；§4 W3、§5 W2/W4 執行前寫入）。

```
root: 成本牆 102 bps/日 之下，台股面還有哪些「載體 / 結構 / 特徵 / 上界」格子沒量過
├─✗ W001 | W1 個股期可行性清點：高漂移名字（日內腿 D1–D3）∩ 有合約 ∩ 當日 ≥ 100 口，逐年逐日；kill = 任一年 < 20 檔/日 | 資料層 `futures.daily`（3.54M 列、2018-11 起、cron 23:20）/ `stock_contracts` 351 / `margin_snapshot` 落地；**N/day 年均 6.3–17.5、8/8 年 < 20 → kill**；死因 = 漂移愈負愈沒有期貨（D1 有合約 2.5–20% vs D10 48–84%，P-W1-03 反向），不是市場太小（有合約 201→272、≥100 口 110→205）；收盤報價價差 p50 40–55 bps 與現股當沖 43.5 同量級（事實列舉，非成本結論）；L-MIC01 | GateFail → [report](reports/w001_futures_census.md)
├─✓ W003 | W3 制度性自然實驗事件表（只設計、不跑） | 11 條事件（E01 逐筆交易 / E02 漲跌幅 10% / E03 當沖稅展延 / E04 盤中零股三斷點 / E05 處置分盤 / E06 期貨結算日 / E07 MSCI-FTSE / E08 除權息 / E09 月營收 / E10 融資斷頭 / E11 限空令+3.5% RD）四項齊備、先驗區間預註冊；優先序 E05（L-TRI01 機制直接檢定，3,700+ 段）> E11 / E08 / E09 > E04 / E06 / E07 / E10 > E01 / E02 / E03；E01 與 E11a、COVID 混淆；E07 名單 needs_data、E11 b/c 起訖 needs_verification | Keep → [report](reports/w003_event_table.md)
├─✓ W002 | W2 台股 Layer 1 特徵地圖：54 特徵（每個標 τ）× 6 target（intra_0915 / intra_1000 / over / h24 / h5 / h20）× 4 區塊 × 0050 MA×ATR 四象限，逐日橫斷面 Spearman IC / IR / MI | 267 格、strong_test 107（P-W2-05 ≤ 15 未命中，門檻對橫斷面 IC 太鬆、不改）；**鏡像結構**：波動／散戶家族（amp30 / dt_share / vol20 / fin_util / rs）對日內腿 IC −0.11~−0.14、對隔夜腿 +0.12~+0.15、四折與四象限全同號，合成 h24 只剩 −0.03；has_fut 為反面（+0.09 / −0.09）；衛生池動能 20/60 日對 h5/h20 為弱反轉（P-W2-03 反向）；新聞／美股前夜／股期 OI 全 no_power；locked_* 為不可成交旗標、pos_c01 等 7 格為進場視窗機械項（strong_test_overlap）→ 皆不進 W4；target sanity 與 tristate 同數（−27.5 / +34.1） | Keep → [report](reports/w002_tw_layer1.md)
└─⏸ W004 | W4 監督式上界 probe（LightGBM 尾部 + junk 臂 + 經濟上界，日內 / 隔夜兩腿） | — | — → reports/w004_supervised_bound.md
```
