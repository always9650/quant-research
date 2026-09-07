# Design — well_gen7（vol 狀態 label 井；北極星 (a)，用戶裁決順序第一）

> **預登記凍結（2026-09-07；Q1/Q2/Q3 皆用戶裁決）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。
> 打破的共同假設：「label = 報酬正負號」。本井問的是**二階量**：未來波動狀態、以及趨勢載體在事件後的**反轉機率**，
> 目標框架為 **sizing / 棄權**（RL 若介入只做 sizing，不做方向；北極星「RL 要給有解的問題」）。

## 承接
- L-SSL01 / L-XDA01：表徵層對方向類標籤收口；本井不再用方向 label。ssl encoder 快取（`Datas/external/ssl_pretrain/enc_*.pt`）可零成本接非方向標籤（作對照臂，非主臂）。
- event_news_probe 記錄件：FOMC D−1..D0 為 W1 唯一可區分劣勢窗（迴避候選）；事件對趨勢載體的意義=延續 vs 反轉；surprise 大小→事件後 vol 狀態。
- R-DC01 / tailmgmt（L-TM01）：肥左尾=方向錯誤固有、vol 座標不可分離兩尾——本井**不宣稱尾部可分**，只宣稱 vol 狀態可預測且可用於 sizing。

## 設計選項裁決（2026-09-07）
| # | 裁決 |
|---|---|
| Q1 label 主定義 | **用戶同意**：(a) `vs5` = log(RV_fwd5 / RV_60) 三分位為主；(c) `rev24/rev72` W1 訊號翻轉二分為次 |
| Q2 載體 | **W1 於 USDT-M 永續**（crypto_universal live 定義、maker 2 / taker 7 bps 解耦）；vol 狀態 label 只作 W1 的 sizing / 棄權，對照 W1v2 clip(σ*/σ)。「不選 (ii)」= 不做獨立 vol 交易策略（做多/空 vol 需選擇權，現貨/永續無法表達）。本 campaign 為**可行性評估**（Phase 2 經濟 gate 實算），非純研究報告。**用戶同意（09-07）：sizing 與棄權兩條路都做，以此評估優劣勢** |
| Q3 事件旗標角色 | **用戶同意**：分層變數 + HGB 特徵兩者都做 |

## 預先登記（凍結）
### 資料
- 4h PIT 語料（ssl corpus，333 標的）+ 9 幣日線 panel（xasset）；事件旗標 PIT：FOMC（`dates_fomc.txt`）、CPI/NFP（BLS archive）、Fed 演講、月結算；surprise：CPI actual−consensus（來源待定，ForexFactory 週 JSON 或 Trading Economics；若不可 PIT 取得則不用）。
### Label
- `vs5`：log(RV_fwd5 / RV_60) 三分位（fold-train 分位）；`rev24/rev72`：W1 sign 於未來 24/72h 翻轉（二分）。純 vol 面，不含方向。
### 臂（同 HGB 讀出、label-roll null 20、Go 三條件沿用 xasset）
- A：日線 own feats（含 vol20/60、hl20、carry7）；A+：+ 事件旗標（fomc/cpi/nfp/speech/expiry D−1..D+1）+ surprise；S：ssl S1 凍結嵌入 + 旗標（對照，預期 ≤ A+）。
- 分層：fomc_window in/out 分別報 MI 與 vol 狀態命中率。
### 經濟 gate（Phase 2，僅 Phase 1 過 Go）
- sizing overlay：pos × f(P(high vol))，對照 W1v2 clip(σ*/σ)；abstain：P(rev)>τ 時平倉；ΔSharpe 對 shuffled-z null、四檢查、成本解耦、左尾共現（L-ES-02）。
### 預測（已凍結，不得事後改）
- P-1 `vs5` 可預測：A 的 MI-LB > null（vol 聚集是已知事實）→ 預期 **過 Go 但增量薄**；關鍵是 A+ 的旗標邊際 > +0.002？預期 **FOMC 旗標有、其餘無**。
- P-2 `rev24`：A ≈ null、A+ 於 fomc_window 內 > null（決議反轉）；window 外 null。
- P-3 sizing overlay 對 W1v2 的 ΔSharpe：≤ +0.10（vol-sizing 已吃掉大部分）；abstain-on-FOMC ΔSharpe +0.1～+0.3（dev，與記錄件一致），但為 regime 掛鉤（升息循環）。
- P-4 S 臂 ≤ A+（L-SSL01 推廣到非方向標籤——若反預測才是資訊）。

### STOP
P0 資料 + 旗標 PIT 審計 → P1 三臂 × 兩 label × 分層 → P2 經濟 gate → 每 Phase report 後 STOP。

## 執行結果（2026-09-07，closure.md 為準）
P0 Keep → P1 Go(A) 三 label（A+ ≤ A、S ≤ A）→ P2 GateFail（sizing / 模型棄權 ≤ null；日曆 FOMC 棄權 +0.431 過 gate = 記錄件同資料複現）。預測對照表見 [closure.md](closure.md)；報告 `reports/wg7_p{0,1,2}_*.md`。
