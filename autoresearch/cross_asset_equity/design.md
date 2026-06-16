# cross_asset_equity — 設計（美股 × crypto 跨資產 breadth）

> 分支 `exp/cross-asset-equity`（base = autoresearch）。全離線、npy-first、複用 `tools/universal_probe`。
> 承接 [crypto_universal_expand] open thread #2「擴 universe = 抬高 1/ρ̄ 天花板」+ saga 主硬牆「OOS 顯著性受樣本長度所限」。

## 動機（接 saga）

- crypto_universal 唯一 OOS 淨正載體 = 零參數 4H TSMOM 規則，但 OOS 18mo、t≈0.27 不顯著。
- crypto_universal_expand 已證 **breadth 與 edge 正交**：擴 crypto universe 抬 B_eff 但不解 edge/顯著性。
- **美股（yfinance）解鎖三件 crypto 給不了的**：① 20+ 年日線 → 攻 OOS 顯著性；
  ② 跨資產類別 zero-shot → 驗 TSMOM 普適（Moskowitz/Ooi/Pedersen）；
  ③ 與 crypto 極低相關 → 抬 B_eff（**本 campaign 主目標，用戶核定**）。

## 用戶核定的三項決策

1. **主軸 = ML（GBDT + XGBoost 並列）找可能性**，非純規則載體。XGBoost 與 HistGradientBoosting 並列對照，
   比 transfer_ratio / null 是否一致 → 避免單模型 artifact。
2. **主目標 = breadth 去相關抬 B_eff**（G3）。
3. **universe = 固定廣集合 + 明記 caveat**（25 檔，擴廣版）。

## Universe（25 檔，Phase 0 已下載）

`AAPL MSFT NVDA ADBE ORCL CSCO INTC IBM QCOM TXN AMD AMAT MU HPQ AMZN GOOGL INTU ADI LRCX KLAC NFLX CRM AVGO META NOW`

- 20 檔自 2000 起（26.4y）；GOOGL/CRM 2004、NFLX 2002、AVGO 2009、META/NOW 2012。
- **贏家+輸家混裝控 survivorship**：相對輸家 INTC/IBM/CSCO/ORCL/HPQ vs 贏家 AAPL/NVDA/MSFT…
- **Survivorship caveat（未消除）**：此為「今日存活集合」，未含已下市/被併購標的（SUNW/NT/NOK-handset…）→
  偏誤仍在，僅以混裝緩解。point-in-time 成分需外部資料源（暫不做，記為 open thread）。

## 頻率協定（關鍵）

- 美股 yfinance 免費僅日線可靠 → **全 campaign 走日線**。
- **breadth 合併必同頻**：crypto 用既有 `Datas/universal/{SYM}_1day.npy`（9 檔，2018→2026）、
  美股日線，兩組 per-bar 策略報酬才能算 ρ̄。
- TSMOM lookback 以「交易日」表述：日線 L_bars=5/10/20/40/120/250（≈1w…1y），H_bars=1/5/20（日/週/月 reb）。
- 成本：股票日線 maker/commission+spread 口徑（Phase 4 校準），預設沿用 decoupled cost（L-CA02/03）。

## Gate 流水線（複用四工具）

| Phase | 工具 | Gate | 對應 saga |
|---|---|---|---|
| 0 資料 | `equity_fetch.py` | 25/25 下載 + QA 無 >7d 缺口 | ✅ 完成 |
| 1 G1 edge | `tsmom_scan.py`（日線口徑） | 美股各標的 net@cost>0 多數 + per-fold ≥3/4 + 四檢查（**breadth 前提：edge 須正**） | G1 |
| 2 G2 ML | `loso_probe.py` 改 **leave-one-asset-class-out** + XGB/HGB 並列 | held-out net>0 多數 + transfer_ratio ≥0.7 + 脫 ≥20-offset pooled null + posctrl | G2 |
| 3 G3 breadth【主獎】 | `g3_breadth.py`（crypto+美股 日線） | B_eff 顯著 > crypto-only；ρ̄(crypto,equity) 低；組合 Sharpe 升 | G3 |
| 4 成本+結案 | — | 股票日線真實成本下 robust；逐十年/去牛市四檢查 | OOS/closure |

## 紅線（沿用 saga lessons）

- breadth 必綁 **edge 為正**前提（TRX/API3 殷鑑：負 edge 入池拖累組合）。
- null 裁決必 **pooled + ≥20 offsets**（L-UNI-06）；ML 必配 **positive control**（L-KEMB-02）。
- cost 敏感度必 **decouple 標籤/執行成本**（L-CA02/03）。
- 四檢查（FOMC lesson）：per-year / median-per-symbol / %pos / 去牛市（剔 2020-21）。
- **GBDT 在 crypto 已證無增量**——美股翻案的唯一正當理由 = 跨資產類別 pooled 多出的 regime 自由度；
  若 ML 仍 ≤ 規則載體，記 Lesson 結案，不投 RL。
