# Closure — xasset_daily_attention

> **Status: CLOSED — GateFail at Phase 2（2026-09-04）**。零 RL、零 frozen 讀取（dev ≤ 2024-12-10）。
> 跨標的 attention（9 幣 + 9 可交易 macro 載體 + FRED conditioning token，日線）在 8 個預先登記標籤 × 三臂 × 三週末網格
> 全落 null；P2 正控制證明架構可解跨資產×跨時間交互（fold1 +0.375 nats），故 NoGo 歸因於**觀測無訊號**而非模型無力。

## 終態結論
| Phase | 結果 |
|---|---|
| P0 | 免費資料全落地（Binance 1d+funding、yfinance ETF、FRED；Dukascopy 此環境不可達）；PIT 審計通過；週末佔 RV 12–19%，BTC 週末→週一 SPY gap ρ 0.25 但盤中 ≈0（開盤定價） |
| P1 | A / A+ / C 於 r/cs/net/pool × h5/20：24 格點 median MI ≤ null p95、Go 條件 0 成立；A+ ≤ A；5d/drop_wkd 同判 |
| P2 | T 5/20/60、去 macro、打亂 token：零增量；encoder val CE ≈ ln3 |
| P3/P4 | 未進（design STOP 規則） |

## 冠軍 / 飽和軸
- 無冠軍。飽和軸新增：**跨標的 attention（日線配置層）**、**總經 conditioning token（日線）**、**週末網格處理**。
- cross_asset_alloc 的 tilt edge 仍是配置層唯一 standing 結果；本 campaign 未能以表徵層放大它。

## 新增 Lesson
- **L-XDA01**：跨標的 token attention + 總經 conditioning 於日線 crypto 配置層 NoGo——三臂 24 格點全 null、A+ 串接 ≤ A、C 臂 T/macro/token 三消融零增量；P2 合成交互正控制 2/3 fold 通過證明架構有力 → 死因=觀測無訊號（與 L-CAA09、L-MG01 同構，推廣到「橫向 token 集合」）。方法學：(i) MI-LB 讀出器在 regime 翻轉下必做時序切片 temperature 校準，否則校準稅（fold0 −0.74）淹沒判讀；(ii) 凍結表徵探針的序列正控制必須讓編碼器**直接訓練於合成標籤**，且 patience 需夠（5→12 才顯現 +0.375）；(iii) 刪週末列會製造不可交易的 gross Sharpe 偽像。

## Open threads
- 唯一未測前提：自監督預訓練（masked reconstruction / contrastive）再凍結探針——本輪 encoder 為 from-scratch 監督，樣本 ≤1,190 日。
- fold0（train < 400 日）在 P2 正控制亦失敗 = 日線樣本量下限約 750 日；任何日線序列模型 campaign 應以此為最小 train 窗。

## 工具 / 資料
`tools/xasset_daily/`（fetch_data / build_panel / pit_audit / weekend_quant / probe_three_arm / aggregate）；資料 `Datas/external/xasset_daily/`（gitignored，fetch_log.tsv 記錄來源與窗口）。
