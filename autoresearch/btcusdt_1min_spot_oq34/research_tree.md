# Research Tree — btcusdt_1min_spot_oq34（OQ-34 決定性實驗）

> Status: **CLOSED — gate PASS（根因 A 確認）**（2026-06-02）。
> 目的：拆分 [mcts_oracle 結案](../btcusdt_1min_mcts_oracle/closure.md) 並存且未拆開的兩個 root cause：
>   A = observation 缺方向 edge；B = leverage-50 清算尾部 × 弱 edge = 負 EV。
> 方法：spot（leverage=1、無清算）= 降曝險曲線唯一未跑端點，唯一能讓清算尾部完全歸零者。
> 圖例：`✓` pass · `✗` NoGo · `⟳` 修正 · `◐` 邊界。

```
root（mcts_oracle 結案：A vs B 未 disambiguate；降曝險三軸 leverage↓/PR↓/cost↓ 已跑但都只「降低」非「移除」清算尾部 → spot 端點為決定性實驗）
│
└─✓ OQ-34 spot | leverage 50→1 + margin_ratio 0 + 關 funding + 空 settlement；其餘 = fix_data Trial 002 baseline（單一概念軸 perp→spot）；沿用 BTCUSDT_1min_v2.npy；3M 完成（18 eval）
   │  ├─ 前期 13 eval（步 163K–2,130K）trade-lose：CAGR −1.0 · DA h30 0.50（=隨機零趨勢）· WR 0.50–0.52 · Trades ~1900–2194 · total_assets≈$2000 破產門檻
   │  │    訓練端 rollout ep_rew +3.6→+288（sortino）但 eval CAGR 恆 −1.0 → reward/EV 完全解耦；critic 健康（EV 0.42 / value_loss 0.045）→ 失敗不在 RL 層
   │  └─◐ 後期 5 eval（步 2,294K–2,949K）always-hold collapse：~2.29M 熵衰減相變 → Trades=0 · CAGR 1.881 · total_assets $39940（5 點逐位相同）· DA 1.0 · Sortino 2.275
   │       $39940 = 純 BTC beta（閉眼 buy-hold，零訊號需求），DA1.0/Sortino 退化 artifact（L-V01）；best_model 中陷阱（存檔=0-trade buy-hold）
   │  → 重現 L-MO15 dichotomy；兩態皆不需 edge（trade-lose 無 timing / always-hold 純 beta）
   │  Gate §4 命中中間分支（trade-lose CAGR≤0 + Trades>0 + WR≈0.50）；§5 防呆：always-hold 為 beta 非 alpha；非清算（leverage=1，P_liq=0）
   │  → 決定性：移除清算（根因 B）後既無法交易獲利、唯一「獲利」是無技巧 beta → 根因 B 非 binding，根因 A（缺 edge）才是 | [report](reports/spot_001.md) · L-SPOT01
   │
   └─ 證據鏈一致：perp 42.5×（$1990 清算）→ PR=0.5 25×（DA 0.732 / CAGR 0）→ spot 0.85×（DA 0.50 / CAGR −1.0）；
        整條降曝險曲線終點一致 = 曝險不是 edge 來源。mcts_oracle oracle-MI<<0.3 + GBM +1.43pp 從監督端佐證同結論。
   │
   結論：降曝險/sizing/leverage 軸**永久封死**；唯一出路 = 新資料模態（mcts_oracle Tier 1，先過離線 oracle-MI gate ~0.1）；當前 Kronos forecast-as-feature campaign 即此方向。
```
