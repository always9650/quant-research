# Research Tree — btcusdt_1min mcts_v5_bigwindow

> Campaign 假設：前次 mcts_oracle 結案的 root cause A（observation 缺訊號）是用
> **per-bar 邊際 oracle-MI** 與 **slide_window=20 + v3/v4 特徵** 得到的。本 campaign
> 重測：**v5 全特徵聯集 + 放大 slide_window + 序列聯合預檢（MI 變分下界）** 是否
> 改寫該結論。Gate 過才投 V*-potential-shaping RL（Phase 2）。

```
root: [mcts_oracle closure root cause A — per-bar marginal oracle-MI 0.0135, GBM +1.43pp]
  │   （以 per-bar / slide_window=20 / v3+MTF 量測，未測序列聯合 + 大窗口）
  │
  └─✗ G1 序列聯合預檢（Phase 1 gate, valid split）| GateFail
        假設：v5 全特徵 + window=60 序列藏有 per-bar 看不到的時序訊號
        結果：GBDT & tinyTF 全 D（30–300）MI_LB<0、acc<majority、sharpe_gross≤0、
              sig_p≈1；序列 ≤ per-bar；過擬合簽名排除 capacity 不足 → 序列/大窗口
              無增量，證偽假設、證實並延伸 root cause A（L-V5G01）
        Decision → GateFail → [report](reports/gate_001.md)
```

  └─✗ G2 Walk-forward × 多 TF 預檢（gate 002）| GateFail（診斷精緻化）
        假設：固定分割不公平 + 高 TF resample 可能浮現訊號
        結果：WF median MI_LB 從 gate001 −0.05 拉回 ≈0~+0.03（使用者「固定分割不公平」
              直覺正確）；gross Sharpe 全 fold/TF 一致正＝**微弱真 edge**；但 net Sharpe
              全 TF 深負且 **leverage-invariant** → 牆=edge≪成本(7bps)，非 leverage/非零訊號
              （L-V5G02）。15min 最不差（1 fold sig_p=0.027）
        Decision → GateFail → [report](reports/gate_002.md)
```

  └─✗ G3 信心門檻執行（gate 003, K=6）| GateFail（鎖死）
        假設：只在高把握（max-proba>τ）時交易，高信心子集 net 可轉正
        結果：τ sweep 至 0.9，net 隨 τ 趨 0 但**從不穩健 > 0**；正格子 coverage<0.5%、
              ~3 trades/fold、IQR≫median＝噪音；gross 高 τ 不飆高＝信心無法辨識高 edge bar
              → 數 bps edge 連峰值信心都扣不掉成本（L-V5G03）。Q1：K4→6 median 穩定
        Decision → GateFail → [report](reports/gate_003.md)
```

## 狀態（CAMPAIGN CLOSED — 結構性 GateFail）

- ✗ G1/G2/G3 三 gate 一致：OHLCV 衍生方向 edge 真實但 ~數 bps，**結構性 < 7bps 成本**，
  橫跨 per-bar/序列、固定/walk-forward、1min/15min/1h、D=30–300、全 τ。
- ⛔ Phase 2（V*-shaping RL）：**不投入**——RL 是 probe 上界，必撞同牆。
- → 唯一方向：Tier 1 新資料模態（order book / on-chain / cross-asset），先過離線 gate
  證明 edge > 成本再投 RL。詳見 [closure.md](closure.md)。
