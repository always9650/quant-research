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

## 狀態

- ✗ G1：序列聯合預檢 GateFail。v5+window60 仍無 1min 可交易訊號（紅燈）。
- ⏸ Phase 2（V*-shaping RL 完整訓練）：**gate 未過，暫不投入**——待使用者定奪
  （接受 root cause A 穩健 / 軟標籤 robustness / 轉 Tier 1 新資料模態）。
