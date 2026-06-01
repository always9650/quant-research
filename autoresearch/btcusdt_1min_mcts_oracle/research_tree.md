# Research Tree — HTF Pivot Campaign（mcts_oracle Phase 3 路徑 B）

> Campaign: 高 TF 取樣 pivot（btcusdt）。分支 `exp/btc-htf-pivot`。
> 立項依據: reports/phase3_decision.md（reward 路徑窮盡 L-NC09 + leverage 紅線 → 改換取樣率繞根因）。
> 繼承背景: baseline.md §A 冠軍 PPO/Network；feedback=raw_pnl（V* 子專案規則）。
> 只保留因果骨架；完整詳述見 reports/。

```
root（baseline.md §A 冠軍 + 路徑 B 立項）
│  假設：1MIN×50× 結構性不可達（8 campaigns + nocost + Phase1/2 確認）；
│        高 TF 取樣 MI 4×（L-MO05-rev/07）且清算尾部較小 → 換 TF 繞兩根因
│
├─✓ G0 4H-oracle-MI | 4H oracle MI 是否介於 1MIN/1D？ | best MI 0.0249 (D60, 1.84× 1MIN)，n_train ~6600 (1D 6×)，FLAT 5% → 4H 為樣本×MI×always-hold 甜蜜點 | Keep → [report](reports/phase3b_4h_oracle_mi.md)
│
├─⏸ B1 4H-RL | 4H raw_pnl RL（繼承 §A 冠軍）能否脫離 always-hold / 負 EV？ | (STOP 等人工確認；前置 OQ-32 process2npy 4H 支援) → [report](reports/phase3b_4h_oracle_mi.md §4)
│     Kill: 500K 後仍 always-hold 或 CAGR 未脫負 → 4H 亦結構不可達 → 評估 1D / pivot 標的
```
