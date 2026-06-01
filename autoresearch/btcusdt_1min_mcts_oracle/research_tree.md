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
├─✗ B1a 4H-raw_pnl | 4H raw_pnl 500K probe | value_loss 爆炸 29→4.7M（raw_pnl 無界，4H×50× swing -13~+1090）；EV~0、entropy 卡 max、Trades=0；CAGR 3.7M 為退化 50× buy-hold 假象 → reward-scale bug，非乾淨測試 | GateFail → [report](reports/phase3b_4h_oracle_mi.md §6)
│     Lesson: raw_pnl 僅在 1MIN 小 bar 可用；高 TF / 高槓桿須 bounded reward
│
├─✗ B1b 4H-sortino | bounded sortino 乾淨 TF 單變因 500K | **PPO 訓練乾淨**（value_loss 21→62、EV 0.908、entropy 正常收斂）但 **policy 收斂 always-hold**（3 eval 全 Trades=0 / TotAssets 鎖 10000）；env L210 已歸零 flat reward → 非 reward-hack，是真實負 EV。4H 三優勢（MI 1.84× / FLAT 5% / 清算尾部輕）皆不足轉正 EV | GateFail → [report](reports/phase3b_4h_oracle_mi.md §6)
│     結論：always-hold/負 EV 跨 1MIN+4H 穩健 → STOP 等人工決策（1D / reward 反 always-hold / pivot 標的 / 結案）
```
