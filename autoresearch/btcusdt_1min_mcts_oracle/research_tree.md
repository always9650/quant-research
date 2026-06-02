# Research Tree — HTF Pivot Campaign（mcts_oracle Phase 3 路徑 B）

> **Status: CLOSED — 結構性 NoGo（2026-06-02，見 closure.md / L-MO12/13）。**
> Campaign: 高 TF 取樣 pivot（btcusdt）。合併留存於 `autoresearch_mcts_oracle`（原實驗分支 `exp/btc-htf-pivot`）。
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
│
├─✗ B2 4H-combined_v2 | 套 combined_v2 campaign T011/T014 冠軍權重（w_hold_pos 0.5/w_open 1.0/RSI band）+ long_short，反 always-hold | **打破 always-hold**（164K Trades 0.5、TotAssets 動）→ 證實 B1b always-hold 是 sortino L-V01 artifact；**但一交易就賠到近破產**（TotAssets 770、CAGR -0.5~-1.0、MaxDD 0.9）→ 反證底層**負 EV 為真**。4H 完整複製 1MIN dichotomy，-0.5 ceiling（L-D10 50× 清算）跨 TF 不變 | GateFail → [report](reports/phase3b_4h_oracle_mi.md §6)
│     結論：4H 兩失敗模式（sortino→hold / combined_v2→trade-lose）皆複製 1MIN；唯一未測且理論能解清算尾部的 lever = position sizing（leverage 紅線，position_ratio 待確認）→ STOP 等人工決策
```
