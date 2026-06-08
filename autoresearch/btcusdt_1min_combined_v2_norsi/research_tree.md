# Research Tree — btcusdt_1min / combined_v2_norsi

> 主題：combined_v2 **移除 RSI**（`combined_v2_use_rsi=false`）的 reward 機制研究。
> 與舊 `btcusdt_1min_combined_v2/`（RSI-ON 權重軸，已 Archived）區隔——RSI-OFF 下
> OPEN=0 使 w_open 失效、HOLD_FLAT 機制從 shadow 改為方向感知機會成本，舊 sweet-spot 不轉移。

**Root（繼承 baseline.md §A，feedback 改 combined_v2 + use_rsi=false）**：
PPO clip_range 0.10 / vf_coef 0.3 / lr 3e-4 / n_steps 16384 / batch 2048 / gae 0.95；
Transformer ff 256 / dropout 0.2；data v2 + soft clip；leverage 50（用戶鎖定）。
combined_v2 預設權重 w_open 0.6(失效)/w_hold_pos 0.3/w_hold_flat 0.1/w_close 1.0。

> ⚠️ baseline.md §結構性結論：BTC 1min 根因 A（observation 缺 edge）→ **不期待 CAGR>0**；
> 本 campaign 首 trial 為 **reward 機制 smoke**（非 sparse / OPEN=0 / CLOSE 主導 / 是否 always-hold），
> 非結構性結論（L-V04）。

├─◐ T001 | combined_v2 use_rsi=false baseline（移除 RSI；500K smoke）| reward 機制全 PASS（bucket_nonzero 0.992 非sparse / rsi=0 / OPEN=0 / 持倉 0.126 非always-hold / value_loss 5.16→1.69 不爆）；交易 best-model=L-V01 0-trade 陷阱，trading eval CAGR −1.0（結構性根因A）| Noise → [report](reports/fb_001.md)
