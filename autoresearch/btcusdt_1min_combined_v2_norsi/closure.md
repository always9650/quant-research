# Closure — btcusdt_1min / combined_v2_norsi (WORK IN PROGRESS)

**Status**: 進行中（campaign 啟動 2026-06-08）
**分支**: `exp/btc1m-combined_v2_norsi`
**Code commit**: `fe838b5`（combined_v2 RSI removal）

## 目的
combined_v2 移除 RSI（`combined_v2_use_rsi=false`）的 reward 機制驗證。
**非追求 CAGR>0** — baseline.md §結構性結論已確認 BTC 1min 根因 A（observation 缺 edge）、
reward shaping 軸窮盡（L-NC09/L-MO16）。本 campaign 驗證移除 RSI 後 reward 機制是否健康，
並為「比例研究（w_hold_pos/flat/close）」建立 RSI-OFF 起點。

## 進度
- T001：use_rsi=false baseline，500K smoke → **Noise**（reports/fb_001.md）。
  reward 機制驗證**全 PASS**（非 sparse 0.992 / RSI=0 / OPEN=0 / 非 always-hold / value_loss 不爆）；
  交易 CAGR −1.0 結構性（根因 A，符合預期）。best-model 選到 L-V01 0-trade 陷阱。

## 待解（下一步候選）
- best-model metric sortino_ratio → L-V01 0-trade 陷阱；改 sharpe_ratio 或設 best_model_min_trades。
- RSI-OFF 下重做比例研究（w_hold_pos/flat/close、scale、lock_in）；但 §10：reward 軸不破 CAGR≤0 天花板。
- v3/v4 cache 同 stale，待重生。

## 結果後續修改（findings → actions）

### F1 — v2 cache stale（B 類遺留，T001 啟動時暴露）⚠️ 待修
- 現象：`--data.enable_data_process false --data.processor_version v2` 啟動即 crash：
  `_data_array width (71) != total_feature_dim (75)`（base_trading_env.py:154）。
- 根因：`Datas/BTCUSDT_1min_v2.npy`（2026-05-13）早於 B 類特徵變更（6/5–6：B1 砍 Autocorr、
  B2 砍 Hurst_100、B3 +9 one-hot Regime_Quad、B6/B7/B8）。共用 core processor 現行
  `num_columns=75`，但 cache 仍 71 → 維度不符。**與 combined_v2 reward 改動無關**（crash 在 env init，未到 reward）。
- 影響面：任何讀 v2 cache 的訓練（含後續本 campaign trials）都會 crash。
- T001 第一次暫解：改 `--data.enable_data_process true`（即時處理 → 75 維）→ **第 1 rollout 後 OOM SIGKILL**
  （ep_rew_mean −29.35 @ 16384、ep_len≈140、無 traceback/checkpoint）。根因：on-the-fly 通過處理階段後，
  **eval callback 建 eval env 又複製一份 4M×75 → 記憶體翻倍**。on-the-fly 路徑對此資料量太脆弱。
- **正解（執行中）**：`tools/process2npy.py --data.processor_version v2 --data.enable_data_process true`
  重生 `BTCUSDT_1min_v2.npy`（B 類遺留的根本修復），再以 `enable_data_process false` 從 cache 重跑短訓
  （cache 可 mmap 共享，eval env 不再翻倍記憶體）。v3/v4 cache 同理待重生（follow-up）。

## baseline 對應
（暫無採納項；結案時填）
