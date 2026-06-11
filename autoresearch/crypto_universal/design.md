# Design — crypto_universal（跨標的通用交易法則）

> 狀態：**立項（Phase A 離線，無 RL）**。分支 `exp/crypto-universal`。
> 立項日 2026-06-11。本 campaign 全程離線 gate（P-RL-10 / P-METHO-01），不含 RL 訓練。

---

## 1. 立項：問題重構，不是更多特徵

五次結案（mcts_oracle / v5_bigwindow / cross_asset / kronos_forecast / kronos_embed）已釘死兩面牆：

- **資訊牆（DPI）**：單標的 BTC 1min OHLCV 的方向 MI 天花板已被四族抽取器（GBDT/監督TF/RL/foundation-model embedding）同時逼近，表徵工程無路（L-KEMB-01）。
- **成本牆**：1min 的 per-trade gross edge ≪ 7bps taker；cross-sectional 真 alpha 也只在 maker ~2.5bps breakeven 零容忍下存活（L-CA03）。

本 campaign **不再升級「對 BTC 的預測」**，改三個過去全未測的軸（LLM 類比：先驗證通用基座，再特化）：

| 軸 | 內容 | 為何過去未測 |
|---|---|---|
| **(i) 頻率/成本 regime** | gross edge ~ σ·√D 隨 horizon 成長，cost 固定 → 1H/4H/1D 的 cost/edge 比縮 ~8–40× | 全部 campaign 鎖死 1min |
| **(ii) Breadth** | IR ≈ IC·√B_eff（Grinold–Kahn）：同一模型同時交易 M 標的 | 全部 campaign B=1（只交易 BTC） |
| **(iii) Universality 判準** | **zero-shot transfer**：K−1 標的訓練 → 留 1 標的測。過 = 結構性通則，非 symbol 過擬合 | 從未定義過此 gate |

文獻先驗：TSMOM / XS-momentum 是金融學最廣複製的 universal anomaly，主場正是 daily/weekly 多標的；
crypto 文獻 2021 前正、其後衰減 → **必配 per-year / median / %pos / 去 regime 四檢查**（FOMC lesson）。

## 2. Phases 與 kill-gates（便宜的先殺）

| Phase | 內容 | Gate | 失敗動作 |
|---|---|---|---|
| **A0 資料** | universe9 缺的 TRX/DOGE/SOL/AVAX OHLCV 下載（`process2npy.py`，SHIB 除外）；1min→1H/4H/1D resample 工具 | — | — |
| **A1 cost-regime scan（G1）** | 純規則 TSMOM family（lookback × {1H,4H,1D} × hold horizon），pooled 9 標的，net edge @ maker2/taker7 **decoupled exec cost**（L-CA03）+ breakeven bps 曲線 | 至少一個 (freq, lookback) 組合：net>0 且 n_pos_folds ≥ 3/4 | **campaign NoGo**（最便宜殺點，無訓練純統計） |
| **A2 zero-shot universality（G2）** | pooled GBDT（vol-scaled 標準化特徵）leave-one-symbol-out × 全標的輪換；**multi-offset shuffle-null + positive control**（in-universe 同模型當 posCtrl）沿用 `tools/kronos_embed/kronos_embed_probe.py` harness | held-out net>0 於多數標的 + transfer ratio（held-out edge / in-universe edge）≥ 0.7 | 通則不成立 → 記 Lesson 結案 |
| **A3 breadth（G3）** | 跨標的信號相關矩陣 → B_eff；等險組合 Sharpe vs 單標的 median Sharpe | B_eff > 2（crypto 高相關，此 gate 專殺「假 breadth」） | 通則成立但無組合價值 → 降級結論 |
| **A4 特化（Q4，LLM 類比後半）** | per-symbol calibration（threshold/sizing）疊在通用模型上 vs 純通用 | 特化增量 > noise | 僅報告，不設殺點 |

**STOP 協定**：G1 結果出來**強制 STOP** 交用戶判讀；其後每 gate 出報告後自治續跑（對齊 `_common.md` §1）。
**Phase B（RL）不在本 campaign**：G1–G3 全過後另立 campaign，且須先面對 L-KRONOS-11（direction collapse，feature edge 是必要非充分）。

## 3. 繼承的方法紅線

- 離線 gate 先行（P-RL-10 / P-METHO-01）；新 freq 首 campaign 仍須 `feature_diagnostics` 離線 MI 檢查。
- 高維特徵進 GBDT 必配 **multi-offset shuffle-null + positive control**（L-KEMB-02）；Δ 正號不可信（L-KEMB-03）。
- label cost 與 exec cost decouple、報 breakeven 曲線、per-fold n_pos（L-CA03）。
- 小樣本必做 per-year / median / %pos / 去牛市檢查（FOMC lesson；daily n 小尤其適用）。
- npy-first、禁並行訓練、`trade.leverage` 不動。

## 4. 資料與 split（open question，G1 後與用戶確認）

- Universe：core5 + TRX/DOGE/SOL/AVAX（=9；SHIB 歷史重疊不足排除）。1min OHLCV 全歷史已有 core5，A0 補 4。
- 樣本量：1D ~2.4–3.1k bars/標的（pooled ~20k symbol-days）、4H ×6、1H ×24 → **主力建議 4H/1H，1D 作 robustness**。
- Split：固定 dev<2022 會浪費一半 daily 樣本。**建議** rolling walk-forward 鋪滿全歷史（per-fold 報 median+IQR），最終 OOS = 最後 18 個月一次性。G1 報告後定案。

## 5. 工具規劃

`tools/universal_probe/`：
- `resample_ohlcv.py` — 1min OHLCV npy → 1H/4H/1D npy（O/H/L/C/V 正確聚合）
- `tsmom_scan.py` — G1：規則式 TSMOM 掃描 + decoupled cost + breakeven 曲線 + per-fold
- `loso_probe.py` — G2/G3：leave-one-symbol-out GBDT，重用 kronos_embed harness 的 null/posCtrl/net_edge/walk-forward

## 6. TSV schema（`universal_results.tsv`）

```
trial | project_name | phase | freq | params_changed | net_edge_bps | breakeven_bps | n_pos_folds | transfer_ratio | decision | report_link
```

reports 前綴：`uni_NNN.md`。
