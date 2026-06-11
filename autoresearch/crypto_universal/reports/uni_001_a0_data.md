# uni_001 — Phase A0：universe9 資料就緒 + 1H/4H/1D resample

> 日期：2026-06-11　|　decision：**Keep**（資料就緒，無需下載）　|　工具：`tools/universal_probe/resample_ohlcv.py`

## 1. 結果一句話

universe9 的 1min OHLC 資料**全部已落地**（2026-02-04 既有下載，design.md 假設的 TRX/DOGE/SOL/AVAX 缺口不存在），resample 至 1H/4H/1D 共 27 個 cache 完成，品質佳（1H 缺口 ≤0.19%、1D 全零缺口）。

## 2. 資料盤點（與 design.md A0 的差異）

| 組 | 來源檔 | 欄位 | Volume |
|---|---|---|---|
| core5（BTC/ETH/BNB/ADA/XRP） | `Datas/{S}_1min_OHLCV.npy` | Date(Timestamp), O,H,L,C,V | ✓ |
| alts4（TRX/DOGE/SOL/AVAX） | `Datas/{S}_1min.npy`（V1 cache） | cols 0–4 = Date(epoch), O,H,L,C raw | ✗ |

**重要更正（隱患記錄）**：`tools/mcts_oracle/pooled_multisymbol_probe.py` docstring 宣稱 alt 檔 col5 = Volume **有誤**——實測 col5 ∈ [0,3]、73~77% 飽和於 3.0，是 V1 hard-clip 特徵（BB_Width_20）。該 probe（v5_bigwindow gate 006-a）當時以 `enable_data_volume=True` 把 clipped 特徵當 Volume 餵入 v5；對該 gate 結論（pooled 持平）影響方向為保守（垃圾欄不會虛增 edge），不需重開，但後續任何人重用該 loader 必須修正。

Phase A 影響：alts4 無 Volume → 為池化對稱性，**Phase A 全 universe 僅用 OHLC（close 為主）**，volume 特徵不進 G2。

## 3. Resample 輸出與 QA

工具：`tools/universal_probe/resample_ohlcv.py` → `Datas/universal/{S}_{1hour,4hour,1day}.npy`（+.txt 欄位清單）。
聚合 O=first/H=max/L=min/C=last/V=sum（core5），UTC 左閉左標，空窗直接略過。QA 全表：`Datas/universal/resample_qa.tsv`。

| 標的 | 起 → 迄 | 1D bars | 1H gap% | max gap |
|---|---|---|---|---|
| BTC | 2017-08-17 → 2025-05-02 | 2816 | 0.189 | 33h（Binance 維護） |
| ETH | 2017-08-17 → 2025-05-03 | 2817 | 0.189 | 33h |
| BNB | 2017-11-06 → 2025-05-02 | 2735 | 0.186 | 33h |
| ADA | 2018-04-17 → 2025-05-01 | 2572 | 0.143 | 10h |
| XRP | 2018-05-04 → 2025-05-05 | 2559 | 0.143 | 10h |
| TRX | 2018-06-11 → 2025-05-05 | 2521 | 0.146 | 10h |
| DOGE | 2019-07-05 → 2025-05-03 | 2130 | 0.086 | 8h |
| SOL | 2020-08-11 → 2025-05-04 | 1728 | 0.048 | 4h |
| AVAX | 2020-09-22 → 2025-05-01 | 1683 | 0.050 | 4h |

pooled 1D ≈ **21.6k symbol-days**（design 估 ~20k ✓）；4H ≈ 129k；1H ≈ 516k。

## 4. 已知限制 / open threads

- 資料迄 **2025-05 初**（下載當時的最新）：最後 13 個月（2025-05 → 2026-06）未落地。若 G1 後定案「最終 OOS = 最後 18 個月」，建議補下載增量（Binance 公開 API，`tools/external_data/binance_collector.py` 可擴充）——**G1 STOP 時交用戶決定**。
- SHIB 依 design 排除（2021-05 起，歷史重疊不足）。
- alts4 無 Volume：若未來 phase 需要，須從 Binance API 重抓（SQL `cryptocoin` 是否含 volume 未驗證）。
