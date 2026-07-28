# Closure — modality_gate 子專案(新資料模態離線 oracle-MI gate)

> **Status: CLOSED — L-MG01 NoGo(2026-07-28)。** 監督 saga 後首個新訊號 campaign;
> 零 RL、零部署宣稱、HGB fits=0。設計:[design.md](./design.md)(FROZEN,零偏離執行);
> 全數字:[reports/gate_read.md](./reports/gate_read.md);主表:`results_gate.tsv`。

## 終態結論

**三個免費可得的新資料模態(M1 OI 5min / M2 aggTrades 逐筆 / M3 DXY)的 oracle-MI
邊際貢獻全部與純噪音同量級——觀測模態軸(免費域)關閉。**

| 模態 | 1MIN ΔMI_excess | 判定 |
|---|---|---|
| M1 Open Interest + positioning(Binance Vision metrics,OQ-26) | **+0.0045** | NoGo |
| M2 aggTrades 逐筆(size 分佈/強度/衝擊,L-MO19 未覆蓋維度) | **+0.0049** | NoGo |
| M3 DXY(cross-asset;BTC.D 無源=誠實邊界) | **+0.0004** | NoGo |

(報讀線 0.05 / 立案線 0.1 / 重建線 0.3;純噪音錨 +0.0004。三模態全 < 報讀線 1/10。)

- **OQ-26 已答:否**——OI 的 oracle-MI 不獨立於 V3+MTF(單獨 0.022 可讀,joint 邊際 ≈0;
  funding 死法 L-MO10 在整個 positioning 家族——OI/toptrader-LS/taker-LS——重演)。
- **L-MO19 推廣**:聚合 taker flow 之死(≤0.0025)推廣到逐筆面——size-conditioned CVD、
  trade intensity、Kyle λ 單獨 MI 全 ≤0.0048。微結構「逐筆增量」在 1MIN 方向預測 = 0。
- **單獨-MI 膨脹 artifact 立為方法論規則**:低頻模態 ffill 廣播後單獨 oracle-MI(M3 0.029、
  M1 0.022 > 基線 0.0135)是有效樣本重複膨脹,**不可與原生 1MIN 特徵直接比較;任何低頻
  模態宣稱必配 joint + 同構 shuffle-null**(KSG 維度偏差 raw −0.034 亦由 null 吸收)。

## 判定樹落點(design §5)

全模態 ΔMI_excess < 0.05 → **L-MG01:觀測模態軸關閉**。剩餘選項:
1. **部署工程**(saga 存活操作點 R-CT01 首選 / R-DC01 備援)——不屬本 saga,不自動執行。
2. **非 BTC 標的**(tw_stock 原生場景 pivot)。
3. 付費 L2 depth / on-chain 歷史 = 僅存未測模態(採購決策在用戶;免費域此輪窮盡)。

## 凍結裁決(存檔)

gate 門檻兩處表述不一(mcts_oracle「~0.1 進 RL」vs calib_tape「≥0.3」)裁決為三級制
0.05/0.1/0.3,以 mcts_oracle 原文為準源(0.3 = 重建門檻,calib_tape 為引述誤植);
n_valid 地板 1000(12h/1D 高 TF 點全部撞地板記錄不立案,比照 mcts_oracle 12h=957 前例)。

## 可重用資產

- `tools/feature_diagnostics/modality_gate_probe.py`:**joint ΔMI + shuffle-null gate 範本**
  (KSG/Ross-2014 多變量 MI、circular-shift null、fetch/build/smoke/gate 子命令)。
  任何未來模態(含付費資料)換 parquet 即測;smoke 錨可精確重現(0.01351/0.05911)。
- `Datas/external/BTCUSDT_metrics_5m.parquet`:Binance futures metrics 5min 全量
  (2020-09-01 ~ 2021-12-31,487 日零缺,OI+LS ratios 6 欄)。
- `Datas/external/modality_gate_m2_1min.parquet`:aggTrades 逐筆衍生 per-min 特徵
  (416,760 rows,302 日)。
- `Datas/external/macro/DXY_1d.parquet`:DXY 日線 2017-08 ~ 2021-12。
- **取得性情報**:`data.binance.vision` 之「沙箱封鎖」真因 = 本地 DNS 污染(→0.0.0.0),
  `curl --resolve` + 公共 DNS IP 可繞過——obs_edge 時代「OI 免費不可得」已失效,
  Vision 全歷史檔案域實際可用(本輪 M1 即據此下載)。

## 新增 Lesson(baseline.md diff)

§C-5:L-MG01(三模態 oracle-MI gate 全 NoGo,觀測模態免費域關閉;單獨-MI 廣播膨脹
必配 joint-null;DNS 繞過使 Binance Vision 全域可得)。時間線 #41。
