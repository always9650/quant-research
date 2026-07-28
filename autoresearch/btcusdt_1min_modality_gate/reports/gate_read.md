# gate_read — 三模態 oracle-MI gate 全數字報告

> campaign btcusdt_1min_modality_gate;design FROZEN 2026-07-28;讀數同日完成。
> 主判準 ΔMI_excess(KSG joint 邊際 − circular-shift null 均值),三級 0.05/0.1/0.3。
> 全部讀數:DEV 段內(oracle valid split 2020-09-09 ~ 2022-01-01 ⊂ row<2292228);test 段零消費。

## S0 Smoke(全 PASS)

| 錨 | 讀數 | 目標 | 判定 |
|---|---|---|---|
| 1MIN RSI_100 單獨 MI | 0.01351(n=687,639) | 0.013513 ± 25% | PASS(精確重現) |
| 1D best_mi(oracle_mi_tf 原機制) | 0.05911 | 0.05911 ± 1e-3 | PASS(精確重現) |
| KSG(RSI_100)/classif 比值 | 1.04 | [0.5, 2] | PASS |
| 純噪音 8 條 ΔMI_excess | +0.00036(raw ΔMI −0.0337) | < 0.01 | PASS |

> 噪音錨同時證明:**KSG 維度偏差真實存在(8 條零資訊特徵 raw ΔMI = −0.034)**,
> circular-shift null 校正是 ΔMI 讀數成立的必要條件。

## 主表(results_gate.tsv 摘要)

| 模態 | TF | n_valid | 最強單獨 MI | joint base | ΔMI | null 均值 | **ΔMI_excess** | 判定 |
|---|---|---|---|---|---|---|---|---|
| M3 DXY | 1MIN | 687,639 | dxy_ret_1d 0.0292 | 0.0708 | −0.0009 | −0.0013 | **+0.0004** | NoGo |
| M3 DXY | 1D | 458 | — | — | — | — | — | invalid(n<1000) |
| M1 OI | 1MIN | 654,025 | toptrader_ls_ratio 0.0220 | 0.0774 | −0.0128 | −0.0172 | **+0.0045** | NoGo |
| M1 OI | 4h | 2,720 | toptrader_ls_z 0.0098 | 0.0018 | −0.0018 | +0.0008 | −0.0027 | NoGo |
| M1 OI | 6h | 1,807 | oi_pct_rank_30d 0.0239 | 0.0000 | +0.0048 | +0.0123 | −0.0075 | NoGo |
| M1 OI | 12h | 894 | — | — | — | — | — | invalid(n<1000) |
| M1 OI | 1D | 437 | — | — | — | — | — | invalid(n<1000) |
| M2 aggTrades | 1MIN | 195,780 | tcount_z 0.0048 | 0.0994 | −0.0282 | −0.0330 | **+0.0049** | NoGo |

**三模態 1MIN ΔMI_excess = +0.0004 / +0.0045 / +0.0049,全部 < 報讀線 0.05 的 1/10,
與純噪音錨(+0.0004)同量級。判定樹 → L-MG01。**

## 讀數解讀

1. **M3/M1 單獨 MI 表面值(0.029/0.022)高於 1MIN 單獨基線 0.0135 是 ffill 廣播 artifact**:
   低頻特徵(日級/5min 級)階梯化廣播到 1MIN 後,與高自相關 oracle target 的 MI 估計含
   有效樣本重複膨脹,**不可與 1MIN 原生特徵的單獨 MI 直接比較**。主判準 ΔMI_excess
   對此免疫(null 為同構階梯序列)。單獨-MI 膨脹在 funding(L-MO10)時代未被指出,
   本輪以 joint-null 機制first-principles 堵死。
2. **M1(OQ-26 答案)**:OI/toptrader/taker-LS 的資訊與 V3+MTF **不獨立**——單獨可讀但
   joint 邊際 ≈ 0(1MIN excess +0.0045)。funding 死法在 positioning 全家族重演。
   高 TF(4h/6h)joint base 塌縮至 ≈0 為小樣本(≤2.9k)×13 維 KSG 的估計限制,
   單獨 MI 亦全 <0.024;12h/1D 撞 n_valid 地板記錄不立案(比照 mcts_oracle 前例)。
3. **M2**:aggTrades 逐筆才有的維度(size 分佈 large/small CVD、強度 tcount/tsize、
   衝擊 kyle_lambda)單獨 MI 全 ≤0.0048,與 L-MO19 聚合 taker flow(≤0.0025)同量級
   ——**微結構的「逐筆增量」在 1MIN 方向預測上為零**,L-MO19 的否定從聚合面推廣到
   逐筆面。n=195,780(142 事件日,l2_exec 遺產;選擇偏差偏高波動日,對 NoGo 判定
   為保守方向——事件日訊號理應更強而非更弱)。
4. **joint base 讀數(0.069–0.099 nats)遠 < 重建線 0.3**:V3+MTF 13 條核心的聯合
   oracle-MI 天花板再次量化,與根因 A 全景一致。

## 誠實邊界

- M3 = DXY only(BTC.D 無免費歷史源);日線粒度(1h 檔與 DEV 段零重疊)。
- M2 檔案母體 = l2_exec 事件日(非均勻覆蓋);M1 覆蓋 2020-09-01 起(更早 404)。
- 高 TF joint 在 n<3000 時 KSG 估計不可靠(base 塌縮);該區間結論依單獨 MI +
  1MIN 主讀數,不單獨依 joint。
- 凍結偏離:無。特徵清單、門檻、估計器、subsample 全依 design 原文執行。
