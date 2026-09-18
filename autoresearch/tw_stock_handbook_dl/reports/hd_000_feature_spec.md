# A 層特徵規格（features_a.py 產出；每條標來源 HB-ID 與 τ；P0-b 2026-09-18）

> 來源 = [tristate handbook_ledger](../../tw_stock_tristate/reports/handbook_ledger.md) 的 HB-ID；`W2 tw_layer1` = 使用者裁決 5 納入的 W2 家族（只讀 `tools/feature_diagnostics/tw_layer1.py`），已剔除 entry-overlap、不可成交旗標與池內常數。`hb_approx` = 條目文字需近似才能量化。

## τ = 13:00（79 欄：bins 33 / pools 2 / w2 44）

| name | source | tau | family | layer | note |
|---|---|---|---|---|---|
| vwap_dist | HB-07-10/HB-08-10 | 13:00 | 均價線 | A-bins | c_tau / session VWAP - 1 |
| above_vwap_run | HB-07-10/HB-08-10 | 13:00 | 均價線 | A-bins | trailing bins with close above session VWAP / n_bins |
| vwap_cross_n | HB-08-10 | 13:00 | 均價線 | A-bins | sign changes of (close - session VWAP) / n_bins |
| since_up_cross | HB-07-10 | 13:00 | 均價線 | A-bins | bins since last below->above cross / n_bins (1 = never) |
| maxvol_hi_dist | HB-08-09 | 13:00 | 關鍵兩條線 | A-bins | c_tau / high of the max-volume bin - 1 |
| maxvol_lo_dist | HB-08-09 | 13:00 | 關鍵兩條線 | A-bins | c_tau / low of the max-volume bin - 1 |
| maxvol_broke | HB-08-09/HB-07-23 | 13:00 | 關鍵兩條線 | A-bins | 1 if c_tau above max-volume-bin high and a later bin volume >= 0.5 x that bin |
| maxvol_pos | HB-08-09 | 13:00 | 關鍵兩條線 | A-bins | position of the max-volume bin / n_bins |
| n_newhigh | HB-08-07/HB-07-09 | 13:00 | 量價三階段 | A-bins | count of bins making a new session high / n_bins |
| newhigh_vol_ratio | HB-08-07/HB-07-22 | 13:00 | 量價三階段 | A-bins | volume of the last new-high bin / median bin volume |
| bins_since_high | HB-07-09 | 13:00 | 量價三階段 | A-bins | bins since the session high / n_bins |
| stage3 | HB-08-07 | 13:00 | 量價三階段 | A-bins | 0..3 stage score (up on volume -> pullback on shrinking volume holding the low -> new high on volume); hb_approx |
| dist_prev_hi | HB-07-23 | 13:00 | 關鍵價位 | A-bins | (c_tau - prev-day high) in ticks / 100 |
| dist_prev_lo | HB-07-23 | 13:00 | 關鍵價位 | A-bins | (c_tau - prev-day low) in ticks / 100 |
| dist_open | HB-07-23 | 13:00 | 關鍵價位 | A-bins | (c_tau - first print) in ticks / 100 |
| dist_early_hi | HB-07-23/HB-08-01 | 13:00 | 關鍵價位 | A-bins | (c_tau - 09:01-09:30 high) in ticks / 100 (NaN at tau = 09:30) |
| dist_early_lo | HB-07-23/HB-08-01 | 13:00 | 關鍵價位 | A-bins | (c_tau - 09:01-09:30 low) in ticks / 100 (NaN at tau = 09:30) |
| dist_round | HB-07-23 | 13:00 | 關鍵價位 | A-bins | (c_tau - nearest round level) in ticks / 100 |
| range_vs_amp20 | HB-08-23/HB-06-03 | 13:00 | 走勢四類 | A-bins | session range / prev close, divided by 20-day mean daily range |
| dir_eff | HB-08-23 | 13:00 | 走勢四類 | A-bins | |c_tau - open| / sum |Δclose| (directional efficiency) |
| trend_r2 | HB-08-23/HB-06-01 | 13:00 | 走勢四類 | A-bins | R² of close on bin index (signed by slope) |
| range_expansion | HB-06-03 | 13:00 | 走勢四類 | A-bins | range of last third of bins / range of first third |
| amp_tau | HB-07-11 | 13:00 | 振幅門檻 | A-bins | (session high - session low) / prev close |
| amp_tau_vs_amp30 | HB-07-11/HB-07-07 | 13:00 | 振幅門檻 | A-bins | amp_tau / 30-day mean daily range |
| ret_tau | HB-07-07 | 13:00 | 振幅門檻 | A-bins | c_tau / prev close - 1 |
| cumv_ratio20 | HB-07-21/HB-07-12 | 13:00 | 資金與熱度 | A-bins | cumulative volume at tau / median of the same over the prior 20 days |
| cumamt_ratio20 | HB-07-21/HB-07-12 | 13:00 | 資金與熱度 | A-bins | cumulative amount at tau / prior-20-day median |
| last_bin_vol_ratio | HB-07-22 | 13:00 | 資金與熱度 | A-bins | volume of the last bin / mean of earlier bins |
| empty_share | - | 13:00 | 資料品質 | A-bins | share of bins with no print (2025 前無成交分鐘未回補) |
| ind_amt_share_z | HB-07-21/HB-10-01/HB-08-06 | 13:00 | 資金與熱度 | A-bins | industry share of pool amount at tau, z vs own prior-20-day median/MAD, clipped ±10 |
| p_vs_hi | HB-02-01/HB-08-16/HB-08-18 | 13:00 | 尾盤狀態 | A-bins | c_tau / session high |
| vmid_ratio | HB-02-01/HB-08-18 | 13:00 | 尾盤狀態 | A-bins | volume 09:30-13:00 / prior-20-day median |
| lo1245_dist | HB-02-01 | 13:00 | 尾盤狀態 | A-bins | c_tau / min low of 12:45-13:00 - 1 |
| hsA_flag | HB-07-21/HB-10-01 (tristate P-A) | 1300 | 資金與熱度 | A-pools | hot_strong_A |
| hsB_flag | HB-07-12/HB-08-06 (tristate P-B) | 1300 | 資金與熱度 | A-pools | hot_strong_B |
| w2_ret1_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_ret5_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_ret20_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_ret60_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_intra_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_over_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_rs_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_amp30 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_vol20_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_vratio_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_liq20_rank | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_price_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_hi20_prox_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_dt_share_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_fin_util_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_dfin5_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_short_ratio_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_sbl_ratio_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_locked_up_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_us_prevnight | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_news_0900 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_rev_yoy | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_has_fut | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_fut_doi5_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_fut_v_ratio_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_ind_ret5_t1 | W2 tw_layer1 | t-1 | W2/t-1 家族 | A-w2 |  |
| w2_gap_0915 | W2 tw_layer1 | 09:15 | W2/盤中 | A-w2 |  |
| w2_rs_c01 | W2 tw_layer1 | 09:15 | W2/盤中 | A-w2 |  |
| w2_v_c01_ratio | W2 tw_layer1 | 09:15 | W2/盤中 | A-w2 |  |
| w2_pos_c01 | W2 tw_layer1 | 09:15 | W2/盤中 | A-w2 |  |
| w2_gain0930 | W2 tw_layer1 | 09:30 | W2/盤中 | A-w2 |  |
| w2_hsA_0930 | W2 tw_layer1 | 09:30 | W2/盤中 | A-w2 |  |
| w2_hsB_0930 | W2 tw_layer1 | 09:30 | W2/盤中 | A-w2 |  |
| w2_cumv_c02_ratio | W2 tw_layer1 | 09:30 | W2/盤中 | A-w2 |  |
| w2_ret_0915_1000 | W2 tw_layer1 | 10:00 | W2/盤中 | A-w2 |  |
| w2_cumv_c03_ratio | W2 tw_layer1 | 10:00 | W2/盤中 | A-w2 |  |
| w2_gain1300 | W2 tw_layer1 | 13:00 | W2/盤中 | A-w2 |  |
| w2_S_1300 | W2 tw_layer1 | 13:00 | W2/盤中 | A-w2 |  |
| w2_p1300_vs_svwap | W2 tw_layer1 | 13:00 | W2/盤中 | A-w2 |  |
| w2_p1300_vs_hi | W2 tw_layer1 | 13:00 | W2/盤中 | A-w2 |  |
| w2_intra_sofar_1300 | W2 tw_layer1 | 13:00 | W2/盤中 | A-w2 |  |
| w2_cumv_c09_ratio | W2 tw_layer1 | 13:00 | W2/盤中 | A-w2 |  |
| w2_hsA_1300 | W2 tw_layer1 | 13:00 | W2/盤中 | A-w2 |  |
| w2_hsB_1300 | W2 tw_layer1 | 13:00 | W2/盤中 | A-w2 |  |

## τ = 09:30（66 欄：bins 30 / pools 2 / w2 34）

與 13:00 相同定義、bins 截到 τ；差異：
- 無尾盤狀態三欄（p_vs_hi / vmid_ratio / lo1245_dist）；dist_early_hi/lo 為 NaN（τ 本身 = 早盤窗）
- W2 家族 τ-合法子集：ret1_t1, ret5_t1, ret20_t1, ret60_t1, intra_t1, over_t1, rs_t1, amp30, vol20_t1, vratio_t1, liq20_rank, price_t1, hi20_prox_t1, dt_share_t1, fin_util_t1, dfin5_t1, short_ratio_t1, sbl_ratio_t1, locked_up_t1, us_prevnight, news_0900, rev_yoy, has_fut, fut_doi5_t1, fut_v_ratio_t1, ind_ret5_t1, gap_0915, rs_c01, v_c01_ratio, pos_c01, gain0930, hsA_0930, hsB_0930, cumv_c02_ratio

## τ = 10:00（68 欄：bins 30 / pools 2 / w2 36）

與 13:00 相同定義、bins 截到 τ；差異：
- 無尾盤狀態三欄（p_vs_hi / vmid_ratio / lo1245_dist）
- W2 家族 τ-合法子集：ret1_t1, ret5_t1, ret20_t1, ret60_t1, intra_t1, over_t1, rs_t1, amp30, vol20_t1, vratio_t1, liq20_rank, price_t1, hi20_prox_t1, dt_share_t1, fin_util_t1, dfin5_t1, short_ratio_t1, sbl_ratio_t1, locked_up_t1, us_prevnight, news_0900, rev_yoy, has_fut, fut_doi5_t1, fut_v_ratio_t1, ind_ret5_t1, gap_0915, rs_c01, v_c01_ratio, pos_c01, gain0930, hsA_0930, hsB_0930, cumv_c02_ratio, ret_0915_1000, cumv_c03_ratio
