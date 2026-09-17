# W002 — 台股 Layer 1 特徵地圖（design §5.1；2026-09-17；候選清單，無報酬宣稱）

> 分支 `worktree/tw-featdiag-w2`。工具 `tools/feature_diagnostics/tw_layer1.py`（`ic_analyzer` / `regime_split` / `info_loss` 的台股面板移植）。自動報告與 TSV：[feature_diag/tw_stock/feature_diag_report.md](../../feature_diag/tw_stock/feature_diag_report.md)、`ic_map.tsv`（267 格）、`regime_ic.tsv`、`strong_test.tsv`（W4 輸入）、`daily_ic.pkl`。
> 全部讀數 exploratory（DEV 與 2025-01..2026-08-06 皆已花）；IC 只是候選排序，不是 edge。

## 0. 設定（凍結 §5.1 的實作對照）

| 項 | 實作 |
|---|---|
| 母體 / 池 | 1,189 檔 × 1,837 日（2019-01-02..2026-08-06）；IC 只在 `hygiene(t,s)`（234 檔/日）上算 |
| IC | 逐日橫斷面 Spearman（≥ 30 檔）→ DEV（2019-01-29..2024-12-31，4 個連續等長區塊 b1–b4）均值；IR = mean/std；t = IR·√N；BH-FDR 跨 267 格；已花面（2025-01-02..2026-08-06）另列 `spent` 不進判準 |
| MI | 日內 rank-pct 後 20-bin 直方圖 MI（DEV 格子） |
| regime | 0050（1min 軌 px_last/hi/lo）套 `compute_regime_metadata`（w ∈ {20, 60} 日、ATR 百分位 250 日、0.66）；DEV 象限日數 w=20：BullHigh 379 / BullLow 506 / BearHigh 280 / BearLow 268；w=60：411 / 570 / 163 / 289 |
| target × τ | `intra_0915`（09:15）、`intra_1000`（10:00）、`over`（13:00）、`h24`（09:15）、`h5` / `h20`（13:30；`tw_strong_move_panels` 還原日線同軌） |
| 特徵 | 54 個，每個標 τ（t−1 / 09:15 / 09:30 / 10:00 / 13:00 / 13:30）；只在 τ_feature ≤ τ_target 的格子計算 → 267 格 |
| 額外旗標（實作補記） | `entry_overlap`：特徵算在 target 進場 VWAP 的同一視窗（如 `pos_c01` = c01 最後一筆 vs `vwap_c01`）→ IC 含機械項（最後一筆 − VWAP），**不可交易**；過 strong_test 門檻者改標 `strong_test_overlap`、不進 W4 清單（7 格：`pos_c01` +0.20 / +0.18、`rs_c01`、`v_c01_ratio`、`ret_0915_1000` +0.06） |
| 不讀已處理 cache | 只讀 exec / pools / panels 原始面板與 DB 表（margin / theme / futures / flags） |

**Target sanity**（衛生池均值，DEV）：`intra_0915` **−27.5** bps（= tristate 每格均值 −27.5）、`intra_1000` −20.7、`over` **+34.1**（= 隔夜腿毛利 34.1）、`h24` +6.9（tristate +7.8，池日期範圍差）、`h5` +38.5、`h20` +164.4 → 面板與 tristate 同軌同數。

## 1. 旗標統計

| target | no_power | ok | regime_flipped | **strong_test** | strong_test_overlap |
|---|---|---|---|---|---|
| intra_0915 | 1 | 8 | 1 | **21** | 3 |
| intra_1000 | 1 | 13 | 3 | **23** | 1 |
| over | 5 | 11 | 4 | **30** | 0 |
| h24 | 5 | 11 | 5 | **10** | 3 |
| h5 | 9 | 26 | 6 | **13** | 0 |
| h20 | 7 | 19 | 18 | **10** | 0 |

strong_test 共 **107 格**（P-W2-05 預測 ≤ 15：**未命中**——逐日橫斷面 IC 在 234 檔 × 1,400 日下，0.02 是低門檻；門檻是凍結的、不改，W4 以整份清單為輸入，另附非預註冊的「\|IC\| ≥ 0.05 子集」供閱讀）。四個池條件特徵（`attention13_t1` / `attention_t1` / `in_list_t` / `disposal_t`）在衛生池內為常數 → 無 IC（池本身已條件化，L-TRI01 的 −97 bps 效應在池外）。

## 2. 主結果：**鏡像結構**——同一組 t−1 特徵在日內腿與隔夜腿的 IC 符號相反、幅度相同

| feature（τ = t−1） | intra_0915 | intra_1000 | over | h24 | h5 | h20 |
|---|---|---|---|---|---|---|
| `amp30`（30 日均振幅） | **−0.136** | −0.140 | **+0.145** | −0.029 | −0.046 | −0.051 |
| `dt_share_t1`（當沖比重） | **−0.132** | −0.126 | **+0.133** | −0.031 | −0.051 | −0.057 |
| `vol20_t1` | −0.129 | −0.133 | +0.133 | −0.030 | −0.043 | −0.040 |
| `fin_util_t1`（融資使用率） | −0.123 | −0.127 | +0.136 | −0.023 | −0.036 | −0.048 |
| `rs_t1`（昨日振幅） | −0.110 | −0.107 | +0.115 | −0.025 | −0.043 | −0.044 |
| `has_fut`（有股期 = 大市值） | **+0.091** | +0.097 | **−0.088** | +0.024 | +0.039 | +0.047 |
| `ret20_t1` / `ret60_t1` | −0.069 / −0.073 | −0.054 / −0.066 | +0.054 / +0.074 | −0.028 / −0.020 | −0.032 / −0.029 | −0.034 / −0.022 |
| `short_ratio_t1`（融券餘額/量） | −0.064 | −0.061 | +0.074 | −0.008 | −0.028 | −0.041 |
| `sbl_ratio_t1`（借券賣出/量） | +0.058 | +0.055 | −0.067 | +0.011 | +0.017 | +0.029 |
| `rev_yoy`（月營收 yoy，11 日可用） | −0.022 | −0.023 | +0.054 | +0.010 | +0.013 | +0.012 |
| `news_0900` / `us_prevnight` / `fut_doi5_t1` / `ind_ret5_t1` | −0.009 / −0.001 / −0.019 / −0.023 | ≈ 0 | +0.010 / +0.003 / +0.013 / +0.039 | ≈ 0 | ≈ 0 | ≈ 0 |

讀法：
1. **「散戶／波動」家族**（振幅、當沖比重、融資使用率、已實現波動）是日內腿最強的負向排序器（IC −0.11 ~ −0.14，四折全同號、MI 0.03–0.07、四個市場象限全部同號 −0.10 ~ −0.15），**同一組特徵在隔夜腿是等幅正向**（+0.12 ~ +0.15，象限亦全同號）。這是 tristate 名字層 ρ(日內, 隔夜) = −0.73 的逐日橫斷面版本：這群名字白天跌、晚上漲。合成到 `h24` 只剩 −0.02 ~ −0.03，到 `h5` / `h20` −0.04 ~ −0.06 且 BearHigh 象限翻正（regime_unstable）。
2. **`has_fut` 是同一件事的反面**（大市值 = 有股期 = 鏡像幅度小），與 W001 的「漂移愈負愈沒有期貨」互為印證；它不是新資訊。
3. **動能在衛生池是反向的**：`ret20_t1` / `ret60_t1` 對日內 −0.07、對隔夜 +0.05 ~ +0.07、對 `h5` / `h20` −0.02 ~ −0.03（四折同號）。P-W2-03 預測 `h20` 動能 IC ∈ [+0.01, +0.04]：**反向**。L-TSM 的 mom20 冠軍是在 aprime 池取 top-10 尾部、以 pm-VWAP 進出，與此處衛生池全橫斷面 rank IC 不是同一個問題；此處只說「橫斷面平均上，20/60 日動能在衛生池是弱反轉」。
4. **盤後公布資料**（`news_0900`、`us_prevnight`、`fut_doi5_t1`）在六個 target 上全部 no_power / ≈ 0；`rev_yoy` 只在隔夜腿 +0.054；`dfin5_t1`、`sbl_ratio` 在 ±0.03 ~ ±0.07 但**方向跟著鏡像家族走**（借券賣出高的名字 = 大市值）。P-W2-04（盤後資料在隔夜腿 IC 大於日內腿）**部分**：不是「更大」，是鏡像。
5. 兩個**不可行動**的 strong_test：`locked_1300_up → over` +0.111（13:00 鎖漲停名字隔夜續漲——但買不到，§3.4 池層已剔除、此處衛生池未剔）、`locked_am_up → over / h5 / h20` +0.075 / +0.047 / +0.029（同理）。W4 必須剔除這兩個（不是資訊、是不可成交）。

## 3. 各 target 的 strong_test 清單（W4 輸入；已剔 overlap；★ = \|IC\| ≥ 0.05 非預註冊子集；† = 不可行動旗標，W4 剔）

| target | strong_test 特徵（IC 符號） |
|---|---|
| `intra_0915`（21） | ★amp30 −、★dt_share_t1 −、★vol20_t1 −、★fin_util_t1 −、★rs_t1 −、★has_fut +、★ret60_t1 −、★ret20_t1 −、★short_ratio_t1 −、★ret5_t1 −、★sbl_ratio_t1 +、ret1_t1 −、over_t1 −、fut_v_ratio_t1 −、liq20_rank −、hi20_prox_t1 +、locked_up_t1 −、dfin5_t1 −、ind_ret5_t1 −、vratio_t1 −、rev_yoy − |
| `intra_1000`（23） | 上列 t−1 家族 + ★gap_0915 −、★gain0930 −、hsB_0930 −、cumv_c02_ratio −、v_c01_ratio −、rs_c01 −（c01 視窗早於 c03 進場，合法） |
| `over`（30） | ★amp30 +、★fin_util_t1 +、★dt_share_t1 +、★vol20_t1 +、★rs_t1 +、†★locked_1300_up +、★rs_c01 +、★has_fut −、†★locked_am_up +、★ret60_t1 +、★short_ratio_t1 +、★sbl_ratio_t1 −、★over_t1 +、★p1300_vs_hi −、★rev_yoy +、★ret20_t1 +、gap_0915 +、hi20_prox_t1 −、gain0930 +、ind_ret5_t1 +、hsB_1300 +、ret5_t1 +、hsB_0930 +、liq20_rank +、S_1300 −、pos_c01 +、dfin5_t1 +、locked_up_t1 +、ret_0915_1000 +、gain1300 + |
| `h24`（10） | ret1_t1 −、ret5_t1 −、ret20_t1 −、intra_t1 −、rs_t1 −、amp30 −、vol20_t1 −、dt_share_t1 −、fin_util_t1 −、has_fut + |
| `h5`（13） | ★dt_share_t1 −、†locked_am_up +、amp30 −、vol20_t1 −、rs_t1 −、rs_c01 −、has_fut +、fin_util_t1 −、ret20_t1 −、p1300_vs_hi +、ret60_t1 −、short_ratio_t1 −、over_t1 − |
| `h20`（10） | has_fut +、rs_c01 −、short_ratio_t1 −、p1300_vs_hi +、ret20_t1 −、sbl_ratio_t1 +、†locked_am_up +、over_t1 −、gap_0915 −、p1300_vs_svwap + |

`over` 面的 `S_1300` −0.035（handbook 狀態 S 對隔夜腿是**負**排序，T001「S 不含選擇資訊」的 IC 版本）、`p1300_vs_hi` −0.054（貼今高的名字隔夜反而較差）。

## 4. Regime

- 鏡像家族在四個 0050 象限（w=20 / 60）符號一致（intra −0.10 ~ −0.15、over +0.12 ~ +0.19），**不是 regime 現象**。
- `h5` / `h20` 面 18 / 6 格 regime_flipped、大多數 strong_test 標 regime_unstable：BearHigh 象限翻正（如 `amp30 → h5` w=60：BearHigh +0.05 vs 其他 −0.04 ~ −0.07）——日線段的排序是 regime 依賴（L-TWX、L-TSM 同型）。
- b1（2019-01..2020-07）在 h5/h20 常與 b2–b4 不同號（`ret20_t1 → h20` b1 −0.08 vs b2 −0.01），已花面 `spent` 與 DEV 同號但幅度縮小（鏡像家族 intra 面 −0.09 ~ −0.13、over 面 +0.06 ~ +0.09）。

## 5. 預註冊對照（§5.1）

| # | 預測 | 結果 |
|---|---|---|
| P-W2-01 | `dt_share_t1`、`amp30` 對 `intra_0915` strong_test 負號、IC ∈ [−0.10, −0.03] | **命中方向、幅度超出**：−0.132 / −0.136 |
| P-W2-02 | `over` 面 strong_test 數 ≥ `intra` 面 | **命中**：30 vs 21 / 23 |
| P-W2-03 | `h20` 動能 IC ∈ [+0.01, +0.04]、四折不全同號 | **反向**：ret20 −0.034（四折全負）、ret60 −0.022（regime_flipped） |
| P-W2-04 | 盤後資料在 `over` 面 IC > `intra` 面 | **部分**：鏡像（等幅反號），不是更大；純資訊類（新聞、美股、OI）兩面皆 ≈ 0 |
| P-W2-05 | strong_test ≤ 15 | **未命中**：107（門檻對橫斷面 IC 太鬆；不改判準） |

## 6. 誠實邊界

- 全部 in-sample；已花面只作符號對照。
- `over` / `h24` 跨日用 1min 軌，除權息日的機械跳空未剔除（`fac` 不含除息，見 design §9 W003 補記）；對 rank IC 影響小但存在。
- 特徵集 54 個是本輪手選（30 分檢查點 + 四組資料層 + 美股前夜 + 股期），沒有分鐘網格特徵（`tw_tristate_intraday_*` 只覆蓋抽樣格、不是全池，無法做逐日橫斷面）。
- MI 為直方圖估計、未扣偏差（N ≈ 3×10⁵ 格時偏差 ~0.0006）。
- 逐日 IC 的 t 統計量未做日間自相關校正（IR·√N 假設日間獨立）；BH-FDR 因此偏鬆——這也是 strong_test 偏多的原因之一。

## 7. 對 W4 的輸入

- 特徵集 = §3 各 target 的 strong_test 清單，**剔除** `locked_1300_up` / `locked_am_up`（不可成交）與 overlap 格；`has_fut` 保留（合法 t−1 資訊）。
- 兩條腿的先驗：日內腿的可學結構幾乎全是「波動／散戶家族的負向排序」（= 名字層 split-half ρ +0.57 的來源，tristate 結論 3 已證最佳十分位樣本外仍 −6.8 bps）；隔夜腿是同一家族的正向排序（= L-TWX01 selector AUC .68 的來源，已證 58.5 下輸 0050）。W4 要回答的是：把這些特徵餵進 LightGBM 尾部分類器，precision 能不能過 junk 臂、econ 上界能不能過零參數規則。
