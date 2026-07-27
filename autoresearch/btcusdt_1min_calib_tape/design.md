# btcusdt_1min_calib_tape — design

**狀態:FROZEN 2026-07-27。凍結後不可事後改;E3 為單一預註冊具名點單讀,
敗不回頭。**

監督 probe saga 收尾件:calib_pi0.5107 部署會計 tape 單讀(E3)。
開題唯一合法性來源 = `btcusdt_1min_tau_calib/closure.md` 誠實邊界第三條:
「clu tk10 med₄ −1.48 距 0 僅 ~1.5bps:若未來執行面證明叢集單位成本
< 8bps(如 R-L201 maker-chain 實測 2/6bps),此點的部署經濟另計——
但那是 tape 面問題」。本 campaign 即消費該 tape 讀數,全 campaign 只回答
一題:**calib_pi0.5107 在 maker-chain 部署會計下,經濟是否成立、能否打敗
R-DC01。**

**邊界聲明(嚴禁越界)**:不重開選點層(L-TC01 判定不動,τ(π̄) 逐字沿用)、
不動 π̄、不動標籤/母體(L-LR01)、不做出場優化(L-XO01)、不做組合
(L-PD01)。tape 面零選擇:無網格、無鄰點掃描(τ 空間鄰點穩健性已在
L-TC01 驗過:±0.005 med₄ +5.19/+7.26 同號)、無事後排折。

---

## 1. 凍結載體(逐字沿用,零 HGB fit)

- **具名點**:`calib_pi0.5107`,τ(π̄) = **[0.605, 0.475, 0.645, 0.645]**
  (零自由度,L-TC01 已定案,不重導 π̄/isotonic——直接以 τ literal 消費)。
- **E3 事件集**:進場叢集自
  `autoresearch/btcusdt_1min_gbdt_topq/preds/v3_C00_h60_f{0..3}.npz`
  test 面 p 流重導出,叢集頭定義逐字 `l2_exec_pilot.build_events`:
  live = (p_side ≥ τ_f) ∧ (sgn ≠ 0),p_side/sgn 逐字
  `gbdt_execdom_probe.coord_streams`;叢集頭 = pos gap > 1 之首;
  `pos + 60 < g3.DEV_END` 守衛。**不設 per-day cap(E1 式全量)**,
  全事件日 = 含 ≥1 個 E3 事件之 UTC 日全部;跨日界事件
  (utc_date(exit_ts+300s) ≠ entry 日)剔除並計數(r2 規則逐字)。
- **tape harness**:R-L201 r2 全事件日模式(`design_r2.md` 51db7ee 凍結)
  —— spot aggTrades、maker 進場限價 @ entry Close 60s definite-fill gate
  (未成交 = 無交易,排除率記錄)、maker 出場限價 @ exit Close 300s
  definite-fill → 2bps RT、未成交 fallback taker @ tape(exit 分鐘末 5s
  VWAP ∓ half-spread)→ 6bps RT;chain_med / chain_q1 / chain_mean 會計。
  **承載工具 = `tools/feature_diagnostics/l2_exec_pilot.py` 之
  `stage_metrics2`(開檔已核對),新探針以 module import + OUT_DIR 重導向
  逐字複用,不重寫任何會計數學。**
- **會計常數**:H=60、MAKER_RT=2.0、MIXED_RT=6.0、SEED2=20260727
  (E3 無抽樣,seed 僅為 harness 一致性沿用,實際不觸發)。

## 2. smoke 錨(bit-identical,失敗即停,全過才准消費 E3)

**T1(test 面叢集重導出)**:E3 事件建構後、跨日界剔除前,per-fold
叢集數 == **[2401, 7024, 117, 298]**(精確),且 Close 會計
mean(side·Δlog·1e4) − 2bps 之 `g3._f(·,2)` string ==
**["+7.48", "-1.79", "+17.40", "+5.57"]**(= tau_calib results_test.tsv
star 行 net_clu_maker2 literal;med₄ +6.53)。

**T2(tape 會計路徑)**:以凍結之 `results_events2.tsv` +
`plan_notes2.txt`(不改一字)重跑 `stage_metrics2`(輸出重導向至本
campaign scratch,r1/r2 原檔零覆寫),產出之 summary 與凍結
`results_summary_r2.tsv` **byte-identical**(含 E1+E2 全 8 行;
E2 chain_med [+15.246, +8.773, +6.189, +4.770] 在內)。

## 3. E3 消費清單(明文,僅此一項)

E3 = `calib_pi0.5107` 事件集之 maker-chain tape 會計**單讀一次**。
輸出 `results_e3.tsv`(summary)+ `results_e3_m1m4.tsv`(per-event)
+ `results_e3_manifest.tsv`(日檔清單)。無重試、無第二讀。

## 4. 預註冊判準(凍結後不可事後改)

**G1(部署經濟成立)**:
① chain_med 4/4 折 > 0 且 med₄(chain_med) > 0;
② med₄(chain_mean) > 0;
③ 4/4 折 n_ev ≥ 100(R-L201 floor;n_ev = 跨日界剔除後入 tape 事件數,
   含進場未成交者——與 r2 summary n_ev 同義)。

**G2(奪冠,需 G1 先過;= label_redesign design §7 R1-b ①② 凍結判準
逐字沿用,基準 = R-DC01 E2 r2 讀數)**:
① med₄(chain_med) > **+7.481**;
② med₄(chain_mean) > **+2.651**。

描述性雙報(不進 gate):chain_mean 4/4 折 > 0 與否(R-DC01 的唯一
med+mean 雙正性質)、chain_q1、進場排除率、per-fold n_ev 與跨日剔除數、
與 L-TC01 test 面 Close 會計讀數之差(tape 誠實度)。

**判定樹(預註冊,敗不回頭)**:
- G1 敗 → **NoGo(L-CT01)**:監督 saga 徹底終局——監督鏈五面圍死
  (L2/出場/組合/標籤/選點)+ 部署經濟單讀亦敗;R-DC01 維持唯一存活;
  前進選項唯一 = 新資料模態先過離線 oracle-MI gate(≥0.3)。
- G1 過、G2 敗 → **GREY(R-CT01 記錄件)**:calib_pi0.5107 部署經濟成立
  但打不過現任;部署首選維持 R-DC01,closure 註記容量差異
  (E3 n_clu 9,840 vs E2/R-DC01 母體)。
- G1 + G2 全過 → **R-CT01 立案**:部署首選換為 calib_pi0.5107
  (仍不加冕、不可交易宣稱)。

## 5. 誠實預告(已知風險)

1. **f1 是 chain_med 4/4 正的最大威脅**:test clu@mk2 已為 −1.79
   (MTF 死區折第七次同型);tape 會計對 f1 的 Close 面 gross 幫不上忙,
   G1① 敗的機率不低。「排除 f1」非合法操作,如實記錄。
2. **f2 容量地板**:僅 117 clusters,跨日界剔除後 n_ev 是否 ≥ 100 需實讀
   (r2 E2 f2 為 114/117 級,預期過但不保證);G1③ 敗即 NoGo,不放寬。
3. **多重性誠實記錄**:這是本 fold 幾何上第三次 tape 消費(E1=R-TH01、
   E2=R-DC01、E3=本點)。E3 為單一預註冊具名點、判準先於讀數凍結、
   無任何 tape 面選擇;多重性風險止於「同一 tape 被三個假說觸碰」,
   如實記入 closure。
4. **maker gate 的組成效應**:chain 會計剔除進場未成交事件(4–11% 級),
   殘留母體與 L-TC01 的 Close 面全量母體不同——讀數差異屬部署現實,
   不回頭修 test 面判定。

## 6. 預算與紀律

- **HGB fits:0/0**;計算預算 = 叢集重導出 + tape 會計一輪
  (+ T2 smoke 重跑一輪;缺日檔以 curl 冪等補抓,快取 `Datas/l2/aggTrades/`
  不入 git)。
- 探針 `tools/feature_diagnostics/gbdt_calibtape_probe.py` 於 worktree
  開發;sequential;commit 分層:design(FROZEN)→ code → results
  (TSV + report)→ docs(closure + research_tree + baseline #40 + memory)。
- 產出:`autoresearch/btcusdt_1min_calib_tape/{design.md, research_tree.md,
  results_e3.tsv, results_e3_m1m4.tsv, results_e3_manifest.tsv,
  reports/e3_read.md, closure.md}`。
