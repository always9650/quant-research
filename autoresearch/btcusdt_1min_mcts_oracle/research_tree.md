# Research Tree — mcts_oracle 子專案（BTC perp，Phase 1 → 3）

> **Status: CLOSED — 結構性 NoGo（2026-06-02，見 closure.md / L-MO14/15/16）。**
> 子專案: 離線 DP oracle 求 V* 上限 → 量化「未來訊號能否從 observation 重建」。
> 合併留存於 `autoresearch_mcts_oracle`：整合 local（`exp/btc-htf-pivot`，4H）+ origin（V4 頻域特徵 / 完整 cross-TF MI / 6H/12H/1D B1）兩條平行 Path B 研究。
> Go/NoGo gate（design.md §4.6）: oracle Sharpe ≥ 2 且 features-MI ≥ 0.3 = Go；MI < 0.1 = NoGo。
> 完整 Lesson（L-MO01–16）見 baseline.md §C-5；本檔只保留因果骨架，完整詳述見 reports/。
> 圖例：`✓` pass/keep · `✗` NoGo/GateFail · `⟳` 修正先前結論 · `◐` 邊界 / Conditional。

```
root（BTC 1MIN perp 8 campaigns NoGo → 建離線 DP oracle 求 V*，量化 observation 是否含可重建的未來訊號）
│
├─✗ Phase 1 oracle ceiling | DP 求 V*（1MIN, D∈{30,60,120,240}, raw PnL, cost 0.0007/side, lev50）
│     | oracle 自身 Sharpe 16.7–24.4（valid>test>train，無 overfit）→ 證「未來訊號存在」；
│       但 Layer1 features-MI(best_target_flat) 最高 0.0135（RSI_100）<< 0.3；三類決策 MI 同為 0.003–0.004（entry 非特別弱 → 否定 Phase 5 拆分）；
│       RSI<0.3/>0.7 規則 vs oracle agreement 36%（< 50% random = anti-signal）；cost=baseline 下 oracle last-100k tail 亦為負
│     | NoGo（root cause = observation 缺訊號，非 RL 學壞）→ 暫停 aux/shaping/BC，pivot 資料層 | [report](reports/phase1_oracle_ceiling.md) · L-MO01/02/03
│
├─ Phase 2'(a) 資料層 ablation：能否把 1MIN MI 推到 0.05+？
│  ├─✗ (a) V3 HLC3/MSRange MI | V3 cache 26 個 HLC3+MultiScaleRange features 重測 | 最高 RSI_HLC3_100 0.0131 ≤ V2 0.0135；MS_* 全 <0.003 | NoGo：任何「過去 OHLC 無狀態變換」皆觸同一 1MIN ceiling | [report](reports/phase2a_v3_features_mi.md) · L-MO02→04
│  ├─⟳ (a') cross-TF IC | 拉長 kline_freq 看同特徵 IC（5-feature 子集先得 U 形 → 全 101 features 重測推翻）| max\|IC_test\| 單調上升：1MIN 0.058 → 1H 0.075 → 6H 0.153 → 1D 0.234（4×）；alpha 家族隨 TF 轉移 | 修正 → 1MIN ceiling 是「取樣率問題」非「OHLC 變換能力問題」 | [report](reports/phase2a_multi_tf_full_features_ic.md)（推翻 [v1](reports/phase2a_multi_tf_ic.md)）· L-MO05-rev/06
│  └─◐ (a'') 1D oracle MI | 直接在 1D 重跑 oracle DP + V3 MI | 1D best MI 0.0466（Open_Position_vH100, 3.45×）；1D oracle FLAT 52%→3%（策略型態全異）；n_train 僅 1,100 | 邊界 Go → broadcast (b) 為主路徑、1day campaign 降為備選 | [report](reports/phase2a_1d_oracle_mi.md) · L-MO07
│
├─ Phase 2'(b/c) 補訊號：高 TF strong features 廣播進 1MIN obs + 試外部資料
│  ├─◐ (b)-MVP | 輕量驗證（單特徵 MI + joint GBM，不動 processors）| best single Hurst_100_6h 0.0378（2.80×）；joint V2+broadcast +1.18pp；broadcast-only > V2-only（互補非冗餘）| Conditional Go → worktree 完整整合 | [report](reports/phase2b_mvp_decision.md) · L-MO08
│  └─ (b)-full + (c) funding | v3_mtf cache 全整合（4M×117，修 V3 keep-filter bug）+ funding rate MVP（6,183 records, 5.7 年）
│        ├─✓ Phase 2'(b) PASS | V3+MTF best MI 0.0402、joint GBM +1.43pp（MTF 帶 +0.90pp 增量）→ 啟用 aux head + v3_mtf 進 RL
│        └─✗ Phase 2'(c) FAIL | funding best MI 0.0345 但與 V3+MTF 完全冗餘（Funding ⊂ V3∪MTF；+1.43pp == +1.43pp）→ funding 淘汰，真外部源留待 OI/on-chain/order-book
│     | [report](reports/phase2b_phase2c_joint_final.md) · L-MO09/10
│
├─✗ Phase 2 aux value head | V* 監督接進 MaskablePPO（loss += λ·MSE(aux_head, V*)；紅線全守：V* 不進 obs、aux/vf_loss 分離、feedback=raw_pnl；aux_valid_frac 全程 1.0）
│     | λ sweep 500K×3：Win Rate 單調升（0.45/0.51/0.55）但 PnL 在 λ=0.10 觸頂反轉（Win Rate↑ ≠ CAGR↑ 解耦，oracle V* 不編碼 lev50 清算風險）；
│       Mid 3M @ λ=0.10：983K 單點 lucky CAGR +2.3 隨即退化，~1.47M steps 後 always-hold collapse（末 10 eval Trades=0 / TotAssets 鎖 10000）
│     | NoGo：根因升級為 raw_pnl + lev50 負 EV，aux 方向監督觸及不到 strategy/leverage 層 | [report](reports/phase2_aux_head.md) · L-MO11
│
├─ Phase 3 方向決策（不啟動訓練）| reward shaping 5 軸已窮盡（L-NC09）+ potential-based V* shaping 理論排除（Ng 1999 保證不改最優策略）+ leverage 紅線 → 路徑 B 高 TF pivot 為主投，路徑 A reward 重構降為「廉價證偽」 | [report](reports/phase3_decision.md)
│
└─ Phase 3 路徑 B — 高 TF 取樣 Campaign（全 TF sweep：4H = local exp/btc-htf-pivot；6H/12H/1D = origin；繼承 baseline §A 冠軍 PPO/Network）
   │  假設：1MIN×50× 結構性不可達（8 campaigns + nocost + Phase1/2 確認）；高 TF MI 4×（L-MO05-rev/07）+ 清算尾部較小 → 換 TF 繞兩根因
   │
   ├─✗ V4 features | V4 processor（剪 HLC3/MS_Range + 新增 signed/Ehlers/Spectral/Wavelet 頻域家族）1MIN Layer-1 IC gate | 最強 ATRNormReturn_1440 \|IC\| 0.038 ≈ MS_Return_1440；Spectral 全 no_power、Wavelet/Ehlers ≤ 0.021 | NoGo：頻域無狀態變換在 1MIN 同觸 ceiling（升級 L-MO04）；但**高 TF 復活**（1D 最強 oracle 特徵 = Wavelet_D2）| [report](feature_diag/btcusdt_1min/feature_diag_report_v4.md) · L-MO12
   │
   ├─⟳ G0 / cross-TF oracle-MI gate（OQ-29）| 完整跨 TF oracle-MI 曲線決定起步 TF（local 僅測 4H 單點 0.0249 → origin oracle_mi_tf 補全曲線）| 1MIN 0.013 → 4h 0.024（1.84×）→ 6h 0.039 → 12h 0.055 → 1D 0.059，單調上升，**12h 首次過 0.05**；但 MI↑ 與樣本↓ 反向權衡（過門檻 TF 樣本不足）→ **6H 為 MI/樣本甜蜜點** | [report](reports/oracle_mi_cross_tf.md) / [4H](reports/phase3b_4h_oracle_mi.md) · L-MO13
   │
   ├─ B1 RL campaign — 4H 線（local，feedback 三式 × 500K）
   │  ├─✗ B1a 4H-raw_pnl | value_loss 爆炸 29→4.7M（raw_pnl 無界，4H×50× swing -13~+1090）；Trades=0；CAGR 3.7M 為退化 50× buy-hold 假象 → reward-scale bug | GateFail · raw_pnl 僅 1MIN 小 bar 可用，高 TF/槓桿須 bounded reward
   │  ├─✗ B1b 4H-sortino | PPO 乾淨（value_loss 21→62、EV 0.908、entropy 正常）但 policy 收斂 always-hold（3 eval 全 Trades=0 / TotAssets 鎖 10000）| GateFail · sortino L-V01 artifact?（由 B2 disambiguate）
   │  └─✗ B2 4H-combined_v2 | 套 T011/T014 冠軍權重（w_hold_pos 0.5/w_open 1.0/RSI band）+ long_short 反 always-hold | 打破 always-hold（164K Trades 0.5）但一交易賠到近破產（TotAssets 770、CAGR -0.5~-1.0、MaxDD 0.9）→ 反證底層負 EV 為真 | GateFail
   │     | [report](reports/phase3b_4h_oracle_mi.md §6) · L-MO15
   │
   └─✗ B1 RL campaign — 6H/12H/1D 線（origin，sortino × 3-seed × 500K）| 全 TF/seed/eval 點 deterministic Trades=0（always-hold）；best-model 選 0-trade hold（L-V01）；訓練期 ep reward 中位 ≈ -14（會交易但負 EV，max 隨 TF 遞減 1297→627→292）| NoGo：**證偽「高 TF 繞過清算尾部」——清算尾部 leverage 驅動非 TF 驅動**（50×→exposure 42.5×→單 bar ~2.35% 逆行即清算；BTC 各 TF 單 bar 振幅常 >2%）；MI 0.039→0.059 為特徵層真實但量級遠不足 | [report](reports/b1_higher_tf_campaign.md) · L-MO14
         結論：全 TF sweep（4H/6H/12H/1D）皆複製 1MIN always-hold↔trade-lose dichotomy；-0.5 CAGR ceiling（L-D10 50× 清算 trap）TF 不變；三軸（TF / reward L-NC09 / feature L-MO01/04/12）窮盡，唯一未動槓桿 = leverage（紅線）→ 全局 kill，子專案結案（見 closure.md；待用戶定奪：解除 leverage / 換標的 / 接受負結果）
```

**結案後補充（2026-08-03）**：reward 分佈五臂量測（(a)冠軍RL/(b)oracle/(c)aux best+final/(d)HGB重跑/(e)MSP過濾；統一 step_pnl 單利、valid D60、era-worktree 忠實推論）——分解主張證實：oracle +170.7 bps/step vs 觀測 gross +0.55（資訊差吃 99.7%）vs GBM net −40.3（成本 297.5 bps/leg 壓沉）vs RL ≈0（hold ≥ argmax 執行，學習差非瓶頸）；(d)(e) MSP 全帶無過 guard 正值 → 重開假說未觸發；aux policy 只在 MSP≈0.5 交易（τ≥0.6 殺光交易）；冠軍 3 seeds 於完整 valid 數天內破產終止 | [report](reports/reward_dist_5arm.md)

**結案後補充 v2（2026-08-04）**：reward 分佈五臂 v2——target-state 語義統一重跑（全臂統一目標倉位語義 + single_longShort 三態；a′×3 seeds/c′ aux 以冠軍 CLI 重訓 3M；三項 smoke 硬 gate 全過；flag-gated 實作預設關）——**兩層起跑線差歸零後 RL 層結論不變**：a′ s42 best = 純 FLAT 點質量（零交易全 valid），其餘 RL 臂 12–78 trades 於 1–5 天破產、mean −0.015~−0.032 bps/step（v1 同量級）；唯一過 guard 正帶（(d) keep-prev τ=0.60 +0.935）經 always-long（+1.254）+ circular-shift null（p=0.185）+ 同曝險 beta（+0.569）三重對照否決 = keep-prev fallback 的 bull-beta 假象；方向能力軸隔離：(b′-LO) −49.6% vs (b)（oracle 空方貢獻半壁）但 (d′-LO) gross ≈ (d)（觀測端空方 edge≈0）+ a′ 實際用空單仍 ≈0 → 排除「v1 輸在不能做空」；「最沒把握時交易」重現（交易 bar MSP med 0.468 vs 全體 0.638）；(c′) best eval Sharpe 6.46 → 全段 1.1 天破產（L-D09 三度重現）| [report](reports/reward_dist_5arm_v2.md) · L-RD-V2（keep-prev 型 fallback 正讀數必配 always-long+shift-null 雙對照）

**結案後補充 v3（2026-08-06）**：reward 分佈 v3——walk-forward 分割（K=4 expanding，per-fold 精確 rate 適配 DataLoader 實際切分語義，test 2022+ 凍結）+ 遲滯門檻進 eval 選模（`run.eval_hysteresis_n` flag-gated 預設關，三重 smoke：位元級回歸/逐 bar 重放一致/單元 20-20）+ 純監督 MSE 臂 WF 復測——**封口輪三問全答，結案結論不變**：①切分穩健性：v2 全部核心結論逐 fold 成立（RL 臂 −0.089~+0.046 bps ≈0），anti-transfer 非切分運氣；②選模對齊：遲滯 eval 在 F2/F3 選出中後期正 Sortino checkpoint（983K/3.93、2.79M/5.46）——選擇真實改變、全段重放終態不變（F2 best 35,664 bars 破產；eval 片段虛高四度重現）；③F3 唯一過 guard 正帶（hyst n0.60 +0.0457、112tr、shift-null p=0.000）字面觸發重開條款 → 歸因否決：輸 always-long 18×（雙對照 1/2）、非 beta（同淨曝險期望 20× 差）、2021-01 單月 = 總累積 187%（過 L-TM01 集中度紅線失敗）、env 複利同軌跡破產、跨 fold 不轉移；④監督臂：MSE 轉移性 fold 異質（F1 贏 mean-baseline、F2–F4 anti 1.5–4.5×）但方向四 fold 一致死平（gross ≈0、dir_hit 0.499–0.502、margin sweep 全平坦）→「幅度可擬合、方向不可」，SHORT 偏置為 checkpoint 噪音非 regime 印記，根因 A 三度背書 | [report](reports/reward_dist_wf_hysteresis.md) · L-RD-V3（稀疏進場 shift-null 顯著必配歸因集中度檢查，單月 ≥50% 即棄）

**後繼 campaign：oracle 容錯掃描 Stage 1（2026-08-12，spec fc3ec54）**：受限 oracle premium(Δ,h) 面掃描（決策粒度 Δ × 最短持有 h、change-point 全路徑 DP、1× bps/day、WF F1–F4 + universe，29 cells）——①premium 面無紅區（最遠角 Δ240/h10080 仍 net +167~191 bps/day；慢角落 cost share <2% → 瓶頸=方向資訊非成本，L-DH03）；②容錯旋鈕=h 非 Δ（jit5 保留 −0.45→+0.93；進場帶恆尖銳 med 2 bars → 帶寬≠容錯，L-DH02）；③可學性三代儀器：CE 統計層 AUC 被後視鏡 postdiction+極值 nowcast 結構性汙染作廢（L-DH01：oracle-derived 標籤 AUC 不可作 gate，裁決必落 P&L 執行直測）→ 經濟執行儀：Δ=1 全列崩塌複現 saga，但 **(Δ15,h15,τ0.6) 過預登記交叉條件**（4/4 folds 正、F3/F4 +81.7/+82.6 bps/day 勝 AL 3–4× 過全套 gate）且存活雙否證器（placebo 分離 ~+160、delay15 保留 85–113%）→ **交叉區非空、Stage 2 開戰登記**（caveats：正式 gate 僅 2/4 folds、F2 輸 bull-beta、證據集中 2021 regime）| [report](reports/oracle_tolerance_map.md) · [spec](PROMPT_oracle_tolerance_explore.md)

**Stage 2 — cell(15,15) DQfD G1 裁決（2026-08-13，spec 2f1d63e/94c2149，工具 847b68f）**：七項立案裁決（15MIN env 資料頻率層零修改實現 (Δ,h)、obs=B2 同管線 15min v5 cache 逐欄對等、DQfD=collect_rollouts demo forcing W16/p_start 0.02→0@1.5M、raw_pnl_trade 進場前 PV 基線結算+σ̂ 位勢 shaping c=3e-4、G1=1×/PR0.99、fold-win=net>B2∩gate∩>AL）→ G1 四 run（A1/A0×F3/F4，3M steps each，5.6hr）**fold-win 0/8 → 結案條款觸發：B2 升格 saga 部署候選**（與 R-CT01/R-DC01 並列）。記錄件 **R-S2-A1F3**：A1/F3 best（2.21M，退火尾段）全段重放 **+52.6 bps/day 過全套 econ gate**（p=0.000/conc 0.40/799tr）勝 AL 1.85×——saga RL 臂首次；但 F4 −14.9 不轉移、A1−A0 邊際 fold 分裂（F3 +32/F4 −25.5）、終態（3M）全數退化 → 增益不自持。熵全程 ≈ln3 無塌縮（L-EP01 熵崩潰=1min 頻率產物）；遲滯 τ0.6 執行器對高熵策略全退化。G2/G3/F1–F2/seed 複製依預算條款不展開 | [report](reports/stage2_dqfd_cell1515.md) · [tsv](reports/stage2_results.tsv) · L-S2-01~03

**Stage 2 Addendum（2026-08-17 追加量測）**：全 checkpoint 重放（A1/F3 18 顆 17 負、best +52.6 為孤立尖峰，兩側 −78/−47）+ 交叉 fold 12/12 無 win + 逐 bar demo 一致率 40.4% ≈ 獨立基線 39.9% + train 段 12/12 全負全破產（best train −19.8 vs valid +52.6，非古典過擬合）+ reward 退化（episode 級 ≈ −10.8 常數）+ P&L 分解（換手成本 drag 30–110 bps/day > 空邊弱 > 進場時機）→ **R-S2-A1F3 重定性 =「gate 套件對選擇偏差無防護的實證」**；L-S2-01 升級（demo forcing 無可測貢獻）、L-S2-04 新增（winner's curse 三件套：split-selection/鄰點穩定/train 段重放）| [addendum](reports/stage2_dqfd_cell1515.md) · [證據](reports/stage2_addendum/)

**Stage 2b — 退火時程 2× 消融（2026-08-17/18）**：用戶裁決單變數延伸（total_timesteps 3M→6M、anneal 1.5M→3M，其他全凍結；A1×{F3,F4} seed 42）→ **預登記預測全數成立、四判準全不成立：時程軸關閉（L-S2-05）**。72/72 週期 ckpt 全負（F3 med −56.2/F4 −49.8，連 3M 版孤立尖峰都消失）；split-selection F3 前半選 +42.3→後半 −51.8、F4 +10.5→−44.0；demo 一致率三點（退火中/尾/終態）全 ≈ 獨立基線（excess ≤+3.3pp）；best-on-valid 反前移至退火早段（0.41–0.74M）；破產時鐘後移未解除（早段 train 完整 rollout、退火後段仍提早破產）；熵 ≈ln3 複現。Stage 2 結論全保持（B2 部署候選不變）；後續=Stage 3 distill-then-finetune 或用戶裁決 | [report](reports/stage2b_anneal2x.md) · [tsv](reports/stage2b_results.tsv) · [疊圖](reports/stage2b_anneal2x_overlay.png) · L-S2-05

**Stage 3 — distill-then-finetune 糾偏結案（2026-08-18）**：Phase 1 預登記標籤自洽驗證（B2 標籤重放 ≈ 凍結行為）揪出 **Stage 1 儀器 15 天 lookahead bug**——`dh_ce_probe.build_features` 於 V5 warmup 剔除後仍以未剔除 df 的 RangeIndex 插入 close_time → 特徵表整體錯位 1440 根 15min bar；merge_asof 後 GBDT 在決策點 t 用 t+15d 未來特徵（MS_Return_1440@t+15d = (t,t+15d) 未來報酬直接變現）。修正後重測：**B2 τ0.6 四 folds 全負（F1 −96.4/F2 −27.1/F3 −55.3/F4 −23.2 vs 凍結 +8.4/+46.1/+81.7/+82.6）、全輸 AL、落 placebo 成本地板** → Stage 1.5/1.5b 全 grid 作廢、**B2 撤銷部署候選**（回到 R-CT01/R-DC01）；修正後 CE 反升（aucT 0.58–0.66/aucD 0.52–0.54 = nowcast 族統計活經濟死，兩儀器污染方向相反、開戰 gate 經 P&L 洩漏側通過）。Stage 2/2b RL 讀數乾淨（obs=cache 逐列驗證）、負結論獨立成立；「fold-win 0/8 輸 B2」重定性「監督與 RL 皆負」。蒸餾主線無 teacher 結案；基建（raw_pnl_dense Δlog(PV)/MaskablePPOWithKL π₀ 錨/threshold 0 config/s3 工具鏈，smoke 17/17）flag-gated 入庫未啟用 | [report](reports/stage3_distill_finetune.md) · [tsv](reports/stage3_results.tsv) · [驗證](reports/stage3_scripts/verify_lookahead_bug.py) · L-S3-01~03

**Stage 3 Addendum — 修正管線全 grid 重掃（2026-08-19，用戶裁決選項 (b)+15min 網格補測）**：exec P&L 直測 **econ gate 0/152**（凍結版 5 PASS 全消失；22 正 net 列全死於 AL/shift-null/集中度=h1440 牛市 beta 殘餘；最接近落選 F4 Δ240h240 τ0.6 +46.9/p0.04/conc0.5029 單 fold 孤立尖峰）；15min wall-clock 原生網格 B2 同判（valid −23~−98、train +447~+811=純 in-sample 過擬合斷崖）；CE 全 grid learn_gate 71/76 形式 PASS（h1440 aucD 0.87–0.94）=L-DH01 postdiction 結構完備版證據——統計可判別≠經濟可捕捉。**(Δ,h)×τ 監督可捕捉軸全 grid 完備性關閉**；premium map（純 DP）仍成立=premium 存在但監督不可捕捉，與根因 A 終局一致 | [addendum](reports/stage3_distill_finetune.md) · [exec](reports/dh_exec_probe_fixed.tsv) · [ce](reports/dh_ce_probe_fixed.tsv) · [15min](reports/stage3_b2_cachegrid.tsv)

**Stage 4 — 慢 cell DQfD+BC 注入 h-sweep（2026-08-19/20，用戶裁決重開注入軸：BC 解禁+慢頻帶 demo）**：修保留機制（BC loss 錨 λ 1.0→0.1@1.5M 恆值不歸零，`dqfd_bc_coef` flag-gated）+ demo 換 h∈{60,120,240}（(15,h) 受限 oracle，自洽 assert 全過）→ **P1 機制首次成立**：6 run 一致率 69–88%（vs 獨立基線 ~50%、Stage 2 forcing 40.4%≈基線），終態不回退、換倉間隔隨 h 單調（8/15/21 bars）、破產趨零、遲滯執行器復活（P3/P4 ✓）——保留機制=loss 錨非 forcing 劑量。**P2 經濟押錯側**：h60/h120 死（17/18 破產帶／單月集中尖峰），**h240/F3 seed 複製成立（≥2/3）**：s0 best +108.1 四執行器全過 gate＋帶 17/18 正 med +57＋三件套全過、s42 +87~94（hyst PASS、三件套過）、s123 +61 gate 過但鄰點孤立——saga RL 臂首次完整紀律下 seed 複製正讀數；capture ~6–7%。**但跨 fold（F4=不區分 fold 最大訓練集臂）轉移失敗**：帶 3/18 正 med −13.7、best 鄰點跨零、split 後半 +4.3（前半載荷）→ fold-win 不成立。月度歸因：F3 = 2021-01（50.4%，多空雙賺）+2021-05（崩盤空邊）= 高 |trend| 月動量捕捉；三 seed best 全落 BC 高劑量段（0.4–1.1M）、final 全劣於 best=on-policy 更新持續侵蝕 demo 行為。overfitting 雙軌（用戶加測）：+15% 資料 train/gap 軌跡重合=無好轉無延遲。**裁決：不升格部署候選（單 regime 帶）；注入軸重定性關閉=「機制有效、edge 為 regime 條件性行為先驗」**——BC 提供歸納偏置繞過而非突破 obs 天花板（根因 A 相容）；慢頻動量規則化佔位=crypto_universal TSMOM。R-CT01/R-DC01 維持 | [report](reports/stage4_hsweep_bc.md) · [tsv](reports/stage4_results.tsv) · [agreement](reports/stage4_agreement.tsv) · [split](reports/stage4_split_selection.tsv) · L-S4-01~03

**Stage 4 p3 — Δ=1（1MIN env）h∈{30,60} 加測（2026-08-20，用戶指令）**：demo maker `--delta 1` + 裁決儀 `--bar-min` 參數化（15min 預設路徑回歸逐位吻合）；forcing wall-clock 對等換算（W240/p 0.00133→初始強制佔比 ~24% 實測 ✓）；obs=1min v5 標準 139 特徵 → **P1 以更強形式複製：終態一致率 98.2–98.3%**（15min 版 76–88%；BC 錨把 policy 刻成 demo 克隆）；**P2 saga 最徹底全滅：36/36 ckpt 負且全段破產截斷**（h30 med −472/h60 −236）、best/final 全執行器負、**連 train 段重放都負值破產**（−50.8/−17.9 vs demo 同段 DP +3.28M/+2.53M bps）、訓練累計破產 124/148 次——**98% 克隆仍破產 = 「教得會」與「付得起」在 Δ=1 完全解耦**（殘差 ~2% 不一致 × 14bps/回合 × 1min 頻率）；五點劑量反應單調（d1h30 −472→d1h60 −236→15min h60 −145→h120 −16→h240 +25）=同一條成本結構曲線；熵型態改寫 L-S2-02 註：1min+BC 錨無 always-hold 塌縮（0.96→0.53 nats、全程有交易）——崩潰時鐘=「1min+無錨」組合產物。**裁決：Δ=1 注入軸 NoGo（gate 0/54），Stage 4 結論不變** | [report](reports/stage4p3_d1_hsweep.md) · [tsv](reports/stage4_d1_results.tsv) · [agreement](reports/stage4_d1_agreement.tsv) · L-S4-04

**Stage 5 — 成本倍數 demo：離線層 G0/G1（2026-08-21，spec 預註冊先行；worktree s5-costmult-demo）**：回應 L-S4-04（98% 克隆仍破產）重開 MaskablePPOWithDemo 前置離線漏斗——demo 改為容錯而設計（未來窗內付得起 n 倍來回成本才給方向，每段自帶 (n−1)×cost 犯錯預算；定位=行為先驗非監督預測，L-LR01 碰撞聲明）。36 標籤集 = {first_touch/MFE/horizon_end} × {d1W60,d1W300,d15W4,d15W20}（wall-clock 60/300min 對齊）× n{2,3,5}，additive gap-zeroed 座標、貪婪逐 bar 路徑、每段 gross ≥ B 構造 assert 288/288 全過（smoke 13/13）。**G1 裁決：36/36 過預註冊 K1+K2（判準未 bind——oracle 級 gross 使 j=1 平移不轉負；kill bar 對高毛利標籤過鬆）**；辨識力在 retention 曲線：容錯排序 **he > mfe > ft**、主導軸=段長重疊率非出場精度（**P-S5-1 兩項皆反預測**：G0 最漂亮與衰減最陡都是 ft）；ft_d15W4 家族 j=5（75min）全 fold 轉負、ft_d1W60_n2 j10 剩 4%；**容錯冠軍 he_d1W300_n*（sj10 保留 97–98%、逐 fold+train 段全正平穩）**=慢頻趨勢段先驗（與 h240/L-S4-02 TSMOM 同構）；同 wall-clock 延遲下 15min 格反較穩；漏段線性=無單段集中（過 L-RD-V3 集中度視角）。G2（MI 期望校準）/G3（PPO+BC 少數臂）優先序建議：he_d1W300_n* > he_d1W60_n{3,5}/mfe_d1W300_n3；*_d15W4 與 ft 低 n 臂建議不收（重蹈 L-S4-04 風險）| [spec](PROMPT_stage5_costmult_demo.md) · [report](reports/stage5_g0g1.md) · [tsv](reports/stage5_g0g1.tsv) · [jitter](reports/stage5_g1_jitter.tsv) · L-S5-01
