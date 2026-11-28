# 研究索引（自動生成，勿手改）

> 由 `tools/research_index/build_index.py` 於 2026-11-28 從 104 份 `campaign.yaml` 生成。 座標系見 `schemas/campaign.schema.yaml`；lesson 明細見 `lessons.yaml`；代號見 `GLOSSARY.md`。

## 依 universe

### btc_15m（1）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| BTC15M-EXE-001 | confirmatory | closed | GateFail | S6 規則臂於 maker 成交模型下重放 | L-S6M-01 | — | 2026-09-15 | [s6_maker1](s6_maker1/) |

### btc_1h_macro（1）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| BTC1H-MAC-001 | exploratory | closed | GateFail | BTC 1hour × 非同質 macro 資產（股指/黃金/美元）lead-lag gross edge 早停 | L-MX01 | — | 2026-06-11 | [btcusdt_1hour_macro_xasset](btcusdt_1hour_macro_xasset/) |

### btc_1m（53）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| BTC1M-DAT-001 | confirmatory | closed | NoGo | BTC 1min 新資料模態離線 oracle-MI gate（OI/aggTrades/DXY） | L-MG01 | — | 2026-07-28 | [btcusdt_1min_modality_gate](btcusdt_1min_modality_gate/) |
| BTC1M-DAT-002 | exploratory | closed | — | BTC 1min RealTimeDataProcessor V2 特徵表徵版本研究 | — | — | 2026-05-07 | [btcusdt_1min_realtime_dataprocessor_v2](btcusdt_1min_realtime_dataprocessor_v2/) |
| BTC1M-DAT-003 | confirmatory | closed | Crash | BTC 1min RealTimeDataProcessor V2 valid-leak 修復後 clean 重訓 | L-D05, L-D06, L-D07, L-D08, L-D09, L-D10, L-D11 | — | 2026-05-10 | [btcusdt_1min_realtime_dataprocessor_v2_fix_data](btcusdt_1min_realtime_dataprocessor_v2_fix_data/) |
| BTC1M-EXE-001 | confirmatory | closed | Go | BTC 1min L2 執行面裁決（maker fill 現實性 + Close 出場會計 tape 檢驗） | R-L201 | — | 2026-07-23 | [btcusdt_1min_l2_exec](btcusdt_1min_l2_exec/) |
| BTC1M-EXE-002 | confirmatory | closed | NoGo | BTC 1min gated executor 前置 oracle 預檢（出場軸紙上死） | L-XO01 | — | 2026-07-21 | [btcusdt_1min_exit_oracle](btcusdt_1min_exit_oracle/) |
| BTC1M-EXE-003 | confirmatory | closed | NoGo | BTC 1min entry-layer 尾部管理（vol 座標進場層桿件） | L-TM01 | — | 2026-07-23 | [btcusdt_1min_tailmgmt](btcusdt_1min_tailmgmt/) |
| BTC1M-EXE-004 | confirmatory | closed | NoGo | BTC 1min 選點層零自由度校準門檻（isotonic calib_pi0.5107） | L-TC01 | — | 2026-07-27 | [btcusdt_1min_tau_calib](btcusdt_1min_tau_calib/) |
| BTC1M-EXE-005 | confirmatory | closed | Go | BTC 1min calib_pi0.5107 maker-chain 部署會計全量 tape 單讀 | R-CT01 | — | 2026-07-27 | [btcusdt_1min_calib_tape](btcusdt_1min_calib_tape/) |
| BTC1M-EXE-006 | confirmatory | closed | NoGo | BTC 1min frozen test（2022-01→2025-05）真 OOS 終局讀取 | L-FT01 | — | 2026-07-29 | [btcusdt_1min_frozen_test](btcusdt_1min_frozen_test/) |
| BTC1M-EXE-007 | confirmatory | closed | GREY | BTC 1min maker-chain taker fallback 計價時點回歸基準（HH-99 H5） | R-FB01 | — | 2026-09-30 | [btcusdt_1min_fbtime](btcusdt_1min_fbtime/) |
| BTC1M-INS-001 | confirmatory | closed | NoGo | BTC 1min spot（leverage=1，無清算）決定性實驗 OQ-34 | L-SPOT01 | — | 2026-06-03 | [btcusdt_1min_spot_oq34](btcusdt_1min_spot_oq34/) |
| BTC1M-LBL-001 | confirmatory | closed | NoGo | BTC 1min oracle / demo 標籤漏斗（Stage 1–6c：成本倍數 demo、TA demo、BC/DQfD 注入） | L-S4-01, L-S4-02, L-S4-03, L-S4-04, L-S5-01, L-S5-02, L-S5-03, L-S6-01, L-S6-02, L-S6B-01, L-S6B-02, L-S6B-03 | — | 2026-09-18 | [btcusdt_1min_mcts_oracle](btcusdt_1min_mcts_oracle/) |
| BTC1M-LBL-002 | confirmatory | closed | — | tagV2_5_1 baseline 重建：best-model 選擇偏誤與 risk_hold_decay dead code | L-V01, L-V02, L-V03, L-V04 | — | 2026-05-13 | [btcusdt_1min_tagV2_5_1_baseline](btcusdt_1min_tagV2_5_1_baseline/) |
| BTC1M-LBL-003 | confirmatory | closed | NoGo | 因果 pre-filter 對 IC/oracle-MI 的增量：全 5 TF NoGo | L-MO20 | — | 2026-06-05 | [btcusdt_1min_prefilter_ic](btcusdt_1min_prefilter_ic/) |
| BTC1M-LBL-004 | confirmatory | closed | — | prefilter 殘差的 IC 重新檢驗：強波動訊號、弱方向訊號 | — | — | 2026-06-06 | [btcusdt_1min_residual_vol_ic](btcusdt_1min_residual_vol_ic/) |
| BTC1M-LBL-005 | confirmatory | closed | NoGo | GBDT walk-forward 監督式 probe 第一輪：OHLCV 衍生特徵方向性 NoGo | — | — | 2026-07-09 | [btcusdt_1min_gbdt_wf](btcusdt_1min_gbdt_wf/) |
| BTC1M-LBL-006 | confirmatory | closed | NoGo | GBDT walk-forward pooled 軸：跨幣種池化仍 NoGo | — | — | 2026-07-10 | [crypto_1min_gbdt_wf_pool](crypto_1min_gbdt_wf_pool/) |
| BTC1M-LBL-007 | confirmatory | closed | NoGo | GBDT 3-class 標籤軸：統計層有真增益、經濟 gate 仍全滅 | — | — | 2026-07-14 | [btcusdt_1min_gbdt_3class](btcusdt_1min_gbdt_3class/) |
| BTC1M-LBL-008 | confirmatory | closed | NoGo | GBDT 3-class × v5 表徵：K1 高維假象 kill criterion 觸發 | L-3C03, L-3C04 | — | 2026-07-15 | [btcusdt_1min_gbdt_3class_v5](btcusdt_1min_gbdt_3class_v5/) |
| BTC1M-LBL-009 | confirmatory | closed | NoGo | GBDT 3-class balanced weighting × v5：交互假說被否證 | L-3C05 | — | 2026-07-16 | [btcusdt_1min_gbdt_3class_w1v5](btcusdt_1min_gbdt_3class_w1v5/) |
| BTC1M-LBL-010 | confirmatory | closed | NoGo | GBDT 動作型標籤軸：出場資訊為進場資訊重推導 | L-AL01, L-AL02 | — | 2026-07-16 | [btcusdt_1min_gbdt_actionlabel](btcusdt_1min_gbdt_actionlabel/) |
| BTC1M-LBL-011 | confirmatory | closed | NoGo | GBDT 出場時機（TTE）標籤軸：統計活、經濟死 | L-TT01, L-TT02 | — | 2026-07-16 | [btcusdt_1min_gbdt_tte](btcusdt_1min_gbdt_tte/) |
| BTC1M-LBL-012 | confirmatory | closed | NoGo | GBDT TTE 回歸精修：凍結判定樹字面判定不推翻 | L-TT03 | — | 2026-07-17 | [btcusdt_1min_gbdt_tte_reg](btcusdt_1min_gbdt_tte_reg/) |
| BTC1M-LBL-013 | confirmatory | closed | NoGo | HGB 超參數軸（容量/正則/boosting）保險絲：不是 artifact 來源 | L-HP01 | — | 2026-07-18 | [btcusdt_1min_gbdt_hgbparam](btcusdt_1min_gbdt_hgbparam/) |
| BTC1M-LBL-014 | confirmatory | closed | NoGo | HGB 超參數 × v5 表徵交互軸：第三例 null | L-HP02 | — | 2026-07-18 | [btcusdt_1min_gbdt_hgbparam_v5](btcusdt_1min_gbdt_hgbparam_v5/) |
| BTC1M-LBL-015 | confirmatory | closed | NoGo | GBDT top-q 經濟選擇軸：GT-T 選擇軸 null、GT-E 執行域立案待議 | L-TQ01, R-TQ01 | — | 2026-07-20 | [btcusdt_1min_gbdt_topq](btcusdt_1min_gbdt_topq/) |
| BTC1M-LBL-016 | confirmatory | closed | — | GBDT 執行域（execution bracket）：選點軸關閉、執行未決 | L-XD01, R-XD01 | — | 2026-07-21 | [btcusdt_1min_gbdt_execdom](btcusdt_1min_gbdt_execdom/) |
| BTC1M-LBL-017 | confirmatory | closed | — | GBDT τ 持出段選點：saga 首次部署誠實選點 gate 通過 | R-TH01 | — | 2026-07-21 | [btcusdt_1min_gbdt_tau_heldout](btcusdt_1min_gbdt_tau_heldout/) |
| BTC1M-LBL-018 | confirmatory | closed | — | 極值事件進場軸：逃逸假說部分成立、nowcast 半死 | L-XT01, R-XT01, R-DC01 | — | 2026-07-23 | [btcusdt_1min_gbdt_extremum](btcusdt_1min_gbdt_extremum/) |
| BTC1M-LBL-019 | confirmatory | closed | NoGo | 標籤層進場母體重設計：v3-94/HGB 觀測下不可轉移 | L-LR01 | — | 2026-07-27 | [btcusdt_1min_label_redesign](btcusdt_1min_label_redesign/) |
| BTC1M-LBL-020 | confirmatory | closed | — | Class-imbalance IC/MI 方法學 probe：偏差機制真實但 v3-94 域內免疫 | L-IMB01 | — | 2026-07-29 | [btcusdt_1min_imbalance_icmi](btcusdt_1min_imbalance_icmi/) |
| BTC1M-LBL-021 | exploratory | closed | Noise | 潔淨度（κ）標籤層診斷（Step 1）— 量測 well_cap1 未量測的指名 | L-LH1-01 | — | 2026-09-10 | [label_hygiene1](label_hygiene1/) |
| BTC1M-LBL-022 | exploratory | closed | Noise | 22 臂密度–經濟重估（Track L）＋ 時鐘檢定功效稽核（Track C） | L-AU1-01 | — | 2026-09-10 | [audit1](audit1/) |
| BTC1M-MAC-001 | confirmatory | closed | GateFail | BTC 1min FOMC × macro 方向/波動/blackout overlay 三 gate | L-FOMC01, L-FOMC02, L-FOMC03 | — | 2026-06-10 | [btcusdt_1min_fomc_macro](btcusdt_1min_fomc_macro/) |
| BTC1M-PPO-001 | exploratory | closed | — | BTC 1min PPO 超參數掃描（已被 Network3 取代） | — | — | 2026-04-19 | [btcusdt_1min_PPO](btcusdt_1min_PPO/) |
| BTC1M-PPO-002 | exploratory | closed | — | BTC 1min PPO Network 架構掃描（combined regime 已失效） | — | — | 2026-04-23 | [btcusdt_1min_PPO_Network](btcusdt_1min_PPO_Network/) |
| BTC1M-PPO-003 | exploratory | closed | — | BTC 1min PPO Network2（Aborted，未列入 baseline 時間線） | — | — | — | [btcusdt_1min_PPO_Network2](btcusdt_1min_PPO_Network2/) |
| BTC1M-PPO-004 | exploratory | closed | — | BTC 1min PPO/Network3：V1 線最新權威（PPO/Network 冠軍來源） | — | — | 2026-05-04 | [btcusdt_1min_PPO_Network3](btcusdt_1min_PPO_Network3/) |
| BTC1M-PPO-005 | confirmatory | closed | NoGo | BTC 1min PPO action-advantage readiness Phase 0（H-D/H-S 雙敗） | L-AA01 | — | 2026-07-30 | [btcusdt_1min_ppo_actionadv](btcusdt_1min_ppo_actionadv/) |
| BTC1M-PPO-006 | confirmatory | closed | NoGo | BTC 1min bankruptcy_penalty / ent_coef 軸清帳（entropy 崩潰時鐘診斷） | L-EP01 | — | 2026-07-09 | [btcusdt_1min_entpen](btcusdt_1min_entpen/) |
| BTC1M-PTF-001 | confirmatory | closed | GREY | BTC 1min 組合層跨叢集分散量測（R-TH01/R-XT01/R-DC01 三載體） | L-PD01 | — | 2026-07-24 | [btcusdt_1min_portfolio_div](btcusdt_1min_portfolio_div/) |
| BTC1M-REG-001 | exploratory | closed | GateFail | 美國時段方向漂移 + Coinbase premium 檢定 | L-SD1-01 | — | 2026-09-14 | [session_drift1](session_drift1/) |
| BTC1M-REP-001 | confirmatory | closed | NoGo | BTC 1min observation 方向 edge 追查（頻域再表徵 / 版本×TF / 免費外部模態） | L-MO17, L-MO18, L-MO19 | — | 2026-06-03 | [btcusdt_1min_obs_edge](btcusdt_1min_obs_edge/) |
| BTC1M-REP-002 | confirmatory | closed | NoGo | BTC 1min v5 全特徵 + 大窗口序列模型方向 edge 六道 gate（001-006c） | L-V5G01 | — | 2026-06-09 | [btcusdt_1min_mcts_v5_bigwindow](btcusdt_1min_mcts_v5_bigwindow/) |
| BTC1M-REP-003 | confirmatory | closed | NoGo | BTC 1min Kronos hidden-state-as-embedding 增量 MI gate（路徑 B） | L-KEMB-01, L-KEMB-02, L-KEMB-03 | — | 2026-06-11 | [btcusdt_1min_kronos_embed](btcusdt_1min_kronos_embed/) |
| BTC1M-REP-004 | confirmatory | closed | GateFail | BTC 1min Kronos forecast-as-feature（路徑 A）IC/MI gate + Phase B RL probe | L-KR01 | — | 2026-06-03 | [btcusdt_1min_kronos_forecast](btcusdt_1min_kronos_forecast/) |
| BTC1M-REP-005 | confirmatory | closed | GateFail | 6b BC 教材重測：raw vs v5 表徵可分性 × 隨機起點克隆率 | L-WBR1-01 | — | 2026-09-21 | [well_bcretest1](well_bcretest1/) |
| BTC1M-REP-006 | confirmatory | closed | NoGo | BTC 1min 跨標的橫斷面特徵：真 idiosyncratic alpha 但經濟上 sub-economic | L-CA01, L-CA02, L-CA03 | — | 2026-06-10 | [btcusdt_1min_cross_asset](btcusdt_1min_cross_asset/) |
| BTC1M-RWD-001 | exploratory | closed | Crash | BTC 1min P0 observation fix + V2 leverage 10 vs 50 對照診斷 | L-D12 | — | 2026-05-14 | [btcusdt_1min_p0v2](btcusdt_1min_p0v2/) |
| BTC1M-RWD-002 | confirmatory | closed | NoGo | BTC 1min trading_cost=0 + 5 種 reward shaping 軸掃描 | L-NC09 | — | 2026-05-28 | [btcusdt_1min_nocost](btcusdt_1min_nocost/) |
| BTC1M-RWD-003 | exploratory | closed | — | BTC 1min combined_v2 CombinedFeedback reward 機制驗證 | — | — | 2026-05-29 | [btcusdt_1min_combined_v2](btcusdt_1min_combined_v2/) |
| BTC1M-RWD-004 | exploratory | active | — | BTC 1min combined_v2 移除 RSI（use_rsi=false）reward 機制驗證 | — | — | — | [btcusdt_1min_combined_v2_norsi](btcusdt_1min_combined_v2_norsi/) |
| BTC1M-RWD-005 | confirmatory | closed | NoGo | BTC 1min long-short reward shaping 全軸掃描（L01-L18） | L14, L09, L17, L18, L01, L16, A1 | — | 2026-05-20 | [btcusdt_1min_longShort](btcusdt_1min_longShort/) |

### btc_4h_u9（25）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| BTC4H-DAT-001 | confirmatory | closed | NoGo | 真 PIT universe 軸：倖存者成分下修、廣度＝容量非 Sharpe | L-WG6-01 | — | 2026-09-04 | [well_gen6](well_gen6/) |
| BTC4H-DAT-002 | confirmatory | closed | GateFail | 免費價格外 observation 模態（DVOL／COT／穩定幣／鏈上／簿深）× W1 段級 label | L-WG12-01 | — | 2026-09-08 | [well_gen12](well_gen12/) |
| BTC4H-EXE-001 | confirmatory | closed | GateFail | 時段執行 × 密度洞井：六相位成本、簿深振幅、極值時刻 | L-WS1-01 | — | 2026-09-09 | [well_session1](well_session1/) |
| BTC4H-EXE-002 | confirmatory | closed | GateFail | W1 之上段內固定規則衛星（PB／BO 加減碼）× kline_freq | L-WSAT1-01 | — | 2026-09-14 | [well_sat1](well_sat1/) |
| BTC4H-EXE-003 | confirmatory | closed | GateFail | 168h 趨勢方向已知下的段內順勢規則 × 冷／熱時段 | L-WTS1-01 | — | 2026-09-17 | [well_trendsess1](well_trendsess1/) |
| BTC4H-HOR-001 | forward | closed | GateFail | 多 horizon 符號投票取代 agree720 | L-WG11-01 | — | 2026-09-07 | [well_gen11](well_gen11/) |
| BTC4H-LBL-001 | confirmatory | closed | Refine | 北極星新井生成第一輪：ms-agree／meta-abstain／lead-lag 三格 3/3 過 gate | — | — | 2026-08-31 | [well_gen1](well_gen1/) |
| BTC4H-LBL-002 | confirmatory | closed | Go | 北極星新井生成升格輪：W1v2 dev 配方 ＋ R2 conviction lead-lag 記錄件 | — | — | 2026-08-31 | [well_gen2](well_gen2/) |
| BTC4H-LBL-003 | confirmatory | closed | Refine | 新 label／新目標框架象限：meta-label→W2、crypto9 CS rank MOM、事件條件化 label | — | — | 2026-08-31 | [well_gen4](well_gen4/) |
| BTC4H-LBL-004 | confirmatory | closed | NoGo | B MOM 升格輪：獨立性 FAIL、併入 W1 家族附錄 | — | — | 2026-08-31 | [well_gen5](well_gen5/) |
| BTC4H-LBL-005 | forward | closed | GateFail | vol 狀態 label × W1 sizing／棄權：FOMC 日曆棄權為唯一過 gate | L-WG7-01 | — | 2026-09-07 | [well_gen7](well_gen7/) |
| BTC4H-LBL-006 | forward | closed | GateFail | 棄權 meta-label 一般化：y_net／y_mag × K0/K1/K2 | L-WG8-01 | — | 2026-09-07 | [well_gen8](well_gen8/) |
| BTC4H-LBL-007 | confirmatory | closed | GateFail | first-passage／MAE 路徑 label × W1 段級棄權與 sizing | L-WG9-01 | — | 2026-09-07 | [well_gen9](well_gen9/) |
| BTC4H-LBL-008 | confirmatory | closed | GateFail | 波段物件標籤 × 對稱 bracket 載體 × 波段狀態消融 | L-WSW1-01 | — | 2026-09-15 | [well_swing1](well_swing1/) |
| BTC4H-LBL-009 | confirmatory | closed | GateFail | 短視界 vol 前線 × 短 vol 反向 bracket 載體 | L-WV1-01 | — | 2026-09-16 | [well_vol1](well_vol1/) |
| BTC4H-LBL-010 | forward | closed | Keep | 跨幣種 TSMOM 4H 通用訊號（saga 首個 OOS 淨正載體，Phase A） | L-UNI-01, L-UNI-02, L-UNI-03, L-UNI-04, L-UNI-05, L-UNI-06 | — | 2026-06-11 | [crypto_universal](crypto_universal/) |
| BTC4H-LBL-011 | forward | closed | NoGo | 規則庫高 TF replay：趨勢/突破/反轉 × 4h/1D/1W × U9 | L-RL1-01, L-RL1-02, L-RL1-03, L-RL1-04, L-RL1-05, L-RL1-06, L-RL1-07 | — | 2026-09-15 | [rulelib_htf1](rulelib_htf1/) |
| BTC4H-MAC-001 | forward | closed | Refine | Funding carry／基差井：方向不可行、現貨對沖收益候選 | L-CR1-01 | — | 2026-09-14 | [well_carry1](well_carry1/) |
| BTC4H-MAC-002 | confirmatory | closed | GateFail | funding carry 橫斷面：per-symbol 絕對門檻 → U9 排序 top-k | L-CR2-01 | — | 2026-10-04 | [well_carry2](well_carry2/) |
| BTC4H-MIC-001 | confirmatory | closed | NoGo | 兩時鐘井：1-min 相位 × 事件可辨識 × 事件驅動時鐘 | L-WC1-01 | — | 2026-09-08 | [well_clock1](well_clock1/) |
| BTC4H-PTF-001 | confirmatory | closed | GateFail | W1×U9 容量座標收口 ＋ 密度洞補格（Track R/I/S） | L-WC1X-01 | — | 2026-09-09 | [well_cap1](well_cap1/) |
| BTC4H-REG-001 | forward | closed | Refine | well frozen 監測讀取：W1v2 換裝、R2 觀察清單、CS 附錄腿否決 | L-WF1-01, L-WF1-02, L-WF1-03, L-WF1-04, L-WF1-05 | — | 2026-09-01 | [well_frozen1](well_frozen1/) |
| BTC4H-REP-001 | confirmatory | closed | NoGo | 北極星新井生成真獨立輪：美股軸移植／sizing-forecast／path-signature 全滅 | L-WG3-01, L-WG3-02, L-WG3-03 | — | 2026-08-31 | [well_gen3](well_gen3/) |
| BTC4H-REP-002 | confirmatory | closed | GateFail | path/log-signature 編碼 × 4h 橫斷面／lead-lag 關係型標籤 | L-WG10-01 | — | 2026-09-07 | [well_gen10](well_gen10/) |
| BTC4H-REP-003 | exploratory | closed | GateFail | W1 段級 meta-label × 1-min 殘差特徵 gate | L-W1R1-01 | — | 2026-09-15 | [w1_resid1](w1_resid1/) |

### cross_well_meta（1）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| XASSET-PTF-003 | confirmatory | closed | Converge | 三口井獨立性與疊加（meta-campaign，跨井 meta 層，無自身 RL config） | L-ES-01, L-ES-02, L-ES-03 | — | 2026-08-31 | [edge_stack](edge_stack/) |

### fx_1h（2）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| FX1H-EVT-001 | exploratory | closed | — | 外匯時區換班修正與選舉出口民調後順勢訊號（exploratory；EUR/GBP 東京開盤建議已由 FX1H-EVT-002 取代為「不建議」） | — | 交易端 | 2026-10-29 | [fx_handoff_exitpoll](fx_handoff_exitpoll/) |
| FX1H-EVT-002 | confirmatory | closed | NoGo | 東京開盤第一小時反轉（EUR／GBP）2015–2023 樣本外（confirmatory） | L-FX1H-01 | 交易端 | 2026-11-05 | [fx_tokyo_open_oos](fx_tokyo_open_oos/) |

### tw_daily（13）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| TWD-DAT-001 | confirmatory | closed | NoGo | 台股日頻「榜單池」資料源作為選股條件的邊際資訊量檢定 | L-BP01, L-BP02, L-BP03, L-BP04, L-BP05, L-BP06 | — | 2026-09-10 | [tw_stock_board_pool](tw_stock_board_pool/) |
| TWD-DAT-002 | confirmatory | closed | GREY | 池層曝險校準：bug (a) 的還原價衛生篩把 31 條台股 lesson 的 aprime 池動了多少 | L-DAT01, L-DAT02, L-DAT03, L-DAT04, L-DAT05 | — | 2026-10-02 | [tw_pool_exposure_calib](tw_pool_exposure_calib/) |
| TWD-DAT-003 | exploratory | active | — | HH-775 E 組池修正位移量測（E1／E3／E5a／E5b）＋ TWD-LBL-005 P2 hit@1 重測 | — | — | — | [hh775_pool_fix_displacement](hh775_pool_fix_displacement/) |
| TWD-DAT-004 | exploratory | closed | — | E1（xsec N100k5 rank）多種子重測：refit 雜訊底＋修正池 vs 舊池 | — | — | 2026-10-14 | [hh830_e1_seed_noise](hh830_e1_seed_noise/) |
| TWD-DAT-005 | exploratory | closed | — | C-2：31（+1）條台股 lesson 池修正（lock＋turnover）位移分流 | — | — | 2026-10-14 | [tw_pool_fix_triage](tw_pool_fix_triage/) |
| TWD-DAT-006 | confirmatory | closed | Noise | L-TSM06 形狀子句「mom60 近單調階梯」的可解析度重測（修正池 3/4→2/4） | — | — | 2026-10-18 | [tw_shape_resolvability](tw_shape_resolvability/) |
| TWD-DAT-007 | confirmatory | closed | 成立：只是量級翻（§7.3 照字面） | L-TWX02 修正池重發表與位移分解（rank#1 net −2.28→−15.60，號誌更強） | — | — | 2026-10-18 | [tw_twx02_rank1_shift](tw_twx02_rank1_shift/) |
| TWD-LBL-001 | forward | closed | Noise | 台股 handbook 條件 × 深度學習：隔夜腿先、當沖腿後 | L-HD01 | — | 2026-09-21 | [tw_stock_handbook_dl](tw_stock_handbook_dl/) |
| TWD-LBL-002 | forward | closed | NoGo | 台股日頻橫斷面「明日相對表現」selector 三段成本/曝險/regime 檢定 | L-TWX01, L-TWX02, L-TWX03, L-TWX04, L-TWX05, L-TWX06, L-TWX07, L-TWX08, L-TWX09, L-TWX10 | — | 2026-09-07 | [tw_stock_xsec_daily](tw_stock_xsec_daily/) |
| TWD-LBL-003 | forward | closed | Converge | 台股日頻「強勢延續」標籤：尾部隸屬 vs 幅度預測三段檢定 | L-TSM01, L-TSM02, L-TSM03, L-TSM04, L-TSM05, L-TSM06, L-TSM07, L-TSM08, L-TSM09, L-TSM10, L-TSM11, L-TSM12, L-TSM13, L-TSM14, L-TSM15, L-TSM16 | — | 2026-09-09 | [tw_stock_strong_move](tw_stock_strong_move/) |
| TWD-LBL-004 | forward | closed | NoGo | 台股日頻三態（多／空／觀望）標籤：出場紀律與日層擇日再檢定 | L-TRI01, L-TRI02, L-TRI03, L-TRI04, L-TRI05, L-TRI06, L-TRI07, L-TRI08, L-TRI09 | — | 2026-09-17 | [tw_stock_tristate](tw_stock_tristate/) |
| TWD-LBL-005 | confirmatory | closed | Converge | 13:00 漲幅榜分母的價軌位移量測：L-TWX06 是被儀器污染的 NoGo 還是乾淨的 NoGo | L-GTK01, L-GTK02, L-GTK03, L-GTK04 | — | 2026-10-02 | [tw_xsec_gainer_track](tw_xsec_gainer_track/) |
| TWD-PTF-001 | confirmatory | closed | Converge | 橫斷面 breadth 當 sizing 分母：弱市加碼、強市減碼（L-TSM05 失敗符號的反向） | L-BSZ01, L-BSZ02 | — | 2026-10-01 | [tw_breadth_sizing](tw_breadth_sizing/) |

### tw_intraday（3）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| TWI-EXE-001 | forward | closed | NoGo | 台股當沖 operator：執行層規則（鎖尾、breakdown 確認、價位分箱）三段檢定 | L-OP01, L-OP02, L-OP03, L-OP04, L-OP05, L-OP06, L-OP07, L-OP08 | — | 2026-09-11 | [tw_stock_daytrading_operator](tw_stock_daytrading_operator/) |
| TWI-MIC-001 | forward | closed | NoGo | 台股微結構：個股期貨載體與橫斷面 IC 鏡像結構、一日腿監督式上界 | L-MIC01, L-MIC02, L-MIC03 | — | 2026-09-17 | [tw_stock_microstructure](tw_stock_microstructure/) |
| TWI-REG-001 | exploratory | closed | NoGo | 台股當沖兩段時間閘門（10:00–11:30 放量突破、12:45–13:10 強勢回流）可行性 | — | — | 2026-11-28 | [tw_intraday_two_windows](tw_intraday_two_windows/) |

### tw_min（1）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| TWI-EXE-002 | exploratory | closed | — | 台股 E 組隔夜腿的替代執行量測：集合競價 vs 窗內 VWAP、tick 制損益兩平、TWAP 殘差 | — | — | 2026-10-13 | [tw_exec_auction](tw_exec_auction/) |

### xasset_34（2）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| XASSET-PTF-001 | forward | closed | Keep | 美股 × crypto 跨資產 breadth sleeve（承接 crypto_universal_expand open thread | L-CAE01, L-CAE02, L-CAE03 | — | 2026-06-16 | [cross_asset_equity](cross_asset_equity/) |
| XASSET-PTF-002 | forward | closed | Go | 跨資產配置層「模型能否打贏啟發式配置」— frozen-test 加冕 tilt edge | L-CAA01, L-CAA02, L-CAA03, L-CAA04, L-CAA05, L-CAA06, L-CAA07, L-CAA08, L-CAA09 | — | 2026-06-17 | [cross_asset_alloc](cross_asset_alloc/) |

### xasset_daily9（2）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| XASSET-REP-001 | confirmatory | closed | NoGo | 跨標的 attention × 總經 conditioning（日線配置層表徵） | L-XDA01 | — | 2026-09-04 | [xasset_daily_attention](xasset_daily_attention/) |
| XASSET-REP-002 | exploratory | closed | NoGo | 自監督預訓練再凍結探針（4h 語料 → 日線 crypto 池讀出） | L-SSL01 | — | 2026-09-04 | [ssl_pretrain_probe](ssl_pretrain_probe/) |

## 進行中 / 暫停

### active + paused（2）

| id | stage | status | verdict | title | lessons | consumers | closed | legacy_dir |
|---|---|---|---|---|---|---|---|---|
| BTC1M-RWD-004 | exploratory | active | — | BTC 1min combined_v2 移除 RSI（use_rsi=false）reward 機制驗證 | — | — | — | [btcusdt_1min_combined_v2_norsi](btcusdt_1min_combined_v2_norsi/) |
| TWD-DAT-003 | exploratory | active | — | HH-775 E 組池修正位移量測（E1／E3／E5a／E5b）＋ TWD-LBL-005 P2 hit@1 重測 | — | — | — | [hh775_pool_fix_displacement](hh775_pool_fix_displacement/) |

