# 研究索引（自動生成，勿手改）

> 由 `tools/research_index/build_index.py` 於 2026-09-24 從 29 份 `campaign.yaml` 生成。 座標系見 `schemas/campaign.schema.yaml`；lesson 明細見 `lessons.yaml`；代號見 `GLOSSARY.md`。

## 依 universe

### btc_1m（28）

| id | stage | status | verdict | title | lessons | closed | legacy_dir |
|---|---|---|---|---|---|---|---|
| BTC1M-DAT-001 | confirmatory | closed | NoGo | BTC 1min 新資料模態離線 oracle-MI gate（OI/aggTrades/DXY） | L-MG01 | 2026-07-28 | [btcusdt_1min_modality_gate](btcusdt_1min_modality_gate/) |
| BTC1M-DAT-002 | exploratory | closed | — | BTC 1min RealTimeDataProcessor V2 特徵表徵版本研究 | — | 2026-05-07 | [btcusdt_1min_realtime_dataprocessor_v2](btcusdt_1min_realtime_dataprocessor_v2/) |
| BTC1M-DAT-003 | confirmatory | closed | Crash | BTC 1min RealTimeDataProcessor V2 valid-leak 修復後 clean 重訓 | L-D05, L-D06, L-D07, L-D08, L-D09, L-D10, L-D11 | 2026-05-10 | [btcusdt_1min_realtime_dataprocessor_v2_fix_data](btcusdt_1min_realtime_dataprocessor_v2_fix_data/) |
| BTC1M-EXE-001 | confirmatory | closed | Go | BTC 1min L2 執行面裁決（maker fill 現實性 + Close 出場會計 tape 檢驗） | R-L201 | 2026-07-23 | [btcusdt_1min_l2_exec](btcusdt_1min_l2_exec/) |
| BTC1M-EXE-002 | confirmatory | closed | NoGo | BTC 1min gated executor 前置 oracle 預檢（出場軸紙上死） | L-XO01 | 2026-07-21 | [btcusdt_1min_exit_oracle](btcusdt_1min_exit_oracle/) |
| BTC1M-EXE-003 | confirmatory | closed | NoGo | BTC 1min entry-layer 尾部管理（vol 座標進場層桿件） | L-TM01 | 2026-07-23 | [btcusdt_1min_tailmgmt](btcusdt_1min_tailmgmt/) |
| BTC1M-EXE-004 | confirmatory | closed | NoGo | BTC 1min 選點層零自由度校準門檻（isotonic calib_pi0.5107） | L-TC01 | 2026-07-27 | [btcusdt_1min_tau_calib](btcusdt_1min_tau_calib/) |
| BTC1M-EXE-005 | confirmatory | closed | Go | BTC 1min calib_pi0.5107 maker-chain 部署會計全量 tape 單讀 | R-CT01 | 2026-07-27 | [btcusdt_1min_calib_tape](btcusdt_1min_calib_tape/) |
| BTC1M-EXE-006 | confirmatory | closed | NoGo | BTC 1min frozen test（2022-01→2025-05）真 OOS 終局讀取 | L-FT01 | 2026-07-29 | [btcusdt_1min_frozen_test](btcusdt_1min_frozen_test/) |
| BTC1M-INS-001 | confirmatory | closed | NoGo | BTC 1min spot（leverage=1，無清算）決定性實驗 OQ-34 | L-SPOT01 | 2026-06-03 | [btcusdt_1min_spot_oq34](btcusdt_1min_spot_oq34/) |
| BTC1M-LBL-001 | confirmatory | closed | NoGo | BTC 1min oracle / demo 標籤漏斗（Stage 1–6c：成本倍數 demo、TA demo、BC/DQfD 注入） | L-S4-01, L-S4-02, L-S4-03, L-S4-04, L-S5-01, L-S5-02, L-S5-03, L-S6-01, L-S6-02, L-S6B-01, L-S6B-02, L-S6B-03 | 2026-09-18 | [btcusdt_1min_mcts_oracle](btcusdt_1min_mcts_oracle/) |
| BTC1M-MAC-001 | confirmatory | closed | GateFail | BTC 1min FOMC × macro 方向/波動/blackout overlay 三 gate | L-FOMC01, L-FOMC02, L-FOMC03 | 2026-06-10 | [btcusdt_1min_fomc_macro](btcusdt_1min_fomc_macro/) |
| BTC1M-PPO-001 | exploratory | closed | — | BTC 1min PPO 超參數掃描（已被 Network3 取代） | — | 2026-04-19 | [btcusdt_1min_PPO](btcusdt_1min_PPO/) |
| BTC1M-PPO-002 | exploratory | closed | — | BTC 1min PPO Network 架構掃描（combined regime 已失效） | — | 2026-04-23 | [btcusdt_1min_PPO_Network](btcusdt_1min_PPO_Network/) |
| BTC1M-PPO-003 | exploratory | closed | — | BTC 1min PPO Network2（Aborted，未列入 baseline 時間線） | — | — | [btcusdt_1min_PPO_Network2](btcusdt_1min_PPO_Network2/) |
| BTC1M-PPO-004 | exploratory | closed | — | BTC 1min PPO/Network3：V1 線最新權威（PPO/Network 冠軍來源） | — | 2026-05-04 | [btcusdt_1min_PPO_Network3](btcusdt_1min_PPO_Network3/) |
| BTC1M-PPO-005 | confirmatory | closed | NoGo | BTC 1min PPO action-advantage readiness Phase 0（H-D/H-S 雙敗） | L-AA01 | 2026-07-30 | [btcusdt_1min_ppo_actionadv](btcusdt_1min_ppo_actionadv/) |
| BTC1M-PPO-006 | confirmatory | closed | NoGo | BTC 1min bankruptcy_penalty / ent_coef 軸清帳（entropy 崩潰時鐘診斷） | L-EP01 | 2026-07-09 | [btcusdt_1min_entpen](btcusdt_1min_entpen/) |
| BTC1M-PTF-001 | confirmatory | closed | GREY | BTC 1min 組合層跨叢集分散量測（R-TH01/R-XT01/R-DC01 三載體） | L-PD01 | 2026-07-24 | [btcusdt_1min_portfolio_div](btcusdt_1min_portfolio_div/) |
| BTC1M-REP-001 | confirmatory | closed | NoGo | BTC 1min observation 方向 edge 追查（頻域再表徵 / 版本×TF / 免費外部模態） | L-MO17, L-MO18, L-MO19 | 2026-06-03 | [btcusdt_1min_obs_edge](btcusdt_1min_obs_edge/) |
| BTC1M-REP-002 | confirmatory | closed | NoGo | BTC 1min v5 全特徵 + 大窗口序列模型方向 edge 六道 gate（001-006c） | L-V5G01 | 2026-06-09 | [btcusdt_1min_mcts_v5_bigwindow](btcusdt_1min_mcts_v5_bigwindow/) |
| BTC1M-REP-003 | confirmatory | closed | NoGo | BTC 1min Kronos hidden-state-as-embedding 增量 MI gate（路徑 B） | L-KEMB-01, L-KEMB-02, L-KEMB-03 | 2026-06-11 | [btcusdt_1min_kronos_embed](btcusdt_1min_kronos_embed/) |
| BTC1M-REP-004 | confirmatory | closed | GateFail | BTC 1min Kronos forecast-as-feature（路徑 A）IC/MI gate + Phase B RL probe | L-KR01 | 2026-06-03 | [btcusdt_1min_kronos_forecast](btcusdt_1min_kronos_forecast/) |
| BTC1M-RWD-001 | exploratory | closed | Crash | BTC 1min P0 observation fix + V2 leverage 10 vs 50 對照診斷 | L-D12 | 2026-05-14 | [btcusdt_1min_p0v2](btcusdt_1min_p0v2/) |
| BTC1M-RWD-002 | confirmatory | closed | NoGo | BTC 1min trading_cost=0 + 5 種 reward shaping 軸掃描 | L-NC09 | 2026-05-28 | [btcusdt_1min_nocost](btcusdt_1min_nocost/) |
| BTC1M-RWD-003 | exploratory | closed | — | BTC 1min combined_v2 CombinedFeedback reward 機制驗證 | — | 2026-05-29 | [btcusdt_1min_combined_v2](btcusdt_1min_combined_v2/) |
| BTC1M-RWD-004 | exploratory | active | — | BTC 1min combined_v2 移除 RSI（use_rsi=false）reward 機制驗證 | — | — | [btcusdt_1min_combined_v2_norsi](btcusdt_1min_combined_v2_norsi/) |
| BTC1M-RWD-005 | confirmatory | closed | NoGo | BTC 1min long-short reward shaping 全軸掃描（L01-L18） | L14, L09, L17, L18, L01, L16, A1 | 2026-05-20 | [btcusdt_1min_longShort](btcusdt_1min_longShort/) |

### tw_daily（1）

| id | stage | status | verdict | title | lessons | closed | legacy_dir |
|---|---|---|---|---|---|---|---|
| TWD-LBL-001 | confirmatory | closed | Noise | 台股 handbook 條件 × 深度學習：隔夜腿先、當沖腿後 | — | 2026-09-21 | [tw_stock_handbook_dl](tw_stock_handbook_dl/) |

## 進行中 / 暫停

### active + paused（1）

| id | stage | status | verdict | title | lessons | closed | legacy_dir |
|---|---|---|---|---|---|---|---|
| BTC1M-RWD-004 | exploratory | active | — | BTC 1min combined_v2 移除 RSI（use_rsi=false）reward 機制驗證 | — | — | [btcusdt_1min_combined_v2_norsi](btcusdt_1min_combined_v2_norsi/) |

