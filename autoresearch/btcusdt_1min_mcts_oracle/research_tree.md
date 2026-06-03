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

── 結案後 頻域/特徵 後續探查（使用者提問驅動，Layer-1，不進訓練）──
├─✗ 頻域視窗/尺度掃描（1MIN）| 驗證「拉長視窗間接代替 kline_freq」假設 | rFFT W 256→2048 Spectral_Entropy 0.0050→0.0121（最強 0.0207）；wavelet J 4→8 最淺 D1 最強 0.0269；多尺度 daily/weekly window+cycle_drift 最強 0.0162（strong=0/no_power=76）| NoGo：三路全 marginal/無向/MI≈0，皆 < 1MIN ceiling 0.0577，敗給 signed ATRNormReturn(0.038)；根因=缺方向非缺頻率解析度 | [report](../feature_diag/btcusdt_1min/window_and_version_tf_ic_mi.md) · L-MO17
└─✗ 版本 × resample TF 矩陣 | 首補「固定 TF 比 v2/v3/v3_mtf/v4」缺口（過去僅單版本掃 TF）| 1MIN 四版本全 0.0577（v3_mtf broadcast 不抬升部署 TF ceiling、v4 n_strong 27→21）；max|IC| 由 TF 軸決定非版本軸；版本增量只在高 TF MI/n_strong（1day v4 WickAsym 0.318*）| NoGo：訊號住 TF 軸不住版本軸，與 L-MO16 收斂 | [tsv](../feature_diag/btcusdt_1min/version_x_tf_ic_mi.tsv) · L-MO18

── Tier 1 外部資料模態 gate（L-MO16 roadmap；oracle-MI 門檻 0.05）──
├─ 能力盤點 | Binance（API key dotenv 載入）能拿哪些模態 | 可得=basis/taker-flow/mark/index/funding；不可得=OI/LS/真L2（30天 retention + vision 沙箱封鎖 + key 不解鎖歷史）| → 只有 basis + order-flow 可測
├─✗ basis（premium index）oracle-MI gate | basis 帶 OHLCV 無之訊號? | oracle-MI 0.0004、fwd-IC 0.040<ceiling、跨 split 衰減 | NoGo：與 funding 冗餘 L-MO10 一致 | [tsv](../feature_diag/btcusdt_1min/basis_oracle_gate.tsv) · L-MO19
└─✗ taker order-flow oracle-MI gate（L2 imbalance 免費替代）| 主動買賣失衡帶方向? | oracle-MI 0.0020、fwd-IC 0.041<ceiling（netflow 穩定負 IC 但量級不足）| NoGo：免費 Binance 模態窮盡 → 突破需付費 L2/OI 檔（使用者採購決策）| [report](reports/tier1_external_modality_gate.md) · L-MO19
```
