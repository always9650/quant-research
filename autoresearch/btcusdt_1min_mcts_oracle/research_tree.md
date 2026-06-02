# Research Tree — mcts_oracle 子專案（BTC perp，Phase 1 → 3）

> **Status: CLOSED — 結構性 NoGo（2026-06-02，見 closure.md / L-MO12/13）。**
> 子專案: 離線 DP oracle 求 V* 上限 → 量化「未來訊號能否從 observation 重建」。
> 合併留存於 `autoresearch_mcts_oracle`（原實驗分支 `exp/btc-htf-pivot`）。
> Go/NoGo gate（design.md §4.6）: oracle Sharpe ≥ 2 且 features-MI ≥ 0.3 = Go；MI < 0.1 = NoGo。
> 完整 Lesson（L-MO01–13）見 baseline.md §C-5；本檔只保留因果骨架，完整詳述見 reports/。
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
└─ Phase 3 路徑 B — HTF Pivot Campaign（4H 取樣 pivot；繼承 baseline §A 冠軍 PPO/Network，feedback 規則見下）
   │  假設：1MIN×50× 結構性不可達（8 campaigns + nocost + Phase1/2 確認）；高 TF MI 4×（L-MO05-rev/07）+ 清算尾部較小 → 換 TF 繞兩根因
   │
   ├─✓ G0 4H-oracle-MI | 4H oracle MI 是否介於 1MIN/1D？ | best MI 0.0249（D60, 1.84× 1MIN），n_train ~6600（1D 6×），FLAT 5% → 4H 為樣本×MI×always-hold 甜蜜點 | Keep → [report](reports/phase3b_4h_oracle_mi.md)
   │
   ├─✗ B1a 4H-raw_pnl | 4H raw_pnl 500K probe | value_loss 爆炸 29→4.7M（raw_pnl 無界，4H×50× swing -13~+1090）；EV~0、entropy 卡 max、Trades=0；CAGR 3.7M 為退化 50× buy-hold 假象 → reward-scale bug，非乾淨測試 | GateFail → [report](reports/phase3b_4h_oracle_mi.md §6)
   │     Lesson: raw_pnl 僅在 1MIN 小 bar 可用；高 TF / 高槓桿須 bounded reward
   │
   ├─✗ B1b 4H-sortino | bounded sortino 乾淨 TF 單變因 500K | PPO 訓練乾淨（value_loss 21→62、EV 0.908、entropy 正常收斂）但 policy 收斂 always-hold（3 eval 全 Trades=0 / TotAssets 鎖 10000）；env L210 已歸零 flat reward → 非 reward-hack，是真實負 EV | GateFail → [report](reports/phase3b_4h_oracle_mi.md §6)
   │
   └─✗ B2 4H-combined_v2 | 套 combined_v2 campaign T011/T014 冠軍權重（w_hold_pos 0.5/w_open 1.0/RSI band）+ long_short，反 always-hold | 打破 always-hold（164K Trades 0.5、TotAssets 動）→ 證實 B1b always-hold 是 sortino L-V01 artifact；但一交易就賠到近破產（TotAssets 770、CAGR -0.5~-1.0、MaxDD 0.9）→ 反證底層負 EV 為真。4H 完整複製 1MIN dichotomy，-0.5 ceiling（L-D10 50× 清算）跨 TF 不變 | GateFail → [report](reports/phase3b_4h_oracle_mi.md §6)
         結論：4H 兩失敗模式（sortino→hold / combined_v2→trade-lose）皆複製 1MIN；唯一未測且理論能解清算尾部的 lever = position sizing（leverage 紅線，position_ratio 待確認）→ STOP，子專案結案（見 closure.md）
```
