# Reward 分佈五臂量測 — mcts_oracle 結案後補充實驗

> 規格：[PROMPT_reward_dist.md](../PROMPT_reward_dist.md)（2026-08-03 用戶三輪討論核准）。
> 產出時間：2026-08-03。純離線量測；唯一訓練 = (d) 臂 HGB（非 RL）。test split 未觸碰。
> 工具：`tools/mcts_oracle/reward_dist_replay.py` + era-worktree 推論 dump（見 §2.3）。

## TL;DR

**分解主張成立，且比預期更極端**：在同座標系（valid、D=60、單利 step_pnl、exposure 42.5、cost/leg 297.5 bps）下——

| 層 | 臂 | mean bps/step | 判讀 |
|---|---|---:|---|
| 理論極限 | (b) oracle | **+170.67** | 正漂移密集流（每日 Sharpe 23.4） |
| 觀測極限（gross） | (d) GBM 無過濾・無成本 | **+0.55** | 觀測資訊只捕捉 oracle 漂移的 **0.3%** |
| 觀測極限（net） | (d) GBM 無過濾 | **−40.30** | 成本 40.85 bps/step 把 +0.55 gross 壓成深負 |
| RL 實際 | (a) 冠軍 / (c) aux | **≈ 0**（−0.009 ~ −0.031） | 少量交易→快速破產終止，其餘 hold |

- **(b)−(d) 資訊差 = 全部缺口** ✓：oracle→觀測 gross 掉 99.7%；缺口在資訊層，不在模型層。
- **(d)→(c) 學習差 ≈ 0** ✓（以淨值論甚至為「正」）：GBM 把 59.9% 命中率執行出來反而淨虧 −40.3 bps/step；RL 收斂到少交易/不交易 ≈ 0，**在含成本座標下 RL 的行為不劣於觀測極限的 argmax 執行**。缺口不是「RL 學不會」，是「可觀測 edge（0.55 bps）遠小於單腿成本（297.5 bps）」。
- MSP sweep：**(d)(e) 全部 τ 帶與 p95–99 帶皆無正值超過最低交易數 guard** → 預登記重開假說**未觸發**。

## §1 五臂總表（universe = D60 valid 687,639 bars，2020-09-09 11:36 → 2021-12-31 22:59）

全臂統一單利重放：`step = sign(target)·42.5·r(τ→τ+1) − legs·(0.0007×42.5)`（dp_solver 語義）；起始 FLAT；oracle 尾端 D 根裁齊；清算全臂不建模（偏誤利於 RL 臂，a fortiori）。

| 臂 | trades | mean bps | med bps | cum(單利) | Sharpe(日) | q01 / q99 bps | hit3 | 備註 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| (b) oracle | 92,948 | **+170.673** | +107.979 | +11,736 | +23.44 | −543 / +1,693 | 1.000 | gross cum +17,265，成本佔 32% |
| (a) 冠軍 s42 | 38 | −0.009 | 0 | −0.65 | −0.81 | 0 / 0 | 0.514 | **5,728 bars 即破產終止**（0.8% 覆蓋）† |
| (a) s0（附註） | 106 | −0.031 | 0 | −2.11 | −1.47 | 0 / 0 | 0.513 | 3,897 bars 破產終止 |
| (a) s123（附註） | 34 | −0.021 | 0 | −1.41 | −0.84 | 0 / 0 | 0.513 | 17,415 bars 破產終止 |
| (c) aux best | 96 | −0.014 | 0 | −0.96 | −0.61 | 0 / 0 | 0.513 | 267,841 bars（39%）破產終止；持倉僅 1.8% bars |
| (c) aux final | 0 | 0.000 | 0 | 0.00 | — | 0 / 0 | 0.512 | **checkpoint 未落盤**，L-MO11 重建 always-hold（點質量 0） |
| (d) GBM 無過濾 | 71,017 | **−40.299** | 0 | −2,771 | −17.30 | −1,434 / +1,285 | **0.599** | gross +0.55 / 成本 −40.85 bps/step |
| (d) iid 注入（附註） | 380,439 | −179.615 | −206.7 | −12,351 | −284 | −1,386 / +983 | 0.369 | 見 §5 |

† (a)(c) 的 q01/q99 = 0 是全 universe 統計被 hold 稀釋；覆蓋窗內讀數見 §3。
hit3 = 臂在自身倉位條件下 vs oracle `best_target(pos)` 的 3-class 命中率；majority（FLAT）基線 = 0.5125。
低於 50 筆交易 guard 的臂/列在 TSV 以 `below_min_trades_guard` 標記（s42/s123/c_final 及大部分 MSP 帶）。

![五臂疊圖](reward_dist_5arm_hist.png)

直方圖讀法：oracle（藍）整體右移＝正漂移密集流；(d)（紅）近對稱＋左移、−297.5/−595 bps 處的尖峰＝純換倉成本 bar；(a)(c)（橘/綠）低質量、雙側對稱肥尾；(e)（紫）幾乎全部點質量在 0。

## §2 方法與忠實度記錄

### 2.1 統一會計（不可偏離項，全部照規格）
- exposure = 50 × 0.85 = 42.5；cost = 0.0007/side × exposure = **297.5 bps/leg**。
- RL/GBM 臂只提供動作/倉位序列，reward 一律由同一引擎重算；(a)(c) 用 env 實際執行後的倉位符號（broker/Rule A 語義已含），(d) 用 argmax target，(e) 用 predict_action 過閘後的長多狀態機。
- 時間對齊以 timestamp merge（cache warmup 砍列造成 raw/cache 首列位移 30 bars，不依賴索引假設）。

### 2.2 (c) final checkpoint 的重建
`saved_models/btcusdt_1min_aux_mid_3M_lam010` 只存 best-model 系列（最後一個 = 983K best），3M 訓練終點 checkpoint 未落盤。依 L-MO11（1.47M 後末 10 個 eval 點 Trades=0、TotAssets 鎖 10000）重建為 always-hold 序列，reward 為 0 的點質量——此臂為記錄性重建，非推論。

### 2.3 Era-worktree 忠實推論（本輪最大方法學發現）
現行 `Datas/BTCUSDT_1min_v2.npy` 是 2026-06-08 由 B 系列審計後的 processor 重生（77 維 obs），與冠軍 checkpoint 的 (20, **69**) 不相容——**直接用現行 cache 推論會餵錯特徵**。處置：
- (a)：`git worktree` checkout `71887e9`（fix_data 結案 commit，訓練時代碼），以 trial-002 記錄參數重生舊 v2 cache（(4,044,629 × 79)，74 特徵 −7 drop +2 位置維 = obs 69 ✓），在該 worktree 內推論。
- (c)/(e)：worktree checkout `ea4e17f`（aux λ 鎖定 commit）；v3_mtf cache 自 2026-05-30 未變，直接對齊（obs (20,107) = 117 −1 Date −4 OHLC −7 drop +2 ✓）。aux checkpoint 以剝除 `aux_value_head.*` keys 的方式載入（aux head 不影響 policy 前向）。
- 逐 bar dump：ts、predict_action、action_type、position、masked/raw 3-class probs（MSP 源）。
- caveat：重生 cache 用當前套件版本執行舊代碼，與訓練當時的位元級一致性無法保證；obs 維度與欄位序已驗證一致。

### 2.4 已知語義縫隙（誠實記錄）
- (e) τ=0 重放（+0.011 bps）與 (c) 倉位重放（−0.014 bps）不完全相等：gated 狀態機不模擬 Rule A 結算窗強制平倉。兩者 |mean| < 0.04 bps，在 297.5 bps/leg 的成本座標下經濟意義皆為 0，不影響結論。
- MSP 為 **raw 未校準**（規格標記；temperature/isotonic 留後段）。
- (a)(c) 推論在 env 破產護欄（PV < 0.2×initial）處提前終止，其後 bars 記為 FLAT。這是 checkpoint 在完整 valid 上的真實行為（訓練期 eval 用 1/12 隨機片段，故當時未見全段破產）。

## §3 (a)/(c) 覆蓋窗內細讀（破產前）

| 臂 | 覆蓋 bars | 終止時點 | 終點 PV | 窗內 mean bps | q01 / q99 bps | gross cum | cost cum |
|---|---:|---|---:|---:|---|---:|---:|
| a_s42 | 5,728（4.0 天） | 2020-09-13 | 1,929 | −1.076 | −598 / +588 | +0.484 | 1.101 |
| a_s0 | 3,897（2.7 天） | 2020-09-12 | 1,994 | −5.406 | −596 / +567 | +1.047 | 3.154 |
| a_s123 | 17,415（12 天） | 2020-09-21 | 1,915 | −0.811 | −298 / +319 | −0.400 | 1.011 |
| c_aux_best | 267,841（6.2 月） | 2021-03-14 | 1,986 | −0.035 | 0 / 0 | +1.896 | 2.826 |

- (a) 形態確認：**負漂移＋雙側對稱肥尾**（q01≈−600 / q99≈+590 bps）。兩個 seed 的 gross 甚至為正，但成本（1.1–3.2 單位）穩定吃掉 gross——與根因 A（方向資訊不足）+ 成本結構共同作用一致。
- (c) aux best 六個月存活靠「幾乎不交易」（4,852/267,841 bars 持倉），最終仍死於一段持倉下跌。

## §4 MSP sweep（threshold 0.60 起、每 0.05；bin + 累積 τ 雙報）

### 4.1 (d) GBM（3-class `predict_proba` max；過濾不通過 → FLAT，confidence_gate_probe 先例）

**MSP < 0.60 質量 = 82.9%**（3-class MSP 下限 1/3；置信度整體壓在低檔）。

| 累積 τ | coverage | trades | mean bps | cum | guard |
|---:|---:|---:|---:|---:|---|
| 0（無過濾） | 100% | 71,017 | −40.299 | −2,771 | — |
| 0.60 | 17.1% | 1,368 | −0.449 | −30.9 | ok |
| 0.65 | 11.5% | 422 | −0.179 | −12.3 | ok |
| 0.70 | 5.6% | 210 | −0.092 | −6.3 | ok |
| 0.75 | 1.4% | 86 | −0.028 | −1.9 | ok |
| 0.80 | 0.09% | 16 | −0.0004 | −0.028 | **<50 筆** |
| 0.85 | 0.008% | 2 | +0.0001 | +0.009 | **<50 筆（噪音）** |
| 0.90 / 0.95 | 0% | 0 | 0 | 0 | — |
| p95–99 帶（棄 top1%，τ∈[0.706,0.90)） | 4.0% | 232 | −0.113 | −7.8 | ok |

bin 診斷（非路徑）：hit3 隨 MSP **非單調**——0.590（0.60–0.65）→ 0.658（0.70–0.75）→ 0.591（0.80–0.85）→ 0.625（0.85–0.90，n=56）；≥0.90 無樣本。**單調過 guard 的帶全部為負**：MSP 過濾能把出血從 −40.3 壓到 ≈0，但擠不出正值——高置信帶的 edge 增益仍遠小於 297.5 bps/leg。

### 4.2 (e) aux best masked policy MSP（過濾不通過 → hold=維持倉位）

**決定性讀數：政策只在最沒把握時交易。** 94 個交易 bar 的 MSP：min 0.500 / med 0.507 / p75 0.526 / max 1.0；而全體 bars 的 masked MSP 中位 = 0.834。→ **τ≥0.60 一刀殺光全部交易**（全 τ 帶與 p95–99 帶 trades=0、點質量 0）。

| 累積 τ | coverage | trades | mean bps | cum |
|---:|---:|---:|---:|---:|
| 0（無過濾） | 100% | 93 | +0.011 | +0.77 |
| 0.60 ~ 0.95（全部） | 38%→1.2% | **0** | 0 | 0 |
| p95–99 帶 | 3.8% | **0** | 0 | 0 |

bin 診斷：MSP<0.60 質量僅 1.4%（masked 後 hold 概率支配 MSP）；非 FLAT bars 集中在 0.60–0.85 bin（為持倉延續期的 hold 置信度，非交易決策）；0.90–0.95 bin hit3 = 0.463 為全表最低——高置信 hold 帶反而更常錯過 oracle 的進場時機，屬 L-FT01「最高信心≠最準」的溫和重現（非全反轉：0.95+ 帶 hit3 0.502）。

## §5 附註 2：(d) 合成 iid 錯誤注入（敏感度）

以真實 GBM 的 per-class confusion（hit3 0.599）生成 iid 預測序列重放：

| | 真實 GBM | iid 注入 | 預測方向 |
|---|---:|---:|---|
| trades | 71,017 | 380,439（5.4×） | ✓ iid 錯誤不叢聚 → 換手爆增 |
| 成本 bps/step | 40.85 | 180.8（4.4×） | ✓ 成本較高 |
| mean bps | −40.30 | −179.61 | ✓ |
| q01 bps | −1,434 | −1,386 | ✓ iid 尾部較淺（錯誤不叢聚） |
| med bps | 0 | −206.7 | 真實錯誤叢聚成段、iid 均勻出血 |

真實 GBM 錯誤具強時間自相關（同一 regime 內連錯、預測黏滯換手少）；iid 版證明 (d) 的淨虧型態主要由「預測黏滯 × 換倉成本」結構決定，非隨機錯誤等價。

## §6 附註 1：隨機子段 bootstrap（20 個不重疊 14 天窗，seed 20260803）

| 臂 | 窗中位 mean bps | IQR | 正值窗比例 |
|---|---:|---:|---:|
| b_oracle | +159.0 | 147.1 | **20/20** |
| d_gbm 無過濾 | −27.0 | 34.6 | 0/20 |
| d_gbm τ=0.60 | −0.21 | 0.63 | 3/20 |
| a（3 seeds）/ c / e τ=0.60 | 0.0 | 0.0 | 0–3/20 |

oracle 的正漂移遍歷所有子段（無特定時段主導）；(d) 的負值同樣遍歷；RL 臂在絕大多數窗內是純 0（不覆蓋或不交易）。結論不由特定時段驅動。✓

## §7 預測對照（先押注後對答案）

| # | 預測 | 實測 | 判定 |
|---|---|---|---|
| 1a | (b) 正漂移密集流 | +170.7 bps/step、active 99.8%、20/20 窗正 | ✓ |
| 1b | (a) 負漂移雙側肥尾 | 覆蓋窗 mean −0.8~−5.4 bps、q01/q99 ≈ ∓600 bps 對稱肥尾 | ✓（附：3 seeds 全部數天內破產終止，比預期更快） |
| 1c | (c) final = 0 點質量；best 需實測 | final：重建 0 點質量；best：−0.014 bps ≈ 0、39% 處破產 | ✓ |
| 1d | (d) 無過濾近零略負（成本壓沉） | 方向 ✓ 但量級大偏：−40.3 bps/step（gross +0.55 才是「近零」，成本 40.85 壓沉） | 部分 ✓（低估成本項） |
| 1e | (e) 全 τ 帶仍在水下 | 更強：全 τ 帶 **0 交易**（政策只在 MSP≈0.5 時交易） | ✓（以「無交易」形式成立） |
| 2 | 任一 MSP 帶顯著為正 → 登記重開假說 | 無任何過 guard 的正帶（唯一 +0.009 cum 帶僅 2 筆交易） | **未觸發** |
| 3 | 高 MSP 帶警惕 L-FT01 | (e) 0.90–0.95 bin hit3 0.463 全表最低（溫和重現）；(d) hit3 非單調 | 部分重現 |

## §8 結論

1. **三層缺口分解實體化完成**：oracle +170.67 → 觀測 gross +0.55（資訊差吃掉 99.7%）→ 觀測 net −40.30（成本結構再翻負）→ RL ≈ 0（避開執行 = 在此座標下的近似最優反應）。「(b)−(d) 資訊差 = 全部缺口；(d)→(c) 學習差 ≈ 0」成立——且學習差以淨值論為**正**：RL 的 hold-dominant 行為淨值高於把觀測極限 argmax 執行出來的 −40.3。
2. always-hold collapse（L-MO11）與冠軍臂的少交易行為，在本座標系下得到定量辯護：**任何按觀測訊號的密集執行都是負 EV**（edge 0.55 bps vs 成本 297.5 bps/leg）；aux best 的「只在 MSP≈0.5 時交易」則顯示 policy 交易決策本身不攜帶置信度資訊。
3. 置信度過濾（MSP、raw 未校準）在兩個可過濾臂上都無法翻正：(d) 壓損不創利；(e) 無高置信交易可篩。**不改變 mcts_oracle 結案結論**；無新 campaign 立案依據。
4. 方法學資產：era-worktree 忠實推論流程（處理 processor/cache 世代漂移）與統一 step_pnl 重放引擎可重用；`每 trial 覆蓋` 的 cache 慣例會使歷史 checkpoint 的 obs 不可再現——日後要回放舊 RL checkpoint 必須帶上訓練時代碼與 cache 參數。

## 產出

- `reward_dist_5arm_summary.tsv` / `reward_dist_5arm_msp.tsv` / `reward_dist_5arm_bootstrap.tsv`
- `reward_dist_5arm_hist.png`（五臂疊圖 + 累積曲線）；`reward_dist_step_series.npz`（逐 bar step 序列）；`reward_dist_gbm_valid_pred.npz`（GBM valid 預測/proba）
- 工具：`tools/mcts_oracle/reward_dist_replay.py`；era dump 腳本與 dump TSV 於 session scratchpad（worktree `71887e9` / `ea4e17f`）
- 未 commit（依規格，由用戶決定）
