# Reward 分佈五臂量測 v2 — target-state 語義統一重跑

> 規格：[PROMPT_reward_dist_v2_target_state.md](../PROMPT_reward_dist_v2_target_state.md)（2026-08-04 立案）。
> 產出時間：2026-08-04。前作：[reward_dist_5arm.md](reward_dist_5arm.md)（v1）。
> 變更軸：全臂統一 **target-state 語義**（action = 目標倉位 {SHORT,FLAT,LONG}）+ **single_longShort 三態方向能力**（修 v1 的 RL long-only handicap）。RL 臂（a′×3 seeds、c′）在新語義下**重新訓練**（3M steps，冠軍 CLI）；(b)(d) 沿用 v1 產出。test split 未觸碰。

## TL;DR

**兩層起跑線差歸零後，RL 層結論不變**：(a′)(c′) 全部收斂到 FLAT 點質量或極少交易 ≈ 0（−0.015 ~ −0.032 bps/step），語義換裝與方向能力補齊皆不改根因 A（L-AA01 再次成立）。

**MSP sweep 出現一個字面過 guard 正帶，但被三重對照否決**：(d) keep-prev fallback τ=0.60 帶 +0.935 bps/step（90 trades）——歸因為 **keep-prev fallback 重新引入的牛市 beta 假象**：① 輸給 always-long 純 beta（+1.254）；② circular-shift null p=0.185（不顯著）；③ 同淨曝險常數 beta 期望 +0.569 已解釋大半；④ v1 無 beta 的 FLAT-fallback 同帶 −0.449。**重開假說登記後即遭否決，mcts_oracle 結案結論不變。**

**方向能力軸定量**（本輪新增知識）：oracle 的空方貢獻約一半（(b′-LO) +85.96 vs (b) +170.67，−49.6%）；但可觀測訊號端幾乎無空方 edge（(d′-LO) gross +0.567 ≈ (d) +0.550）；a′ 實際使用空單（s0 空/多 bars 各 224）仍 ≈0 → **「v1 RL 輸在不能做空」的替代解釋被排除**。

## §1 全臂總表 v2（universe = D60 valid 687,639 bars，同 v1）

會計同 v1：`step = sign(target)·42.5·r − legs·(0.0007×42.5)`；單利；起始 FLAT；清算不建模（a fortiori）。

| 臂 | trades | mean bps | cum(單利) | Sharpe(日) | hit3 | 備註 |
|---|---:|---:|---:|---:|---:|---|
| (b) oracle 三態 | 92,948 | **+170.673** | +11,736 | +23.44 | 1.000 | 與 v1 完全一致（確定性重算，assert 過） |
| (b′-LO) oracle long-only | 92,925 | **+85.964** | +5,911 | +23.91 | 0.755 | 受限 D60 DP 重解貪婪；空方貢獻 = 49.6% |
| (a′) s42 best | 0 | 0.000 | 0.00 | — | 0.512 | **全 valid 687,589 bars 覆蓋、零交易 FLAT 點質量** |
| (a′) s0 best | 78 | −0.032 | −2.22 | −1.31 | 0.513 | 7,430 bars（5.2 天）破產終止 |
| (a′) s123 best | 53 | −0.030 | −2.03 | −1.40 | 0.513 | 7,244 bars（5.0 天）破產終止 |
| (a′) s42 final（附註） | 56 | −0.029 | −1.97 | −1.60 | 0.513 | 4,335 bars（3.0 天）破產終止 |
| (a′) s0 final（附註） | 63 | −0.027 | −1.84 | −1.65 | 0.513 | 7,267 bars 破產終止 |
| (a′) s123 final（附註） | 21 | −0.017 | −1.18 | −1.25 | 0.513 | 5,728 bars 破產終止 |
| (c′) aux best | 12 | −0.015 | −1.05 | −1.22 | 0.513 | **1,515 bars（1.1 天）破產終止**（見 §3） |
| (c′) aux final | 22 | −0.018 | −1.21 | −1.51 | 0.513 | 3,466 bars（2.4 天）破產終止 |
| (d) GBM 無過濾 | 71,017 | **−40.299** | −2,771 | −17.30 | 0.599 | 沿用 v1 npz |
| (d′-LO) GBM long-only | 19,070 | **−7.684** | −528 | −11.49 | 0.511 | SHORT 機率併入 FLAT 後 argmax |

gross/cost 分解（bps/step）：(b) +251.08/−80.40；(b′-LO) +126.17/−40.20；(d) +0.550/−40.85；(d′-LO) **+0.567**/−8.25。
全 RL 臂 `predict_action` vs `action_type` 分歧率 = 0（c′ best 1 bar 除外，0.00066——破產邊緣開倉失敗），第二道防線接受 flip 轉移 ✓。

![v2 疊圖](reward_dist_5arm_v2_hist.png)

### v1 ↔ v2 對照（同臂同座標）

| 量 | v1（action 語義、a/c long-only） | v2（target-state、long_short） | 判讀 |
|---|---|---|---|
| (a) s42 | 38 trades、5,728 bars 破產、−0.009 | best：0 trades 全程 FLAT；final：56 trades、4,335 bars 破產、−0.029 | 語義統一後 best 收斂到更純的 FLAT 點質量 |
| (a) s0 | 106 trades、3,897 bars 破產 | 78 trades、7,430 bars 破產 | 換手降（0.027→0.011 trades/bar）、存活拉長 ✓ 預測 2 |
| (a) s123 | 34 trades、17,415 bars 破產 | 53 trades、7,244 bars 破產 | 換手升、破產較快 ✗ 預測 2（seed 內混合） |
| (c) best | 96 trades、267,841 bars（6.2 月）存活 | 12 trades、1,515 bars 破產 | eval Sharpe 6.46 虛高（1/12 片段；L-D09 型態重現） |
| (c) final | checkpoint 未落盤（L-MO11 重建） | **實測落盤**：22 trades、3,466 bars 破產 | v2 修正 v1 縫隙（save_final_model） |
| RL 臂量級 | −0.009 ~ −0.031 bps/step | −0.015 ~ −0.032 bps/step | **同量級 ≈ 0，結論不變** |

## §2 方法與忠實度

- **不涉 era-worktree**：a′ 用現行 v2 cache（obs (20,77+2)），c′ 用現行 code 重生的 v3_mtf cache——2026-05-30 舊 cache（112 特徵）與現行 processor（101 特徵：Autocorr/Hurst/HLC3 家族移除、Regime_Quadrant one-hot 化、MTF 9→7）已分歧，**在 worktree 內重生**（4,044,629 × 106），主 repo 歷史 cache 未覆寫（v1 可回溯性保留）。
- 訓練：冠軍 CLI（lr 3e-4 / clip 0.10 / vf 0.3 / ff 256 / dropout 0.2 / 3M steps / noES）；sequential 單一 main.py；a′ 每輪 ~82 分鐘、c′ ~135 分鐘。
- 三項 smoke 硬 gate 全過（詳規格 §3.3）：flag off 位元級回歸不變性（50K 短訓 tfevents + 50K scripted rollout trade_log）；會計正確性（flip 2 legs、重複 target 零成本、T-1min 強平、分歧率 0）；mask 單元 24/24。
- dump：mode="eval" 全 valid；masked+raw 3-class probs；破產護欄終止照實記錄，其後 bars = FLAT。
- 已知縫隙：performance_metrics 的 DA/ActCondRet 診斷在 target 語義下動作歸類錯置（僅影響 TB 診斷欄，不影響本報告任何數字——方向讀數一律用重放引擎 hit3）；(e′) gated 狀態機不模擬 Rule A 強平（v1 §2.4 同縫隙）；MSP raw 未校準。

## §3 (a′)/(c′) 行為細讀

- **a′ s42 best = 純 FLAT 點質量**：687,589 bars 全程 masked MSP med 0.617 的 FLAT 選擇，零交易零成本——在 297.5 bps/leg 座標下的近似最優反應，比 v1 更乾淨（v1 s42 仍有 38 筆交易後破產）。
- **交易的臂全部數天內破產**：覆蓋窗內 mean −2.8 ~ −6.9 bps/step（s0 −2.99、s123 −2.81、s42f −4.54、c′ best −6.93、c′ final −3.50）——與 v1 覆蓋窗讀數（−0.8 ~ −5.4）同量級。
- **空單有被使用**：s0 best 空/多 bars 各 224（active bars 的 50%）。三態能力真實生效、仍 ≈0。
- **(c′) best 的 eval 虛高**：Sharpe 6.460@2.46M 為 1/12 隨機 valid 片段讀數，全 valid 實測 1.1 天破產——L-D09（best-metric 回填虛高，必交叉看全段）在 target 語義下重現。
- a′ 三 seeds best 的 Sortino 整程鎖 0.000（除 s0/s123 早期負值後回 0）：sortino best-model 的 Hold-bias（L-V01）如預期主導選擇。

## §4 MSP sweep v2（τ 0.60 起每 0.05；統一 fallback = 維持前一 target；FLAT-fallback 附註）

### 4.1 (d) GBM

| 累積 τ | coverage | trades | mean bps | guard | FLAT-fallback 對照 |
|---:|---:|---:|---:|---|---:|
| 0 | 100% | 71,017 | −40.299 | — | −40.299 |
| **0.60** | 17.1% | **90** | **+0.935** | **ok** | −0.449 |
| 0.65 | 11.5% | 33 | +0.484 | <50 | −0.179 |
| 0.70 | 5.6% | 16 | −0.580 | <50 | −0.092 |
| 0.75+ | ≤1.4% | ≤8 | ±0.02~0.45 | <50 | ≈0 |
| p95–99 帶 | 4.0% | 12 | −0.620 | <50 | −0.113 |

**唯一過 guard 正帶 = keep-prev τ=0.60（+0.935，90 trades）→ 預登記重開條款字面觸發。歸因裁決（otsu 前先押 null，L-XO01 紀律的 beta 版）**：

| 對照 | mean bps | 判讀 |
|---|---:|---|
| 觸發帶（keep-prev τ=0.60） | +0.935 | 倉位組成 L/S/F = 55.7% / 10.4% / 33.9%，淨曝險 +0.454 |
| **always-long 純 beta** | **+1.254** | 觸發帶**輸給**買入持有（universe 為 2020-09→2021-12 牛市，BTC ~4.5×） |
| 同淨曝險常數倉位 beta 期望 | +0.569 | 解釋觸發帶大半 |
| circular-shift null（200 shifts，保留組成+自相關） | p50 +0.604 / p95 +1.277 | 觸發帶落第 81.5 百分位，**p=0.185 不顯著** |
| v1 FLAT-fallback 同帶（無 beta 抱倉） | −0.449 | 拿掉 beta 即回負 |

**結論：正值 = v2 統一 keep-prev fallback 語義重新引入的 bull-beta 抱倉假象，非置信度過濾出的 edge。重開假說不成立；(d) 的 MSP 過濾維持 v1 判定（壓損不創利）。**
方法學教訓（L-RD-V2，見 §7）：**keep-prev/hold 型 fallback 的任何正讀數必配 always-long + shift-null 雙對照**——FLAT-fallback 天然無 beta，keep-prev 天然帶 beta，兩者不可直接互比。

（bin 診斷：hit3 沿 MSP 非單調同 v1——0.684@0.60 累積帶後 0.70+ 回落；細節見 `reward_dist_5arm_v2_msp.tsv`。）

### 4.2 (e′) c′ best masked MSP

**「只在最沒把握時交易」重現（預測 4 反向確認）**：11 個交易 bar 的 masked MSP min 0.436 / med **0.468** / p75 0.483 / max 0.534；全體 bars med 0.638。τ≥0.60 過濾後僅剩覆蓋 0.15% 的殘餘路徑（全部 <50 guard，keep-prev 版 −1.26、FLAT 版 −0.018，皆非訊號）。→ **policy 交易決策不攜帶置信度資訊**的 v1 結論在 target 語義下二度成立。

## §5 附註臂：方向能力軸隔離（(b′-LO)/(d′-LO)）

| 量 | 三態 | long-only | 差 |
|---|---:|---:|---|
| oracle mean bps | +170.67 | +85.96 | **−49.6%**：理論極限的空方貢獻約一半 |
| oracle gross | +251.08 | +126.17 | 同比例（cost 亦減半：legs 由翻轉→經 FLAT） |
| GBM gross bps | +0.550 | +0.567 | **≈無差**：可觀測訊號的空方 edge ≈ 0（universe 以 best_target_flat≥0 篩選、空方 label 稀少——規格既載 caveat） |
| GBM net bps | −40.30 | −7.68 | 差全來自成本（71K→19K trades） |

**判讀**：oracle 端空方貢獻大（理論上限層面 long-only 是實質 handicap），但觀測端（GBM proxy）空方幾乎無 gross 增量；配合 a′ 實際用了空單仍 ≈0——**v1 的 long-only handicap 不構成 v1 RL 結論的替代解釋**（預測 5 ✓）。

## §6 Bootstrap（20×14 天不重疊窗，seed 20260803）

| 臂 | 窗中位 mean bps | 正值窗 |
|---|---:|---:|
| b_oracle | +159.0 | 20/20 |
| b_oracle_LO | +80.4 | 20/20 |
| d_gbm 無過濾 | −27.0 | 0/20 |
| d_gbm keep-prev τ=0.60 | +0.49 | 13/20（beta 假象臂——與 always-long 窗型態同構） |
| e_c τ=0.60 | −0.56 | 7/20 |
| a′/c′ 全臂 | 0.0 | 0/20（不覆蓋或不交易） |

oracle（含 long-only 版）正漂移遍歷所有子段；RL 臂遍歷零。結論不由特定時段驅動 ✓。
a′ s42 零交易 → iid 錯誤注入附註不適用（<50 guard，規格條件未達）。

## §7 預測對照（先押注後對答案）

| # | 預測 | 實測 | 判定 |
|---|---|---|---|
| 1 | (a′)(c′) 收斂 FLAT 點質量或極少交易 ≈ 0 | s42 best 純 FLAT 零交易；其餘 12–78 trades、1–5 天破產、−0.015~−0.032 bps/step | ✓ |
| 2 | 有交易時換手低於 v1、破產不快於 v1 | s42/s0 ✓（s0 換手 0.027→0.011/bar、存活 3,897→7,430）；s123 ✗（17,415→7,244） | 部分 ✓（2/3 seeds） |
| 3 | 全 τ 帶無過 guard 正值；若有 → 登記重開 | **字面觸發**（keep-prev τ=0.60 +0.935）→ 三重 beta/null 對照否決（§4.1） | 觸發後否決——結論不變 |
| 4 | 「最沒把握時交易」若消失記正向副作用 | 重現（交易 bar MSP med 0.468 vs 全體 0.638） | 重現 → 強化原結論 |
| 5 | (b′-LO) 降幅顯著；(d′-LO) gross 差小；a′ 用空單仍 ≈0 → 排除做空替代解釋 | −49.6%；gross +0.550 vs +0.567；s0 空單 224 bars 仍 −0.032 | ✓ 全中 |
| 6 | 非預測 3 實質觸發不改結案結論 | 觸發被否決 | ✓ 結論不變 |

## §8 結論

1. **語義＋方向能力雙統一不改 RL 層結論**：在同一起跑線（target-state 三態）上，RL 重訓後仍收斂到 FLAT 點質量（s42 best）或數天破產的極少交易（其餘全臂），mean ≈ 0 與 v1 同量級。L-AA01（語義換裝不改根因 A）從「離線可學性」延伸到「PPO 全訓練管線」層面二度成立。
2. **v1 分解主張在 v2 座標下不動**：資訊差（(b)−(d)：+170.67 → gross +0.55）仍為全部缺口；學習差 ≈ 0；FLAT ≈ 成本座標下的最優反應。
3. **唯一的字面 Go 訊號被歸因否決**：keep-prev τ=0.60 正帶 = bull-beta 抱倉假象（輸 always-long、shift-null p=0.185、v1 FLAT 版同帶 −0.449）。**mcts_oracle 結案結論維持；無新 campaign 立案依據。**
4. **方向能力軸新知識**：oracle 空方貢獻 ~50%，但觀測訊號端空方 gross 增量 ≈ 0——三態能力對「理論極限」重要、對「可觀測 edge」無關緊要；long-only handicap 不是 v1 RL 失敗的原因。
5. **方法學資產／教訓（L-RD-V2）**：
   - keep-prev/hold 型 fallback 的正讀數**必配 always-long + circular-shift null 雙對照**（beta 假象偵測），FLAT-fallback 與 keep-prev 不可直接互比。
   - eval 片段虛高第三度重現（c′ best Sharpe 6.46 → 全段 1.1 天破產）：**任何 checkpoint 宣稱必附全段 mode="eval" 重放**。
   - `save_final_model` flag 修正 L-MO11 式縫隙；現行 cache 與現行 code 分歧時**在 worktree 內重生、不覆寫主 repo 歷史 cache**。

## 產出

- `reward_dist_5arm_v2_{summary,msp,bootstrap}.tsv`（引用數字以 TSV 為準）
- `reward_dist_5arm_v2_hist.png`；`reward_dist_v2_step_series.npz`
- 工具（已 commit）：`tools/mcts_oracle/reward_dist_replay_v2.py`、`tools/mcts_oracle/target_state_dump.py`；env/mask/broker/feedback flag-gated 變更（`4ee7d76`）；configs（`1d5710f`）
- 訓練 checkpoints：`saved_models/ts_a_s{42,0,123}/`、`saved_models/ts_c_aux/`（worktree；含 best+final）；dump TSV 於 session scratchpad `v2_dumps/`
- worktree 內重生 cache：`Datas/BTCUSDT_1min_v3_mtf.npy`（4,044,629×106，本地檔，主 repo 未動）
