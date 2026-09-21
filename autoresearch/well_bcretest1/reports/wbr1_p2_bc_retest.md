# wbr1 P2 — 修儀器重測 BC：隨機起點 reset × 轉換層 recall / precision@n（demo he_d1W60_n3_c40，F3，seed 42）

> spec `design.md` §P2（凍結 217d77a）。工程 `run.random_episode_start` / `run.min_episode_len`（9ed6411，flag-gated 預設 False；smoke：關時新舊程式碼 500 步 rollout SHA-256 逐 bit相同、開時 10 次 reset 落 10 個不同 50k 區間、valid env 不動、seed 可重現）。量測 `s6b_transition_timing.py` 擴充（170e331）。訓練 1 次 3M 步（`wbr1_p2_demohen3c40_F3_s42_rs`，配方 = `btcusdt_1min_s5.yaml` + 6b demo，只開隨機起點、`min_episode_len` 50k；2 h 20 min，無並行）。零 frozen。
> 符號：X = 觀測、φ = v5、a_t = 教材 target-state 動作、π = BC+PPO policy；克隆讀數 = 六類轉換（F→L/F→S/L→S/S→L/L→F/S→F）±n bar 同類配對的 recall / precision；**chance@n** = Σ_k n_k·(1−e^{−λ_k(2n+1)}) / Σ n_k（λ_k = π 該類轉換每 bar 頻率）；null = π 狀態序列 circular shift（≥ 1 日）20 抽 p95；ρ = recall / chance。

## 0. 儀器
- 起點：`t0 ~ U[20, N−50k]`（env `np_random`，seed 42）；訓練期間實際起點分佈見 smoke（10 抽落 bins 2–29 / 35）。
- 量測窗：train 10 個 50k-bar 隨機窗（rng 0，排除起點前 20k；起點 48k–1.46M）+ `train_front`（固定起點前 50k，= L-S6B-03 儀器）+ valid 全段；π 在每窗由空倉起跑（`reset(options={"episode_start": t0})`）。
- 對照：同儀器重算 L-S6B-03 固定起點臂（`ref_final` / `ref_best983k`）。
- 經濟：`s4_arm_replay`（replay_1x、taker 7 bps/side）梯 18 顆 ckpt + best / final；三口徑並列（feedback_selection_convention）。
- **口徑更正**：eval env `initial_balance` = 10,000；Best-artifact 檔名的 `total_assets 2955.8` = **−70 %**（未觸 20 % 破產線），ref 的 `1999.8` = 破產。

## 1. 轉換層主表（recall@3；n = 0 / 10 同形，見 TSV）
| ckpt | 起點 | train_front：agree / recall@3 / ρ | train 10 窗 ρ 中位（min–max） | 窗 > null p95 | valid ρ | π 轉換/日（demo 19.9） |
|---|---|---|---|---|---|---|
| ref_best983k | 固定 | **0.896 / 0.599 / 25.8** | 1.02（0.69–**4.61**\*） | 3/10 | 0.89 | 48.5 |
| ref_final | 固定 | 0.660 / 0.294 / 11.4 | 1.06（0.69–1.59） | 2/10 | 1.16 | 36.8 |
| **rs_final** | 隨機 | **0.421 / 0.089 / 1.67**（19k bars 破產） | **1.06（0.73–1.28）** | 2/10 | 0.88 | 54.0 |
| rs_ck983k | 隨機 | 0.367 / 0.032 / 0.94 | 0.90（0.59–1.39） | 1/10 | 1.09 | 41.6 |
| rs_best1310k | 隨機 | 0.309 / 0.006 / 0.60 | 0.78（0–1.70） | 0/10 | 1.11 | **7.0** |

\* w0 起點 48k = 固定起點記憶的尾巴（agree 0.62）。precision@3 / chance 0.6–1.6 同形；配對延遲提前 45 % / 準時 10–14 % / 延後 39–50 %（無相位結構）；多餘轉換/日 = π 轉換/日 − 配對 ≈ π 轉換/日（配對 < 5 %）。逐 bar 一致率（輔助）：rs 0.31–0.57、ref 主體 0.29–0.43。

## 2. 經濟（valid，replay_1x taker；三口徑）
| 口徑 | rs（隨機起點） | ref（固定起點） |
|---|---|---|
| Best-artifact | **−60.6 bps/day、180.4 天、未破產**（= ladder-argmax ck1310720） | −406.0、36.5 天、破產 |
| ladder-argmax | −60.6（ck1310720） | **−63.8**（ck163840、180.4 天、未破產） |
| ladder median net / 總損益 / cover | −344 / −15,012 bps / 43.6 天 | −304 / −15,566 bps / 53.1 天 |
| 破產 | 17/18 | 17/18 |
| gross（10 窗中位 vs demo 992 bps/day） | 8–27 | 9–16 |
| gross 段內 / 段外（10 窗中位） | +53～+98 / −43～−89 | +13～+37 / −26～−27 |

Best-artifact 口徑下 rs 看起來「改善 6.7×」，但 ladder-argmax 與 median 口徑下兩臂同一條線（−60.6 vs −63.8；總損益 −15.0k vs −15.6k = L-AU1-01 破產下限）。**隨機起點對經濟面零效果**，Best-artifact 差異 = ref 的 Best 選到破產 ckpt（選擇假象，L-S2-04 (b) 同類）。rs_best1310k 是「久抱少動」型（7 轉換/日、中位持倉 34 bar、valid active 0.95、gross +0.7 bps/day）——與 ref ladder-argmax ck163840 同類，不歸因於隨機起點。

## 3. 凍結預測對照
| 預測 | 結果 |
|---|---|
| P2-1 train 主體 recall@3 ≤ 2× chance；valid ≤ 2× | **✓（強）**：三顆 rs ckpt 10 窗中位 ρ 0.78–1.06、valid 0.88–1.11；> null p95 ≤ 2/10；升級條件（≥ 5× ∧ valid ≥ 2×）遠未觸及 |
| P2-2 起點區塊一致率 0.97+ → < 0.7 | **✓**：0.896 / 0.660 → 0.31–0.42；ρ 25.8 / 11.4 → 0.6–1.7 |
| P2-3 π 轉換/日 ≥ 1.5× demo；段外 gross 負 | **部分 ✗**：final / ck983k 2.1–2.7× ✓、**best1310k 0.35×**（久抱型）；段外 gross 10 窗中位全負 ✓ |

## 4. 判讀
1. **「克隆率 0.99」的最後一塊收掉**：固定起點下 π 學到的是 π(a | t)（t = episode 步數，起點固定時 t 是 obs 的隱藏索引），ρ 25.8 全在前 50k bars；起點隨機化後 t 不可辨識，ρ 回到 1。L-S5-03 / L-S6B-02 的「教得會」最終讀法 = **背得起、學不會**。
2. **這是 P1 的必然後果**：P1 給 I(Y_entry ; φ(X)) ≈ I(Y_entry ; vol)；教材轉換 a_t 是 Y 的函數 → π(a | φ(X)) 能學到的只有 P(a | vol)，即「轉換率隨 vol 起伏但時點與教材無關」——ρ ≈ 1、精度 ≈ chance、配對延遲無相位，正是這個式子的實測樣子。條件 1（I(Y;X) > 0）不成立時，儀器修正只把條件 2 的假讀數歸零，不會出現新的克隆能力。
3. **經濟面不動**：三口徑並列後 rs = ref；密度 / 破產迴路 / 總損益下限（L-AU1-01）全部復現。隨機起點是正確的儀器（應設為 6b 家族 BC 訓練的預設），但它不是載體。
4. **對「換 obs（raw）重測 BC」**：P1 + supp-2 已證 raw 視窗對 Y_6b 無增量（丟掉的微結構形狀與 Y_6b 無關），不開 raw-obs 臂。
5. **不再投訓練算力於 6b 教材的 BC**：re-test 的三個可動旋鈕（起點、obs、BC 權重）中前兩個已量畢為零，第三個（bc_weight）在 audit1 已證 18/22 臂 clip 空轉。

## 5. 判定
`decision = GateFail`（P2-1 ✓、P2-2 ✓、P2-3 部分 ✗；經濟三口徑不動）。儀器產出：`run.random_episode_start`（建議 6b/S5 家族後續 BC 訓練預設開）、`s6b_transition_timing --train-windows`（克隆率標準儀）。→ STOP 等裁決 P3。

TSV：`wbr1_p2_transition.tsv` / `_econ.tsv`（5 ckpt × 12 段 × 7 n）、`wbr1_p2_replay.tsv`（best/final valid+train + 18 ckpt × argmax/hyst）。
