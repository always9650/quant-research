# Stage 3 — distill-then-finetune 裁決報告：Phase 1 驗證揪出 Stage 1 儀器 lookahead bug，B2 撤銷部署候選，主線無對象結案

> 前作：[stage2_dqfd_cell1515.md](stage2_dqfd_cell1515.md)（G1 結案 + Addendum）、
> [stage2b_anneal2x.md](stage2b_anneal2x.md)（時程軸關閉 L-S2-05）。
> 執行：2026-08-18，worktree `s3-distill-finetune`。
> 讀數 TSV：[stage3_results.tsv](stage3_results.tsv)（凍結 vs 修正對照全表）＋
> [dh_exec_probe_fixed.tsv](dh_exec_probe_fixed.tsv) / [dh_ce_probe_fixed.tsv](dh_ce_probe_fixed.tsv)。
> bug 驗證腳本：[stage3_scripts/verify_lookahead_bug.py](stage3_scripts/verify_lookahead_bug.py)（三斷言全過）。

## TL;DR

**Stage 3 Phase 1 的預登記標籤自洽驗證（§C「標籤重放 net ≈ Stage 1 B2 行為」）揪出
Stage 1 儀器鏈的 15 天 lookahead bug**：`dh_ce_probe.build_features` 的 `close_time`
比特徵實際 bar 早 1440 根 15min bar（15 天）——下游 GBDT 在決策點 t 實際使用
**t+15 天的未來特徵**。修正後重測：

| fold | B2（τ0.6）凍結讀數 | **B2 修正後** | always-long |
|---|---|---|---|
| F1 | +8.4 | **−96.4** | +25.6 |
| F2 | +46.1 | **−27.1** | +67.1 |
| F3 | **+81.68**（gate PASS） | **−55.3** | +28.5 |
| F4 | **+82.59**（gate PASS） | **−23.2** | +21.7 |

（net bps/day @1×，1min replay_1x taker 7bps/side，儀器同 Stage 1；argmax 臂 −396～−514。）

**四 folds 全負、全輸 always-long、落在 placebo 成本地板附近 → Stage 1.5b
「監督可捕捉通道」不存在，B2 撤銷 saga 部署候選資格。** Stage 3 主線（蒸餾 B2 +
KL 錨 fine-tune）失去 teacher，依結案條款「無實驗對象」中止：Phase 1 蒸餾未執行、
Phase 2 訓練未開、Phase 3/4 無分析對象。已交付的 flag-gated 基建（reward 幾何修復
`raw_pnl_dense`、`MaskablePPOWithKL`、蒸餾工具鏈、17 項 smoke 全過）入庫預設關，
供未來若有真 teacher 時重用。

## §1 bug 解剖

位置（修復前）：`tools/mcts_oracle/dh_ce_probe.py:build_features`。

```
_, X, feat = build_v5(df_tf)                    # V5 processor 剔 warmup → X 比 df_tf 短 1440 列
out = pd.DataFrame(X, columns=feat)             # RangeIndex 0..N-1441
out.insert(0, "close_time", df_tf["Date"] + Δ)  # ← 從未剔除的 df_tf 依 index 對齊：
                                                #    特徵列 k（實際 bar k+1440）標成 bar k 的 close
```

後果：feats 表每列的 `close_time` 比該列特徵的實際時間**早 15 天**（Δ15；其他 TF
為 1440 根該 TF bar——Δ1=1 天、Δ60=60 天）。`merge_asof(..., direction="backward")`
之後，決策點 t 取到的「最後一根已完成 bar」實為 **t+15 天的 bar**。

洩漏變現機制：v5 特徵含 `MS_Return_1440`（1440-bar 視窗）。在 t+15d 該欄 =
(t, t+15d) 的 log return——**正是決策點 t 之後 15 天的未來報酬**。方向分類器據此
做多「未來 15 天上漲」的時段，τ0.6 遲滯把持倉拉長到數小時～天級直接收割 drift
→ 憑空製造 +82 bps/day 與 4/4 folds 正讀數。

驗證鏈（[verify_lookahead_bug.py](stage3_scripts/verify_lookahead_bug.py)，全過）：
1. build_v5 頭端剔 warmup 1440 列（X 首列 = 2017-09-01 bar，非 2017-08-17）；
2. `BTCUSDT_15min_v5.npy` cache（Stage 2 RL obs）與 build_v5 特徵逐列吻合 →
   **cache 對齊正確、RL 管線乾淨**；污染僅在 feats 表的 close_time 標記；
3. 修復後 close_time == cache bar close 逐列同格。

修復：close_time 取剔除後尾段（`df_tf["Date"].iloc[n_trim:] + Δ`），附
`close_v5 == df_tf.Close[n_trim:]` 對齊 assert 常駐防回歸。

### 發現路徑（記錄，因其正是預登記紀律的勝利）

Stage 3 §C 預登記驗證「B2 標籤重放 net ≈ Stage 1 B2 行為（同代碼路徑自洽）」：
首輪 block-grid 標籤快照重放 +43.0 vs 直接執行 +62.5（−31%）觸發 assert →
追查 block 網格 vs cache 網格對齊 → 發現 feats 表 close_time 整體錯位。
若無此自洽驗證，蒸餾會靜默地在污染標籤上進行。

## §2 修正後讀數（全部 TSV 在案）

**P&L 直測**（[dh_exec_probe_fixed.tsv](dh_exec_probe_fixed.tsv)；唯一合法 gate，L-DH01）：
上表。τ0.6 四 folds 全負且全輸 AL；argmax −396～−514。trades 形態亦變
（694–1278 vs 凍結 277–864）——連「慢速遲滯持有」的形態都是洩漏產物。
對照 Stage 1 placebo 成本地板 ≈ −80：修正後 B2 落在同一水平 → **訊號 ≈ 0**。

**可學性 CE**（[dh_ce_probe_fixed.tsv](dh_ce_probe_fixed.tsv)；輔助讀數）：
aucD 0.522–0.543（hit 51.4–53.2%）、aucT 0.581–0.656。有趣的方向差：修正後 CE
**高於**污染版（污染特徵與「數小時 oracle 方向」幾乎無關 → CE 被稀釋；P&L 卻被
15 天 drift 灌爆）——兩儀器污染方向相反，Stage 1 的開戰 gate 恰好經由 P&L 側的
洩漏通過。修正後讀數回歸 saga 家族型態：統計上非零（binomial p<0.05）、
經濟上遠低於 14bps 回合成本需求 = 「統計活、經濟死」（L-XT01 nowcast 族 +
OHLCV 複合天花板 ~0.06 一致）。

## §3 影響面盤點

| 產物 | 狀態 | 依據 |
|---|---|---|
| Stage 1 premium map（`dh_grid_scan`，DP oracle） | **成立** | 純 DP，無特徵；oracle premium +1,790 本就是上帝視角 |
| Stage 1.5 `dh_ce_probe` 全 grid AUC | **污染作廢** | build_features 錯位；修正後 (15,15) 讀數見 §2 |
| Stage 1.5b `dh_exec_probe` 全 grid（含 B2） | **污染作廢** | 同上；修正後 (15,15) 四 folds 全負 |
| `dh_exec_robustness` 分類器臂（delay/jitter） | 污染作廢 | import 同函式；「delay15 反而更好」異象 = 15 天級洩漏對 15 分鐘延遲無感，指紋吻合 |
| `dh_exec_robustness` placebo 臂 | 成立 | 亂翻軌跡量成本地板，不經特徵 |
| Stage 2/2b RL 訓練與重放（A0/A1 全部讀數） | **乾淨** | obs = cache npy（驗證 2）；demo = DP；σ̂ = cache 管線；`s2_arm_replay` 僅 import 乾淨函式 |
| Stage 2 「fold-win 0/8（輸 B2）」裁決 | **重定性** | B2 標尺是幻影；正確表述 = RL 與監督執行器**皆負、皆輸 AL**（RL 的負讀數獨立成立） |
| R-S2-A1F3 = 選擇偏差實證（Addendum） | 成立 | 不依賴 B2 |
| L-S2-01～05（demo forcing 無貢獻、時程軸關閉等） | 成立 | 均不依賴 B2 數值 |
| prefilter_* / oracle_mi_tf 系工具 | 乾淨 | 各自用 processor 輸出自帶 Date（抽查確認） |
| test 2022+ 凍結 | 不受影響 | 污染僅及 dev 段儀器 |

## §4 Stage 3 各 Phase 處置

| Phase | 預定內容 | 處置 |
|---|---|---|
| 1 | B2 標籤 + BC 蒸餾 | 標籤工具首輪執行即揪出 bug；修正後 teacher 全負 → **蒸餾中止**（蒸餾負 teacher 無意義） |
| 2 | π₀ + KL 錨 PPO fine-tune | 未開訓（無 π₀）；`raw_pnl_dense` + `MaskablePPOWithKL` + config 以 flag-gated 預設關入庫 |
| 3 | reward/梯度動力學分析 | 無 run 可析；儀表已預埋（`train/kl_to_init`、`grad_norm`、`adv_mean/std` TB 記錄） |
| 4 | bankruptcy penalty 平滑化條件輪 | 觸發條件無從評估 → 「無實驗對象」跳過 |

交付基建（全 flag-gated 預設關，`test_s3_smoke.py` 17/17 過）：
`modules/feedback/raw_pnl_dense.py`（Δlog PV 逐 bar，telescoping 驗證）、
`modules/maskable_ppo_with_kl.py`（π₀ warm-start + 凍結錨 KL、β 下限 0.02 守衛、
互斥守衛）、`configs/btcusdt_15min_s3.yaml`（bankruptcy_threshold 0、ent_coef 0.01、
save_final_model true）、`tools/mcts_oracle/s3_make_b2_labels.py`（cache-grid teacher
重執行 + 凍結重現 assert——揪出 bug 的儀器）、`tools/mcts_oracle/s3_distill.py`
（teacher-forced BC，未執行）。

## §5 預登記預測對照（§H，先押後對答案）

| # | 預測 | 實測 | 判定 |
|---|---|---|---|
| P1 | 蒸餾達標（agreement ≥90%、重放 ≥0.8×B2） | 未達執行——標籤生成階段的自洽驗證揪出 teacher 本身是洩漏幻影 | 無從評分（前提消滅） |
| P2 | fine-tune 增量 ≤0（RL 殘差不存在） | 未跑；但「RL 殘差」的比較基準（B2 正讀數）已不存在 | 無從評分 |
| P3 | threshold 0 + Δlog(PV) 無梯度爆炸 | 未跑（機制 smoke 通過，量產未驗） | 無從評分 |
| P4 | Phase 4 不觸發 | 形式上成立（無 run 自然無觸發），無資訊量 | — |

## §6 裁決與後續

1. **B2 撤銷部署候選**。saga 部署候選回到 R-CT01（首選）/ R-DC01（備援）
   ——兩者屬 gbdt saga 監督鏈，與本 bug 儀器鏈無關。
2. **oracle_tolerance campaign 的裁決鏈重寫**：Stage 1.5/1.5b「監督可捕捉、
   容錯充分」不成立；Stage 2 開戰依據（交叉區）為洩漏假象。campaign 最終定性
   ＝「(Δ,h) 容錯軸上 oracle premium 存在（DP 真值）但監督不可捕捉」——與
   saga 根因 A（observation 缺訊號）、L-LR01（監督鏈四面圍死）合流。
3. Stage 2/2b 的 RL 負結論**獨立成立**（乾淨儀器）：15MIN env + demo forcing +
   reward 工程在此資產上仍是放血終態。RL 軸維持關閉。
4. Stage 3 主線記「無實驗對象」結案；本輪唯一前進 = 儀器修復 + 裁決鏈糾偏。
5. 後續方向（依用戶裁決，不自啟）：(a) 全案維持關閉——監督與 RL 在 BTC 1min/15min
   執行域均無淨正通道，觀測模態外移（L-MG01 路徑）仍是唯一開放前沿；
   (b) 若重開 (Δ,h) 軸，dh_ce/exec 全 grid 需以修正管線重掃（成本 ~2hr）——
   但 (15,15) 修正後讀數不支持樂觀先驗。

## §7 Addendum（2026-08-19）——修正管線全 grid 重掃 + 15min 原生網格對照（用戶裁決選項 (b)）

> 範圍與 Stage 1 原掃描逐 cell 同構：Δ∈{1,5,15,60,240} × h∈{Δ,15,60,240,1440}
> （19 cells）× F1–F4 × τ∈{0.0,0.6}；儀器/會計不變，唯一差異 = close_time 對齊修復。
> TSV：[dh_exec_probe_fixed.tsv](dh_exec_probe_fixed.tsv)（152 列，覆蓋 §2 的 8 列版）、
> [dh_ce_probe_fixed.tsv](dh_ce_probe_fixed.tsv)（76 列）、
> [stage3_b2_cachegrid.tsv](stage3_b2_cachegrid.tsv)（15min 網格 B2 對照）。

### 7.1 P&L 直測全 grid：**econ gate 0/152**（凍結版 5 PASS 全數消失）

| 量 | 凍結（污染） | **修正後** |
|---|---|---|
| 正 net 列 | 44/152 | 22/152 |
| econ gate PASS | 5（F2 Δ5h5、F3 Δ5h15、F4 Δ5h5、**F3/F4 Δ15h15** 全 τ0.6） | **0** |

修正後 22 個正 net 列的死法分佈：幾乎全為 **h1440 長持有 cells**（少 trades、搭
2020–21 牛市 beta）——輸 always-long、shift-null p>0.05、或單月集中度 >0.5
（多列 conc>1，單月貢獻超過總和 = 典型 beta 殘餘）。最接近的落選者
**F4 Δ240 h240 τ0.6：+46.9、p=0.04、conc 0.5029**（差 0.003 觸線）——且為單
fold 孤立尖峰（F3 同 cell +1.3、鄰點 h1440 為負），依 L-S2-04 精神即使過線也不
構成「帶」。**(Δ,h) 容錯軸的監督可捕捉宣稱在修正儀器上完備性關閉。**

### 7.2 15min wall-clock 原生網格（用戶指令補測）：判決不變

Stage 1 儀器的決策格 = universe 1min index 每 15 根一塊，與 env/部署座標
（wall-clock 15min bar、1min close 計價）不同。以 `s3_make_b2_labels.py` 在
cache 網格原生重執行 B2（決策 = 每根 15min bar close、特徵 = 該 bar 完成時點、
`s2_arm_replay` 同座標 judge）：

| fold | valid @cache-grid | valid @block-grid（§2） | AL | train（in-sample） |
|---|---|---|---|---|
| F1 | −97.8 | −96.4 | +25.6 | +810.5（11,107 tr） |
| F2 | −30.7 | −27.1 | +67.1 | +628.5 |
| F3 | −37.8 | −55.3 | +28.5 | +650.9 |
| F4 | −23.2 | −23.2 | +21.7 | +446.8 |

網格切換不改變結局（F3 稍好仍深負）；train +447~+811 → valid 全負的斷崖 =
**純 in-sample 過擬合，無可轉移訊號**——即使 Phase 1 蒸餾照跑，π₀ 學到的也是
這個過擬合行為，驗收（valid ≥0.8×B2）注定失敗。形態註記：修正特徵下 τ0.6
遲滯 flat_share=0（永遠持倉、L/S ~57/43）——「高把握才動」已退化為近隨機翻轉。

### 7.3 CE 全 grid：learn_gate 71/76「PASS」——再證 L-DH01 不可作 gate

修正後 aucD 隨 h 單調飆升（h1440：0.87–0.94、hit 0.81–0.85；Δ1 h60 aucD 0.94），
learn_gate 71/76 形式通過（凍結版 60/76）。這是 L-DH01 早已定性的
**postdiction 結構**：長持有 target 的方向可從其已騎過的 trailing 趨勢回望推斷，
統計可判別 ≠ 經濟可捕捉——同 grid 的 P&L 直測 0/152。CE 儀器維持「輔助讀數、
不作 gate」地位；兩儀器對照本身即是 L-DH01 的完備版證據。

### 7.4 結論

修正管線下 (Δ,h)×τ 全 grid 無任何監督可捕捉通道；Stage 1「交叉區」為洩漏
唯一產物；B2 撤銷部署候選的裁決由單 cell 升級為**全 grid 完備性關閉**。
oracle premium map（純 DP）仍成立——premium 存在但監督不可捕捉，與根因 A
（observation 缺訊號）終局一致。

## Lessons

- **L-S3-01（儀器對齊紅線）**：任何「processor 輸出 + 時間欄再插入」的特徵表
  必須以 processor 輸出**自帶的時間欄**為準（oracle_mi_tf 慣例），或附
  頭端剔除對齊 assert（本修復內建）；`merge_asof` 型儀器上線前必跑
  「特徵值 vs 可信網格（cache npy）逐列吻合」驗證。pandas `insert` 的
  RangeIndex 靜默對齊是本 bug 的直接載體——長度不等時不 raise、直接截斷。
- **L-S3-02（好讀數的洩漏審計義務）**：與 saga 家族史矛盾的突然正讀數
  （19 輪監督全滅後出現 4/4 folds 正、+82 bps/day）應在**開戰前**先過洩漏審計，
  而非在兩個 Stage（~20hr 訓練 + 兩輪報告）之後由下游自洽驗證偶然揪出。
  可操作判準：(i) delay/jitter 不敏感（本案 delay15 反而更好）是尺度失配的
  洩漏指紋；(ii) CE 與 P&L 讀數方向背離（統計弱、經濟強）提示 P&L 側有
  非方向資訊通道；(iii) 特徵含「視窗 ≥ 決策-執行尺度差」的長視窗欄位時，
  對齊錯位的變現半徑巨大。
- **L-S3-03（自洽驗證的價值）**：Phase 1 預登記的「標籤重放 ≈ 凍結行為」
  同代碼路徑自洽 assert 是本 bug 的唯一攔截點——蒸餾/模仿類管線的
  teacher 重放驗證不可省略。

## 產出

- 修復：`tools/mcts_oracle/dh_ce_probe.py`（close_time 對齊 + 常駐 assert）
- 重測：[dh_exec_probe_fixed.tsv](dh_exec_probe_fixed.tsv)（8 列）、
  [dh_ce_probe_fixed.tsv](dh_ce_probe_fixed.tsv)（4 列）、
  [stage3_results.tsv](stage3_results.tsv)（凍結 vs 修正對照 16 列）
- 驗證：[stage3_scripts/verify_lookahead_bug.py](stage3_scripts/verify_lookahead_bug.py)
- 基建（flag-gated 預設關）：見 §4；smoke `tools/mcts_oracle/test_s3_smoke.py` 17/17
- 凍結 TSV（dh_exec_probe.tsv / dh_ce_probe.tsv）**保留不改**（歷史紀錄），
  一切引用以 `_fixed` 版為準
