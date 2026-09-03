# §A — 規則出場參數 replay sweep（零訓練；進場規則不動；雙報 taker/maker）

**執行：2026-09-03 ｜ spec：[PROMPT_rule_exit_regime.md](../PROMPT_rule_exit_regime.md) §0/§A/§S2
（預註冊 958fadc）｜ 工具 `tools/mcts_oracle/rule_exit_sweep.py`（複用 `s6_ta_scanner` 掃描函式與
`dh_constrained_dp.replay_1x`）｜ 零訓練；frozen test 未觸（F1–F4 valid 全 < 2022-01-01，載入 assert）；
逐列 [rule_exit_sweep.tsv](rule_exit_sweep.tsv)（577 列）、彙總
[rule_exit_sweep_summary.tsv](rule_exit_sweep_summary.tsv)（70 列 = 35 格點 × 2 成本）、自檢
[rule_exit_sweep_selfcheck.tsv](rule_exit_sweep_selfcheck.tsv)。**

**紅線聲明**：_mfx 臂（future-defined 出場）未進 sweep；僅於 §5 引用 `stage6_g0g1.tsv` 既有列作對照。

陳述標示：〔S〕spec 凍結／〔E〕執行中發現／〔I〕執行者推論。

**一句話總結：35 格點 × 4 折 valid，taker 口徑 pooled valid 全負（35/35），無任一格點 4/4 folds 正
（含 maker）；出場參數方向在通道族兌現（donch M↑、zz kz↑ → 越不負）但在 K 線族反向
（W_exit 縮短反而更負，base W300 即最不負）。判準「pooled>0 且 4/4」0/70 觸發 → 無呈報候選。**

## 1. 儀器記錄（判準未動）

- 〔S〕儀器自檢：8 base 臂 × 8 fold/split，base 參數 targets 與 `Datas/s6_ta_targets_*.parquet` 逐 bar
  相等（assert 全過），base net0@taker 與 `stage6_g0g1.tsv` 對應列相等 **64/64**（±0.1 bps）。
- 〔E〕A0 退化推論兌現：donch M=N 與 M=2N targets 於 8/8 fold-split 完全相同（`*_degeneracy_check`
  value=1.0），即 M ≥ N 退化為純翻倉。
- 〔E〕儀器事件（同 S1）：worktree 內 `uv run` 自建缺 pyarrow venv → 首跑 ImportError；改主 repo venv
  重跑，程式碼未改。
- 〔S〕會計：`replay_1x` 1× 單利、段末平倉 leg、taker 7bp/leg（主）／maker 3.5bp/leg（補遺 2）。
  pooled valid = F1–F4 valid net 之和。

## 2. 彙總表（pooled valid，bps；pos_folds = 4 折 valid 中 net>0 折數）

| 格點 | 出場參數 | taker pooled | taker pos | maker pooled | maker pos | valid win | med len | F3 train taker |
|---|---|---|---|---|---|---|---|---|
| donch_N20 M=5 (N/4) | 半通道 | −60,833 | 0 | −43,823 | 0 | .263 | 165 | −106,814 |
| donch_N20 M=10 (N/2) **base** | | −58,228 | 0 | −44,172 | 0 | .259 | 300 | −92,496 |
| donch_N20 M=20 (N) ≡ 2N | | −48,868 | 0 | −38,011 | 0 | .284 | 525 | −70,404 |
| donch_N55 M=13 (N/4) | | −33,888 | 0 | −26,699 | 0 | .286 | 382 | −50,692 |
| donch_N55 M=27 (N/2) **base** | | −25,308 | 0 | −19,617 | 0 | .308 | 735 | −29,725 |
| donch_N55 M=55 (N) ≡ 2N | | −22,468 | 0 | −18,156 | 1 | .317 | 1312 | −5,766 |
| zz kz=2（聯合） | 反轉閾 | −37,893 | 0 | −15,556 | 1 | .317 | 255 | −92,248 |
| zz kz=3 **base** | | −27,396 | 0 | −15,244 | 0 | .312 | 480 | −59,433 |
| zz kz=4（聯合） | | −5,727 | 1 | **+1,938** | 2 | .321 | 776 | −28,005 |
| zz kz=6（聯合） | | −4,339 | 1 | −272 | 1 | .341 | 1320 | +12,757 |
| zz kz3 + exit 1.0（純出場） | 回撤平倉 | −34,119 | 0 | −21,967 | 0 | .271 | 90 | −63,018 |
| zz kz3 + exit 1.5 | | −28,210 | 0 | −16,058 | 0 | .285 | 161 | −68,840 |
| zz kz3 + exit 2.0 | | −28,831 | 0 | −16,679 | 0 | .306 | 247 | −68,004 |
| hammer W60 | timeout | −9,740 | 0 | −3,650 | 0 | .414 | 60 | −17,851 |
| hammer W120 | | −12,457 | 0 | −6,689 | 0 | .443 | 120 | −9,800 |
| hammer W300 **base** | | −5,541 | 1 | −396 | 2 | .483 | 300 | +2,221 |
| hammer W600 | | −8,316 | 1 | −3,668 | 2 | .512 | 600 | −2,269 |
| engulf W60 | | −22,398 | 0 | −12,843 | 0 | .361 | 60 | −35,346 |
| engulf W120 | | −22,071 | 0 | −13,272 | 0 | .419 | 120 | −31,524 |
| engulf W300 **base** | | −16,870 | 0 | −9,233 | 0 | .481 | 300 | −18,517 |
| engulf W600 | | −15,301 | 0 | −8,791 | 1 | .516 | 600 | −14,389 |
| invham W60 | | −8,935 | 0 | −3,643 | 1 | .409 | 60 | −15,442 |
| invham W120 | | −10,379 | 0 | −5,353 | 1 | .440 | 120 | −14,084 |
| invham W300 **base** | | −4,749 | 2 | −87 | 2 | .476 | 300 | −5,658 |
| invham W600 | | −6,366 | 1 | −2,124 | 1 | .528 | 600 | −2,464 |
| sr_breakout_1h eb10 | timeout | −29,268 | 0 | −13,007 | 2 | .343 | 270 | −111,901 |
| sr_breakout_1h eb20 **base** | | −22,242 | 0 | −6,646 | 2 | .337 | 270 | −110,498 |
| sr_breakout_1h eb40 | | −26,372 | 0 | −10,972 | 2 | .335 | 270 | −117,079 |
| sr_breakout_1h eb80 | | −24,837 | 0 | −9,486 | 2 | .334 | 270 | −120,256 |
| sr_bounce_4h eb10 | | −17,125 | 2 | −11,210 | 2 | .370 | 480 | −22,244 |
| sr_bounce_4h eb20 **base** | | −19,768 | 1 | −13,930 | 2 | .363 | 480 | −25,624 |
| sr_bounce_4h eb40 | | −16,493 | 1 | −10,662 | 2 | .364 | 480 | −18,118 |
| sr_bounce_4h eb80 | | −16,037 | 1 | −10,213 | 2 | .364 | 480 | −18,635 |

**唯一 pooled 正值 = zz kz=4 maker +1,938 bps（2/4 折；taker −5,727）。**〔E〕

## 3. 按家族讀數

- 〔E〕**donch**：M 單調——越寬越不負（N20 −60.8k→−58.2k→−48.9k；N55 −33.9k→−25.3k→−22.5k），
  但最寬（純翻倉）仍 4/4 折負（taker）。N55 M=N 在 F3 train −5.8k、maker +562，valid 不轉移（maker
  1/4 折）。
- 〔E〕**zz（聯合 kz）**：kz↑ 單調改善（−37.9k→−27.4k→−5.7k→−4.3k）＝交易數縮減（legs↓）而非
  edge；kz=6 F3 train +12.8k 但 valid 1/4 折。**純出場 overlay 三格全劣於 base**（−28.2k~−34.1k vs
  −27.4k）：提早回撤平倉砍掉長尾贏家（與 S1 ρ>0 一致）。
- 〔E〕**K 線族**：**W_exit 縮短反而更負**（hammer W60 −9.7k vs W300 −5.5k；engulf −22.4k vs −16.9k；
  invham −8.9k vs −4.7k），W600 略劣或持平於 W300。base W300 為三臂 taker 最不負格點。
- 〔E〕**sr**：exit_bars 對 sr_breakout 幾乎不動（96.5% 翻倉，timeout 不 binding；四格 −22k~−29k）；
  sr_bounce 略有影響（eb10 −17.1k 為 2/4 折正、eb20 −19.8k），量級皆在 base 附近。
- 〔E〕**maker 口徑**（補遺 2）：整體抬升約 30–60%，個別折翻正散布多族（sr_breakout 2/4、hammer/
  invham W300 2/4、zz kz4 2/4、sr_bounce 2/4），**無任何格點 4/4**；唯一 pooled 正為 zz kz4。

## 4. 逐預測裁決

| 預測（凍結） | 裁決 |
|---|---|
| **P-A-1** 方向兌現（通道族越長越不負、K 線族越短越不負）；pooled valid net@taker 8/8 base 臂全格點 ≤0 | **部分兌現**：通道族 ✓（donch/zz 單調）；**K 線族 ✗（反向：越短越負）**；pooled taker 全格點 ≤0 ✓（35/35） |
| **P-A-2** maker 僅 hammer 類可能翻正個別 fold；無臂 4/4 folds 正 | **部分兌現**：無 4/4 ✓（0/70）；「僅 hammer 類」✗——sr_breakout/sr_bounce/zz kz4/invham 亦各有 2/4 折 maker 正 |

## 5. _mfx 對照（不重跑，引用 `stage6_g0g1.tsv`；future-defined，非可執行）
F3 train net0：donch_N20_mfx −9.6k / N55_mfx +37.6k / engulf_mfx +22.3k / hammer_mfx +32.4k /
invham_mfx +20.9k。與本輪最佳可執行格點（donch_N55 M=N −5.8k、hammer W300 +2.2k）差距 +20k~+40k
＝ L-XO01 未來出場資訊價值同構，任何可執行出場參數皆無法逼近。

## 6. 執行者推論〔I〕

1. **K 線族反向的機制**（A0 §0.1 已預示）：問答輪「短單贏」的短單 97–99% 是**翻倉單**（反向事件
   提早結束），非 timeout 提前；縮短 W_exit 只截斷 timeout 段（65–73% 的 run），砍掉的是尚未兌現的
   反轉行情而非壞單 → 事後 ρ<0 不可經出場參數變現，與 spec 動機段「事後量、不可交易」一致。
2. **通道族改善 = 交易數與成本**：donch M↑／zz kz↑ 的改善量與 legs 減少同步（valid legs：zz kz3
   3,472 → kz6 1,162，−67%；donch_N20 4,016 → 3,102）。gross 面（TSV `pooled_valid_gross_bps`）：
   donch 全負（N20 M=N −27.2k、N55 M=N −13.8k）＝ L-S6-01「突破族 gross 本身負」的成本面緩解；
   zz 於 kz∈{2,4,6} gross 為正（+6.8k / +9.6k / +3.8k）但不足覆蓋 legs×7bp（kz4 需 15.3k），
   ＝「統計活/經濟死」簽名；兩族皆非 edge。
3. 出場參數軸對 census 8 臂（可執行口徑）**無呈報候選**；建議記 lesson 收口，不擴臂。
