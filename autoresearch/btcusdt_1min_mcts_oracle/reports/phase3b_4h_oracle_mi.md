# Phase 3 路徑 B — G0：4H Oracle features-MI 診斷（TF 選擇 gate）

> Campaign: HTF Pivot（`exp/btc-htf-pivot`）。立項依據 reports/phase3_decision.md。
> 產出時間: 2026-06-01。工具：`tools/mcts_oracle/oracle_analyzer_4h.py`（改編自 1D 版）。
> 目的（OQ-29）：定位 4H oracle MI 於 1MIN(0.0135) 與 1D(0.0466) 之間，決定路徑 B 起步 TF。

## §1 結果

| TF | best single MI | vs 1MIN | n_train (D60) | n_valid (D60) | entry FLAT % |
|---|---|---|---|---|---|
| 1MIN（L-MO01, D60）| 0.0135 | 1× | ~1.6M | 687,639 | **52%** |
| **4H（本次, D60）** | **0.0249** | **1.84×** | ~6,638 | ~2,813 | **5%** |
| 1D（L-MO07, D20）| 0.0466 | 3.45× | ~1,100 | ~458 | 3% |

- **MI 隨 TF 單調上升**：0.0135 → 0.0249 → 0.0466，4H 居中（符合 L-MO05-rev cross-TF IC 單調上升的趨勢）。
- 4H top features：`MS_Return_1`(0.0249)、`Low_Position_vH100`、`MS_BodyRatio_5`、`Volatility_Ratio`、`Lower_Shadow`——單 bar 報酬 / gap 結構為主（對齊 L-MO06「15min–1h alpha 集中於單 bar gap 結構」）。
- D30 vs D60：MI 0.0204 → 0.0249（D60 略高）；entry dist 跨 D 穩定。
- 完整：`features_mi_4h_D60_valid.tsv` / `features_mi_4h_D30_valid.tsv` / `oracle_4h_strategy_metrics.tsv`。oracle parquet 落地 `oracle_signals/BTCUSDT_4h_D{30,60}_valid.parquet`。

## §2 三 TF 取捨

| 維度 | 1MIN | 4H | 1D |
|---|---|---|---|
| best MI | 0.0135 | **0.0249（1.84×）** | 0.0466（3.45×）|
| n_train | 1.6M（充足）| **~6,600（堪用）** | ~1,100（**過小**）|
| always-hold 風險 | **高**（FLAT 52%）| **低**（FLAT 5%）| 低（FLAT 3%）|
| 50× 清算尾部 | 嚴重（已證爆倉）| 較輕（decision points 少）| 最輕 |
| 已知狀態 | 8 campaigns NoGo | **未試** | L-MO07 邊際可行但樣本警告 |

**4H 是樣本量 × MI × always-hold 風險的綜合甜蜜點**：
1. MI 1.84× 1MIN（真實 lift）；
2. n_train ~6,600 = 1D 的 **6×**（PPO 收斂風險遠低於 1D 的 1,100）；
3. **FLAT 僅 5% → oracle 幾乎恆方向 → always-hold 結構性不再是最優解**（直接針對 Phase 2 L-MO11 的崩潰模式）。

## §3 誠實警語（絕對水平）

- 即便 4H best MI 0.0249，仍**遠低於 design.md §4.6 的「features 可重建 oracle」門檻 0.3**（12× 差距）；1D 0.0466 亦差 6×。
- 故路徑 B 是「現有最佳一搏」而非高信心方案。**MI 絕對值低意味 RL 仍可能無法把 oracle edge 轉成獲利**——但 4H 同時改善「樣本」「always-hold 風險」「清算尾部」三項，是 reward 路徑（已窮盡）外**唯一動到結構的可行 lever**。
- 註：cross-TF **IC**（L-MO05-rev：6H 0.153 / 1D 0.234）比 MI 樂觀得多；IC 量「forward-return 線性可預測性」、MI 量「oracle 離散決策可重建性」，兩者不同。4H IC 預期 ~0.10–0.13（介於 1H 0.075 與 6H 0.153），仍是正向佐證。

## §4 決策

**選 4H 進路徑 B 的 RL campaign（B1）。** 理由見 §2：1D 樣本過小、1MIN 已證 NoGo，4H 為唯一綜合甜蜜點。

### B1 設計草案（待人工確認後啟動）
- 生成 4H v3 cache（`Datas/BTCUSDT_4h_v3.npy`）via process2npy（需加 4H 支援）
- config：繼承 baseline §A 冠軍 PPO/Network；`kline_freq` 改 4H；feedback=raw_pnl（avoid shaping 混淆）或評估 aux head 重用 4H oracle（MI 仍低，aux 預期同 Phase 2 邊際）
- env：4H 無 intraday settlement → `settlement_times=[]`、`allow_day_trading` 視策略定
- 訓練計畫：Smoke → 500K probe（Win Rate / CAGR vs always-hold）→ 3M
- **Kill gate**：500K 後若仍 always-hold 或 CAGR 未脫離負區 → 4H 亦結構性不可達 → 評估 1D 或 pivot 標的

## §6 B1 probe（4H RL 500K）

前置工程：`params.kline_freq` 加 `4HOUR`；`tools/make_htf_cache.py` 從 1MIN raw 重採樣 →
v3 process → `Datas/BTCUSDT_4hour_v3.npy` (16774×106, 101 features)。train 6629 / valid 2842 / test 7303。

### B1a — raw_pnl（GateFail，發現 reward-scale bug）
500K 結果：value_loss 29 → **4,737,240**（爆炸）、explained_variance ~0、entropy 卡 max（政策沒學動）、
Trades=0；CAGR「3,721,303」為退化 50× buy-and-hold 撞 valid 牛市的假象（非學到的技能）。
**根因**：`raw_pnl=ΔPV/initial` **無界**，4H×50× 單 bar PV swing -13~+1090 → value loss 淹沒 policy gradient。
raw_pnl 僅在 1MIN 小 bar 勉強可用；**高 TF / 高槓桿必須 bounded reward**。

### B1b — bounded sortino（乾淨 TF 單變因，GateFail = always-hold）
修正：B1 無 V* aux → redline #4（raw_pnl）不適用。改用 1MIN 冠軍 `risk_adjusted_sortino`
（tanh 有界、risk_return_scale 0.05），metric 配對 `sortino_ratio`。探索變因 = **純取樣率（1MIN→4H）**。

500K 結果：**PPO 訓練乾淨**（value_loss 21→62、explained_variance 0.908、entropy -0.69→-0.27 正常收斂）
——與 B1a 的爆炸對比，證明 bounded reward 修正成功。但 **policy 收斂為 always-hold**：
3 eval 點全部 Trades=0、TotAssets 鎖初始 10000、所有 valid 指標 0。

判讀：env 第 210 行已將 hold+無倉 reward 歸 0；但是否真負 EV vs sortino L-V01 artifact 由 B2 disambiguate。

### B2 — combined_v2 冠軍權重（反 always-hold；GateFail = trade-and-lose）
動機：combined_v2 + longShort campaign 證明 always-hold 是 sortino 的 **L-V01「0-trade Hold best-model」artifact**，
combined_v2 四桶權重可破（w_hold_pos 0.5 / w_open 1.0 / w_hold_flat 0.1 / RSI band 0.49/0.51，T011/T014 收斂）。
套用至 4H + single_longShort（4H oracle 45% short / 51% long）。

500K 結果（PPO 乾淨：value_loss 3.4、EV 0.906、entropy 收斂）：
- **打破 always-hold**：164K Trades 0.5、TotAssets 從 10000 變動 → 證實 B1b always-hold 確為 sortino artifact（用戶 pushback 正確）。
- **但一交易就賠到近破產**：TotAssets 1628→770→968、CAGR -1.0/-0.5/-0.5、MaxDD 0.86-0.94。

**這反過來確認底層負 EV 為真**（非 reward artifact）：強制交易 → 賠錢，與 1MIN combined_v2 的 CAGR 0/-0.5 ceiling 一致。

### 小結：4H 完整複製 1MIN dichotomy
| reward | 1MIN | 4H |
|---|---|---|
| sortino/raw_pnl | always-hold | always-hold（B1b）|
| combined_v2（會交易）| trade → CAGR -0.5（L-D10）| trade → CAGR -0.5/-1.0（B2）|

**-0.5 CAGR ceiling（L-D10 50× 清算 trap）跨 TF 不變**；4H 的 MI 1.84× + 較輕清算尾部仍不足。
唯一未測且理論能解清算尾部的 lever = **position sizing**（leverage 紅線；`position_ratio` 預設 0.85，非 leverage）。
STOP 等人工決策。

## §5 Open Questions

| ID | 問題 |
|---|---|
| OQ-29 | ✅ **已解**：4H MI 0.0249，介於 1MIN/1D，1.84× lift；4H 為甜蜜點 |
| OQ-32（新）| 4H 取樣下，process2npy 是否需新增 4H resample 分支？（B1 前置工程）|
| OQ-33（新）| 4H RL 用 raw_pnl 還是重用 aux head（4H oracle）？MI 仍低，aux 預期邊際——B1 先 raw_pnl baseline |
