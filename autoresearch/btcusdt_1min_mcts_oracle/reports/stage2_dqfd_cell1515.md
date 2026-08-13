# Stage 2 — cell (Δ15, h15) DQfD 引導探索 G1 裁決報告

> 規格：[PROMPT_stage2_dqfd_cell1515.md](../PROMPT_stage2_dqfd_cell1515.md)（§9 七項裁決 `2f1d63e`；§9-6 修正 `94c2149`）。
> 執行：2026-08-13，worktree `worktree/s2-dqfd-cell1515`（工具 `847b68f` / config `d67ec54`）。
> 讀數 TSV：[stage2_results.tsv](stage2_results.tsv)（`*_fix` 列 = 修正 runner 字典序選檔 bug 後的**真 best**；同 label 非 fix 列為次佳 checkpoint，model_path 可溯源）。

## TL;DR — 結案條款觸發（§4 預測 5）

**G1 的 A0/A1 於 F3/F4 皆無 fold-win（無一勝 B2）→ Stage 2 依預登記結案：DQfD 在已證訊號操作點仍不敵監督規則。B2（τ0.6 監督執行器）升格 saga 最終部署候選（與 R-CT01/R-DC01 並列）。G2/G3 幾何臂與 F1/F2 依預算條款不展開。**

但本輪產出 saga 的一個**首次**（記錄件 R-S2-A1F3，非部署候選）：

> **A1（DQfD）/F3 best checkpoint（2.21M steps）全段 valid 重放 net +52.6 bps/day，
> econ gate 全套 PASS**（shift-null p=0.000、月度集中度 0.40、799 trades）、
> **勝 always-long 1.85×**（+28.5）——19 輪監督 saga + 歷次 RL 全滅以來，第一個在
> 完整 null/集中度紀律下過關的 RL 臂全段重放正讀數。capture 2.9%（B2 = 4.6%）。
> caveats（不可部署的理由）：單 fold（F4 −14.9 不轉移）、單 seed、best-model
> 選擇即在判讀段上（B2 無此偏差）、低於 B2。

## §1 主結果矩陣（argmax 執行器；net bps/day @1×，1min replay_1x taker 7bps/side）

| 臂 | fold | best ckpt（steps） | best net | gate | vs AL | final net（3M） |
|---|---|---|---|---|---|---|
| **A1 DQfD** | F3 | 2,211,840 | **+52.63** | **PASS**（p=0.000, conc 0.40） | **+24.2** | −99.56 |
| **A1 DQfD** | F4 | 2,129,920 | −14.91 | – | −36.6 | −12.75 |
| A0 無注入 | F3 | 1,556,480 | +20.58 | –（conc 0.59） | −7.9 | −57.91 |
| A0 無注入 | F4 | 1,966,080 | +10.62 | –（conc 1.47） | −11.0 | +4.61（p 0.235） |
| B1 always-long | F3 / F4 | — | +28.47 / +21.65 | — | — | — |
| **B2 τ0.6 GBDT** | F3 / F4 | — | **+81.68 / +82.59** | PASS | +53.2 / +60.9 | — |
| B0 FLAT | — | — | 0 | — | — | — |

- **fold-win = 0/8**（所有 RL 讀數 < B2）→ 結案條款；seed 複製與 G2/G3/F1–F2 不啟動。
- 遲滯 τ0.6 robustness 欄全數退化（0–14 trades）：熵全程 ≈ ln3（無塌縮），masked 機率從未過 0.6 → 該執行器對高熵 PPO 策略不適用（工具語義記錄，非訊號證據）。
- A1/F3 best 形態：long_share 0.54、flat_share 0.28、799 trades（~4.4/day）——與 B2（long_share 0.60–0.70、flat≈0）不同的「有 FLAT 通道」解。

## §2 訓練動態（TB，三讀點 first/mid/last）

| 量 | A1/F3 | A1/F4 | A0/F3 | A0/F4 |
|---|---|---|---|---|
| entropy（nats） | 1.096→1.093→1.075 | 1.096→1.092→1.086 | 1.097→1.092→1.077 | 同型態 |
| demo_forced_frac | 0.229→0（@1.5M，按 schedule） | 同 | —（無注入） | — |
| 真 best 落點 | 2.21M | 2.13M | 1.56M | 1.97M |

1. **熵無塌縮**（全程 ≈ ln3，與 1min 歷史訓練的熵崩潰型態相反）——決策頻率降 15× + trade-level 結算本身改變了訓練動態；deterministic argmax 仍給出非平凡策略。
2. **四個 run 的真 best 全部落在 1.5M–2.2M（退火尾段～剛結束），final（3M）全部顯著劣化**（A1/F3：+52.6 → −99.6）。DQfD 增益不自持：退火歸零後 on-policy 更新把行為推回放血。
3. **A1−A0 歸因分裂**：F3 上 +32.0 bps/day（且僅 A1 過 gate）；F4 上 −25.5（A1 反而更差）。注入的邊際貢獻不跨 fold 複製——單 seed 下不能宣稱「DQfD 有效」，只能宣稱「F3 存在一個由注入到達的 gate-PASS checkpoint」。

## §3 預登記預測對照（§4，先押注後對答案）

| # | 預測 | 實測 | 判定 |
|---|---|---|---|
| 1 | A0 複現 saga（FLAT 塌縮或破產、capture ≈0） | 終態放血 ✓（final −57.9/+4.6 平庸）；但 best-checkpoint 層 +20.6/+10.6 非零（不過 gate） | 部分 |
| 2 | A1 訓練期指標顯著優於 A0 | 熵/loss 無可辨差；best 重放 F3 A1≫A0、F4 A1<A0 | 部分（fold 分裂） |
| 3 | 主賭注：A1 落 (B0, B2]、不勝 B2 | F3 ✓ 正中（+52.6 ∈ (0, 81.7]，且過 gate）；F4 ✗（−14.9 < B0） | F3 ✓ / F4 ✗ |
| 4 | G3 與 G1 終態無差 → 清算幾何非 binding | 未跑（G1 無勝績，條款不展開） | — |
| 5 | 全滅 → 結案、B2 升格 | **觸發** | ✓ |

## §4 裁決與後續

- **Stage 2 結案（NoGo）**：預登記 fold-win 定義下 RL 兩臂 0/8；oracle_tolerance campaign 收口。
- **B2 升格**：τ0.6 監督執行器（15min v5 特徵、market-only GBDT、(15,15) 狀態機）為 saga 部署候選之一，與 R-CT01（首選）/R-DC01（備援）並列——相對優勢：bps/day 量級（+82）遠高於 tape 級候選，相對弱點：正式 gate 僅 F3/F4（2021 regime）、佐證見 Stage 1 §3.4 caveats。
- **R-S2-A1F3 記錄件**：若未來重開 RL 軸，唯一值得繼承的觀察是「demo 退火尾段的 checkpoint 帶」——正確的追問是*為什麼 F3 可以、F4 不行*（fold regime 分析），以及 mid-anneal checkpoint 密集採樣，而非更多 reward/架構工程。重開門檻沿 L-MG01/L-DH01：先過離線 P&L 直測 gate。

## Lessons

- **L-S2-01**：DQfD demo forcing（行為端注入、env reward 學習）在已證訊號 cell 上可產生 gate-PASS 的 best checkpoint（saga RL 首次），但 (i) 增益不自持——退火歸零後終態全數退化；(ii) A1−A0 邊際不跨 fold 複製；(iii) 天花板仍被監督規則壓住（52.6 < 81.7）。「訊號存在 + 示範引導」不足以讓 on-policy RL 穩定超越直接監督。
- **L-S2-02**：(Δ,h) 約束的**資料頻率層實現**（15MIN env）可行且零 env 修改；15min + trade-level 結算下熵全程無塌縮（≈ln3）——歷史「熵崩潰時鐘」（L-EP01）是 1min 決策頻率的產物，非 PPO 在本資產的固有病。
- **L-S2-03**（工程）：best checkpoint 檔名以 total_assets 字串排序有字典序陷阱（9xxx > 21xxx）；G1 首輪 4 run 中 3 個 runner 誤選次佳，`*_fix` 列補正（runner 已改數值排序）。遲滯 τ 執行器需策略機率 >τ 才動作，對無塌縮高熵 PPO 全面退化。

## 產出

- [stage2_results.tsv](stage2_results.tsv)（22 列：4 run × best/final × argmax/hyst + fix 列）
- 訓練：`saved_models/s2_g1_{a0,a1}_{F3,F4}_s42/`（~5.6hr 總 wall-clock，2026-08-13 10:55–16:29）
- 工具鏈 commits：`847b68f`（code）、`d67ec54`（config）、runner 修正（本 commit）
