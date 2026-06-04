# OQ-34 Spot 決定性實驗 — Design + Gate

> 立項：2026-06-02。對接協調器：`debug_program.md`（離線/短訓診斷框架）。
> 必讀：[mcts_oracle closure](../btcusdt_1min_mcts_oracle/closure.md) / [_common.md](../_common.md) §11（單變數）
> Memory：`project_exposure_cost_axes_exhausted`、`project_mcts_oracle_phase2_closure`、
>          `feedback_leverage_off_limits`、`feedback_standalone_eval_homogeneity`、`feedback_short_training_pitfall`

---

## §0 立項邏輯：為何 spot 是「決定性」實驗

mcts_oracle 結案時兩個 root cause **並存且未拆開**：

| 根因 | 內容 | 既有證據 |
|---|---|---|
| **A** | observation 缺訊號 | oracle features-MI 跨所有 TF << 0.3；監督 GBM 僅 +1.43pp |
| **B** | leverage-50 清算尾部 × 弱 edge = 負 EV | 高 TF sweep 證偽「高 TF 繞清算」，清算尾部 leverage 驅動 |

**降曝險三軸（leverage↓ / position_ratio↓ / trading_cost↓）已全部跑過**（見 memory
`project_exposure_cost_axes_exhausted`）：position_ratio 0.5 把 DA 推到 0.732 卻 CAGR 仍 0、
leverage 10 同收斂 $1995。但它們**降低卻沒移除**清算尾部（perp leverage>1 即有清算）。

→ **spot（leverage=1）是這條降曝險曲線唯一未跑的端點，且是唯一能讓清算尾部完全歸零者。**
在「最有利條件」（無清算、無 funding）下若 edge 仍不存在，A 與 B 即被乾淨拆開。

## §1 實驗設計（單變數）

- **變更軸**：contract-type `perp → spot`，由 4 個欄位聯合定義（見 config 註解）：
  `leverage 50→1`、`margin_ratio→0`、`enable_funding_rate→false`、`settlement_times→[]`。
- **不變**：data（v2）、feedback（sortino）、PPO、position_ratio 0.85、trading_cost 0.0005、
  trading_direction long、env_mode single_long、total_timesteps 3M。
- **對照組**：standing baseline fix_data Trial 002（perp 50×，$1990 終態 CAGR≤0）——已存在，無需重跑。
- **成本**：沿用 `BTCUSDT_1min_v2.npy`（價格相同），無需新 cache。單次 3M 訓練。

## §2 執行指令

```bash
# 主實驗（3M，對齊 baseline 訓練長度）
uv run python main.py --config configs/btcusdt_1min_spot.yaml

# 可選：500K smoke 先看軌跡方向（非 verdict，memory: short_training_pitfall）
uv run python main.py --config configs/btcusdt_1min_spot.yaml --ppo.total_timesteps 500000 \
  --run.project_name btcusdt_1min_spot_oq34_smoke
```

> 禁止用 `--mode evaluate` 的 standalone trade_log 作主信號（會收斂於 bankruptcy attractor，
> memory: `standalone_eval_homogeneity`）。主信號 = tfevents `eval_on_valid_set/*`。

## §3 主信號與讀法

讀 `eval_on_valid_set/*`（valid 為主、test 交叉確認），**每個指標都要看時序**（L-D09：
read_metrics 取 best-Sharpe step 會在 liquidation 後虛高；spot 無清算故 L-D09 風險低，但仍交叉看）：

| 指標 | 用途 |
|---|---|
| `total_assets_max` 時序 | 是否真的 > $10000 並維持（非單點 lucky，L-V02） |
| CAGR | 主 verdict 量 |
| Win Rate | 方向 edge（> 0.50 = 有 edge） |
| Trades / episode | 是否 always-hold（Trades=0 → 退化，見 §5） |
| Sharpe / Sortino | 輔助；spot 下不易被 liquidation 污染 |

## §4 Gate 判準（三分支）

| 條件（valid **且** test 一致） | 結論 | 後續動作 |
|---|---|---|
| **CAGR > 0 且 Trades>0 且 WR>0.50** | **根因 B 主導**——清算尾部曾遮蔽可用 edge | spot 成為可行賽局；sizing/leverage 軸復活（但 perp 解禁仍需用戶定奪 `leverage_off_limits`）；可續調 spot 績效 |
| **CAGR ≤ 0 但 Trades>0 且 WR≈0.50** | **根因 A 主導（弱 edge 確認）** | 移除清算後仍無 edge → 降曝險/sizing 線**永久封死**；全力投新資料模態（Tier 1 / 當前 Kronos）。記 Lesson L-SPOT01 |
| **always-hold（Trades=0 / TotAssets 鎖 $10000）** | 不可判讀（見 §5 防呆） | 先排除 sortino L-V01 artifact 再下結論 |

> 量化門檻對齊 _common.md：CAGR>0 需在 valid+test 皆成立才算 PASS；單 split 正不算。

## §5 always-hold 防呆（L-V01 / L-NC sortino hold-bias）

fix_data 用 sortino feedback，已知有 hold-bias artifact（L-V01）。若 spot 也收斂 always-hold，
**不能直接判為「無 edge」**——可能只是 sortino 把不交易當最優。disambiguate：

1. 看訓練期 `ep_rew_mean` 與 `rollout` 是否「會交易但負 EV」（如 Path B B2）→ 若是，底層負 EV 為真（根因 A）。
2. 補一個 combined_v2 冠軍權重變體（w_hold_pos 0.5 / w_open 1.0）打破 always-hold（如 4H B2 做法）：
   - 若「打破 always-hold 但一交易就賠」→ 確認負 EV（根因 A）。
   - 若「打破後 CAGR>0」→ 根因 B（feedback 而非賽局問題）。

```bash
# always-hold 時的 disambiguation 變體（套 combined_v2 冠軍反 hold-bias）
uv run python main.py --config configs/btcusdt_1min_spot.yaml \
  --feedback.feedback_type combined --run.metric_for_best_model sharpe \
  --run.project_name btcusdt_1min_spot_oq34_combined
```

## §6 預期與風險

- **先驗傾向 A**：position_ratio 0.5（25× 曝險）已 CAGR=0，spot（0.85×）若仍 0 高度一致。
  但 spot 是端點，值得一次乾淨確認以「永久封死」整條降曝險/sizing 線（避免日後重挖）。
- 風險：sortino always-hold 污染 → 以 §5 兩步防呆化解。
- 紅線：spot leverage=1 不違反 `leverage_off_limits`（該紅線指「不把 leverage 當探索維度上調/下調搜參」，
  spot 是定義賽局而非調參；且 leverage=1 是系統 default 值）。

## §7 產出

- `gate.md`（本檔）。執行後新增：`reports/spot_001.md`、`research_tree.md`、結果回填 baseline.md §C（L-SPOT01）。
- 若 PASS（根因 B）：升級至用戶決策節點（perp 解禁）。
- 若 FAIL（根因 A）：記 Lesson 封死 sizing 線，研究資源全數導向 Tier 1 新資料模態。
