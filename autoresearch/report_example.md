# {TRIAL_ID} 訓練報告

> **報告存放位置**：`autoresearch/<config>_<theme>/reports/<prefix>_{TRIAL_ID}.md`
> 前綴：PPO=`ppo_`、Network=`net_`、Feedback=`fb_`、Data=`data_{PV}_`、Debug=`bug_`

**日期**：{DATE} | **Config**：{CONFIG} | **Campaign**：{theme} | **Trial**：{TRIAL_ID} | **研究類型**：{PPO / Network / Feedback / Data / Debug}

---

## 1. 實驗設定

| 欄位 | 值 |
|------|-----|
| Trial ID | `{project_name}` |
| 研究類型 | PPO / Network / Feedback / Data / Debug |
| Git Hash | `{git rev-parse --short HEAD 訓練啟動前}` |
| 時間戳 | {YYYY-MM-DD HH:MM} |
| Config 檔案 | `configs/{CONFIG}.yaml` |
| Branch | `research/<UNIVERSE>-<FAMILY>-<seq>` |
| Platform | `PLATFORM_VERSION`；`data_manifest_hash` |
| 資料版本 | `data_artifacts_hash`；逐檔 `data_artifacts`（path ＋ sha256，見 `principles/data_contracts.md` §4.3） |

### 訓練命令

```bash
（完整 bash 指令，可直接重現）
```

### 參數 Diff（vs {PREV_TRIAL_ID}）

| 參數 | 前次值 | 本次值 |
|------|--------|--------|
| {changed_param} | {prev_value} | {curr_value} |

---

## 2. 超參數快照

（依研究類型列對應表；參考 playbook 表頭）

---

## 3. 曲線分析 + 對齊原則表

### 3.1 觀察

（PNG / structured metrics 觀察：entropy_loss、clip_fraction、explained_variance、value_loss、reward 趨勢、total_trades）

### 3.2 推理

（依 _curve_analysis.md 原則 1-5 + playbook 原則 6+ 推理）

### 3.3 對齊原則表（**強制**——若本次改動命中 [_common.md §3](./_common.md) 表）

| 原則 ID | 是否對齊 | 證據 / 偏離理由 |
|---|---|---|
| P-RL-01 | ✓ / ◐ / ✗ | ... |
| P-RL-07 | ✓ / ◐ / ✗ | ... |
| P-RL-08 | ✓ / ◐ / ✗ | ... |

`✓` 對齊；`◐` 部分對齊；`✗` 偏離（偏離理由必填）。
完整 10 條原則見 [rl_design_principles.md](./rl_design_principles.md)。

---

## 4. 評估結果

### 本次指標

| 指標 | 值 |
|------|----|
| Sharpe Ratio | {sharpe} |
| Sortino Ratio | {sortino} |
| CAGR | {cagr} |
| Max Drawdown | {max_drawdown} |
| Win Rate | {win_rate} |
| Total Trades | {total_trades} |

### compare_runs.py 標準化 improvement

（原樣貼上 `tools/compare_runs.py --output md` 的 markdown 表格與 decision 字串）

### 歷史比較（最近 5 trials，從 TSV 讀取）

| Trial | Sharpe | Sortino | CAGR | Max DD | Win Rate | Decision |
|-------|--------|---------|------|--------|----------|----------|
（最近 5 筆，本次標 **bold**）

---

## 5. 決策

- **Decision**：{Keep / Noise / Refine / Saturate / Converge / Crash / GateFail}
- **下一步**：{下輪打算調整的方向與原因}

---

## 6. 完整診斷

> 此段取代舊版 TSV `diagnosis` 欄位。不受寬度限制，可詳述。
> **偏離原則的 trial 若為 Noise / Crash**，必須明確引用偏離的 P-RL-NN（[_common.md §3](./_common.md)）。

（完整文字診斷：reward 結構、PPO 行為、與 baseline 比較細節、edge case 觀察、與既有 Lesson 的對照）

---

## 7. 附件

- 訓練曲線：`plots/{project_name}/`
- TensorBoard：`runs/{project_name}/{TRAINING_DIR}/`
- 結構化指標：`plots/{project_name}/{TRAINING_DIR}_metrics.{csv,json}`
