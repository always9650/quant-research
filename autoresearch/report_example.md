# {TRIAL_ID} 訓練報告

> **報告存放位置**：`autoresearch/{CONFIG}/reports/{prefix}_{TRIAL_ID}.md`
> PPO 研究前綴 `ppo_`，Network 研究前綴 `net_`。

**日期**：{DATE} | **Config**：{CONFIG} | **Trial**：{TRIAL_ID} | **研究類型**：{PPO / Network}

---

## 1. 實驗設定

| 欄位 | 值 |
|------|-----|
| Trial ID | `{CONFIG}_{TRIAL_ID}` |
| 研究類型 | PPO 超參數 / Transformer 架構 |
| Git Hash | `{執行 git rev-parse --short HEAD 於訓練啟動前}` |
| 時間戳 | {YYYY-MM-DD HH:MM} |
| Config 檔案 | `configs/{CONFIG}.yaml` |

### 訓練命令
```bash
（完整 bash 指令，可直接重現本次實驗）
```

### 參數 Diff（vs {PREV_TRIAL_ID}）
| 參數 | 前次值 | 本次值 |
|------|--------|--------|
| {changed_param} | {prev_value} | {curr_value} |

---

## 2. 超參數快照

### PPO 研究
| 參數 | 值 |
|------|----|
| learning_rate | {lr} |
| n_steps | {n_steps} |
| batch_size | {batch} |
| ent_coef | {ent_coef} |
| clip_range | {clip} |
| gamma | {gamma} |
| gae_lambda | {gae_lambda} |
| max_grad_norm | {max_grad_norm} |
| feedback | {feedback} |
| env_mode | {env_mode} |
| total_timesteps | {total_timesteps} |

### Network 研究（若適用，替換上表）
| 參數 | 值 |
|------|----|
| transformer_hidden_dim | {hidden_dim} |
| transformer_num_heads | {num_heads} |
| transformer_num_layers | {num_layers} |
| transformer_dim_feedforward | {dim_feedforward} |
| transformer_dropout_rate | {dropout_rate} |
| total_timesteps | {total_timesteps} |

---

## 3. 曲線分析

### 觀察
（描述 PNG 中觀察到的現象：entropy_loss、clip_fraction、explained_variance、value_loss、reward 趨勢等）

### 推理
（依 skill 中的 5 原則逐一判斷，說明調參 / 調架構的推理邏輯）

---

## 4. 評估結果

### 本次指標
| 指標 | 值 |
|------|----|
| Sharpe Ratio | {sharpe} |
| Max Drawdown | {max_drawdown} |
| CAGR | {cagr} |
| Win Rate | {win_rate} |
| Sortino Ratio | {sortino} |

### 歷史比較（最近 5 trials，從 results.tsv 讀取）
| Trial | Sharpe | Max DD | CAGR | Win Rate |
|-------|--------|--------|------|----------|
（列出最近 5 筆，本次標記為 **bold**）

---

## 5. 決策

- **Decision**：{keep / refine / change / crash}
- **Diagnosis**：{完整文字說明，不受 TSV 欄位寬度限制}
- **下一步**：{下一輪打算調整的方向與原因}

---

## 6. 附件

- 訓練曲線：`plots/{TRIAL_ID}/`
