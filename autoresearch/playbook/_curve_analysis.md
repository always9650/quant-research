# Playbook：曲線分析共用原則

被 `ppo_research.md` / `network_research.md` / `feedback_research.md` / `data_research.md` 共同引用。

讀 PNG 時先**描述**現象，再依以下原則**推理**調整方向。skill 特有的「原則 6+」在各 skill 內補充。

---

## 原則 1 — `entropy_loss` 與 `clip_fraction` 組合（最重要的早期信號）
- entropy → 0 且 clip_fraction 低 → 策略過早收斂 → 提高 `ent_coef` / 提高 `dropout_rate`
- clip_fraction 持續 > 0.2 → 更新過激 → 降低 `clip_range` 或 `learning_rate`

## 原則 2 — `explained_variance` 評估 value function
- 持續偏低或為負 → value function 未收斂 → 增加 `n_steps` / `batch_size` / `hidden_dim` / `num_layers`
- 訓練初期偏低屬正常，看趨勢而非單點
- 快速收斂後停滯但 reward 仍震盪 → policy 跟不上 → 考慮放大 `dim_feedforward`

## 原則 3 — loss 穩定性判斷學習率與容量
- total loss 不降反升、reward 震盪劇烈 → `learning_rate` 過高
- `value_loss` 持續偏高且 `explained_variance` 低 → `batch_size` 不足或 `n_steps` 太小
- `value_loss` 先降後升（中後期反彈）→ 模型過大 → 減小 `hidden_dim` 或增加 `dropout_rate`

## 原則 4 — 多症狀時找根源
同時出現多個異常時，找最可能的共同根源（通常是 `learning_rate` 或 `n_steps`），每次只調整一個變數。

## 原則 5 — 結合歷史 trial，Sharpe 趨勢優先
同一方向連續調整 2 次且 Sharpe 未改善，即使曲線仍顯示相同症狀，也應改變探索方向。
