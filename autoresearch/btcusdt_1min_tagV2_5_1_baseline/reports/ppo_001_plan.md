# Trial 001 — Baseline Anchor

**Date**：2026-05-12
**Git Hash**：待訓練啟動前 `git rev-parse --short HEAD`（預期 v2.5.1 tag 對應 commit）
**Skill**：`autoresearch/skills/ppo_research.md`
**目的**：在 v2.5.1（split fix + Sortino + hold-streak EMA）的 clean valid 下，建立新 baseline anchor，供後續 Phase 1 PPO 軸掃描比較。

## 配置來源

| 區段 | 值 | 來源 |
|---|---|---|
| yaml | feedback=risk_adjusted_sortino, metric=sortino_ratio, ent_coef=0.05, n_steps=16384, batch=2048, n_epochs=6, leverage=50, V2 cache | configs/btcusdt_1min.yaml（commit 7c599d6 後鎖入） |
| PPO override | clip_range=0.10, vf_coef=0.3 | Network3 Trial 013 ⭐⭐⭐（pre-split-fix 最佳，CAGR=+4.185 / DD=0.243） |
| Network override | dropout=0.2, dim_feedforward=256 | Network3 Trial 010, Trial 009 |
| Run | seed=42, enable_earlystop=true（覆寫 yaml false）, earlystop_warmup_rate=0.1（程式碼修改後驗證）, total_timesteps=3e6 | program.md Step 1 + ppo_research.md 固定參數 |

## 訓練命令

```bash
uv run python main.py \
  --config configs/btcusdt_1min.yaml \
  --run.seed 42 \
  --run.project_name btcusdt_1min_tagV2_5_1_baseline \
  --run.enable_earlystop true \
  --run.earlystop_warmup_rate 0.1 \
  --ppo.total_timesteps 3000000 \
  --ppo.clip_range 0.10 \
  --ppo.vf_coef 0.3 \
  --network.transformer_dropout_rate 0.2 \
  --network.transformer_dim_feedforward 256
```

## 預期觀察

- **L-D10 預測**：`eval_on_valid_set/total_assets_max` 在 327K step 後跌至 ~$1990 並持平（42.5× 結構天花板）
- **若打破預期**：trading-real CAGR > 0 → 表示 hold-streak EMA 或 split fix 改變了 reward 動態，需 multi-seed 驗證
- **若符合預期**：本 trial 仍作 anchor，後續 Phase 1 以「打破 $1990 ceiling」為單一目標，否則直接寫 final_report 結案

## 監控觸發條件

依 program.md Step 2 監控迴圈，每 30 分鐘 `tools/monitor_training.py`：
- `should_kill=true` → kill + decision=Crash, diagnosis=EarlyKill
- 自然完成 → Step 3 繪圖 / Step 4 分析 / Step 5 讀取 / Step 6 記錄 / Step 7 決策
