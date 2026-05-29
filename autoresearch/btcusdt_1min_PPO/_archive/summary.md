# BTCUSDT 1min PPO 調參總結報告（Trial 003–020）

**生成日期**：2026-04-20

---

## 一、實驗概覽

| 項目 | 值 |
|------|----|
| 總 Trial 數 | 18 次（003–020） |
| 時間區間 | 2026-04-15 至 2026-04-19 |
| 最佳成績 | **Sharpe=2.662 / Sortino=12.775**（Trial 015） |
| 最佳 Checkpoint Peak | **Sharpe=2.662**（step 983040） |
| 槓桿 | 50x（全程） |

---

## 二、調參演進路徑

### 第一階段：穩定訓練基礎（003–009）

| Trial | 關鍵變更 | 結果 | 診斷 |
|-------|---------|------|------|
| 003 | 基線 lr=0.0003 | 爆倉 | lr 過高 → KL spike + value_loss 崩潰 |
| 004 | lr→0.0001 | 不交易 | entropy 崩塌，模型規避 risk_adjusted 懲罰 |
| 005 | ent_coef→0.03 | 爆倉 | KL 更大，risk_drawdown_weight=1.0 根源 |
| 006 | risk_dw→0.3 | 不交易（peak=0.122） | ent_coef=0.01 仍太低 |
| 007 | ent_coef→0.02 | peak=**1.250** | 後期 clip_range=0.2 過激 |
| 008 | clip_range→0.15 | peak=**1.936** | value function 不穩定，batch_size 不足 |
| 009 | batch_size→4096 | peak=**2.127** | explained_variance 顯著改善，但仍後期崩潰 |

### 第二階段：Feedback 類型實驗（010–011）

| Trial | Feedback | 結果 |
|-------|---------|------|
| 010 | kline | 穩定但 Sharpe 無法正值（無 portfolio 意識）|
| 011 | combined | peak=**2.662**，最終 Sharpe=-24.96（後期崩潰最嚴重）|

**關鍵發現**：009 與 011 峰值步驟完全相同（**983040 步**），確認根源是**訓練時間過長**，而非 feedback 類型。

### 第三階段：嘗試各種抑制後期崩潰的方法（012–014）

| Trial | 嘗試方向 | 結果 | 結論 |
|-------|---------|------|------|
| 012 | lr→0.00003 | 不交易 | lr 太低無法起步，確立 lr=[0.00003, 0.0001] 邊界 |
| 013 | max_grad_norm→0.2 | peak=1.008（退步） | 限制梯度削弱學習能力 |
| 014 | risk_sharpe_weight→0.5 | peak=1.039 | 洞察：**enable_earlystop=false 才是根本問題** |

### 第四階段：早停突破（015）✅

**Trial 015 是整個實驗的轉捩點。**

啟用 `enable_earlystop=true` 後，訓練在 step 983040 自動停止，完全消除越峰崩潰：

| 指標 | 值 |
|------|----|
| **最終 Sharpe** | **2.661808（首次正值）** |
| Sortino | 12.775456 |
| Max Drawdown | 0.947105 |
| CAGR | -0.980742（驗證集虧損）|
| Win Rate | 0.60 |
| Profit Factor | 2.201 |
| Total Trades | 20 |

### 第五階段：從 015 出發的精調（016–020）

Training_15 後，嘗試了 5 個方向，全部失敗：

| Trial | 嘗試方向 | 最終 Sharpe | 失敗原因 |
|-------|---------|------------|---------|
| 016 | risk_dw→0.5 | -6.821 | 過度保守，模型無法學習 |
| 017 | gae_lambda→0.98 | -2.406 | 長軌跡偏差在高槓桿下放大 |
| 018 | gamma→0.97 | -2.552 | 近視性過強，無法掌握持倉機會 |
| 019 | n_steps→8192 | 0.0（不交易） | advantage 估計過短視，threshold 縮短 |
| 020 | ent_coef→0.03 | -12.849 | 過擬合訓練集，驗證集泛化失敗 |

---

## 三、確認的最佳配置（Training_15）

```bash
uv run python main.py \
  --config configs/btcusdt_1min.yaml \
  --run.enable_earlystop true \
  --ppo.learning_rate 0.0001 \
  --ppo.n_steps 16384 \
  --ppo.batch_size 4096 \
  --ppo.ent_coef 0.02 \
  --ppo.clip_range 0.15 \
  --ppo.gamma 0.99 \
  --ppo.gae_lambda 0.95 \
  --ppo.max_grad_norm 0.5 \
  --feedback.feedback_type combined \
  --feedback.risk_sharpe_weight 1.0 \
  --feedback.risk_drawdown_weight 0.3
```

---

## 四、各參數有效邊界（已確認）

| 參數 | 太低 | 最佳 | 太高 |
|------|------|------|------|
| `learning_rate` | 0.00003（不交易）| **0.0001** | 0.0003（爆倉）|
| `ent_coef` | 0.01（不交易）| **0.02** | 0.03（過擬合）|
| `clip_range` | — | **0.15** | 0.2（後期不穩定）|
| `batch_size` | 2048（value 不穩）| **4096** | — |
| `n_steps` | 8192（短視）| **16384** | — |
| `risk_drawdown_weight` | — | **0.3** | 0.5（過保守）|
| `gae_lambda` | — | **0.95** | 0.98（高槓桿下偏差大）|
| `gamma` | 0.97（短視）| **0.99** | — |
| `max_grad_norm` | 0.2（削弱學習）| **0.5** | — |
| `feedback` | kline alone（無 portfolio 意識）| **combined** | — |

---

## 五、核心發現與教訓

1. **早停是必要條件**：50x 槓桿下模型存在固定峰值步數（983040），不啟用早停必然導致後期崩潰，任何 lr/clip/reward 調整都是治標。

2. **Feedback 類型選擇**：
   - `kline`：穩定但無效（Sharpe 無法正值）
   - `risk_adjusted`：有效但不穩定（非定態 reward，portfolio 狀態改變導致學習目標漂移）
   - `combined`：最佳組合，需搭配早停

3. **Training_15 配置的高度敏感性**：從最佳點出發的所有 5 次探索均失敗，說明當前配置處於局部最優，周圍參數空間陡峭。

4. **未解決的問題**：CAGR=-0.98（驗證集 portfolio 絕對虧損），Max Drawdown=0.947，反映 50x 槓桿下即使 Sharpe 高仍有顯著虧損風險。

---

## 六、下一步方向（Trial 021+）

- **Trial 021**：恢復 Training_15 所有參數，改用 `feedback=risk_adjusted` + 早停，觀察單純 portfolio 獎勵搭配早停是否改善 CAGR
- **後續方向**：考慮降低槓桿（如 10x）以改善 CAGR 與 Max Drawdown，或嘗試動態槓桿模式（`single_long_leverage`）
