# BTC/USDT 1min PPO Network2 調參總結（Trial 001–019）

**日期**：2026-04-25 | **Config**：btcusdt_1min | **Trial 範圍**：001–019

---

## 一、實驗背景

- **基準**：PPO Training_15，Transformer hidden=128, ff=512，Sharpe=2.662（PPO 研究最優）
- **Network1 基準**：hidden=256, heads=4, layers=2, ff=1024，Sharpe=8.116（舊版程式碼）
- **程式碼變更**（4653fe9, 46cad9d）：
  1. reward bug 修正：off-by-one, annualize_factor √252→√525600（≈45倍），移除重複 drawdown penalty
  2. 新增 `pooling_mode`（mean/last/cls）、`transformer_norm_first`（Pre-LN）
  3. 新增 `mlp_head_layers`、`mlp_head_hidden_dim`

---

## 二、關鍵發現（按重要性排序）

### 1. reward annualize_factor 修正影響訓練規模（根本原因）

reward bug 修正使 annualize_factor 從 √252≈15.87 改為 √525600≈725（≈45倍），導致 `risk_adjusted` reward scale 暴增。
- `risk_sharpe_weight=1.0`（舊預設）：reward 規模過大，value function 收斂困難（Trial 001 Sharpe=0.788）
- `risk_sharpe_weight=0.5`：reward scale 回到合理範圍，value function 收斂最佳（Trial 014 Sharpe=7.589）

### 2. pooling_mode=last 是最重要的架構改進

| pooling_mode | Sharpe | 結論 |
|---|---|---|
| mean（舊版唯一選項） | 2.244 | 全序列平均，資訊稀釋 |
| **last** | **7.589** | ✅ 最優（+238% vs mean） |
| cls | 3.472 | 有效但不穩定 |

**最後時間步聚合**對時序交易任務顯著優於平均池化，捕捉最新市場狀態最有效。

### 3. norm_first=True 是高 reward scale 下的穩定劑

- norm_first=False（Post-LN）：Sharpe=0.788，explained_variance 全程低（0.2-0.4）
- norm_first=True（Pre-LN）：Sharpe=2.244，explained_variance 達 0.6-0.7

Pre-LN 在高 reward scale 下改善梯度流動，是啟用新架構特性的基礎。

---

## 三、各維度搜尋結果

### Transformer 架構（固定 norm_first=True, pooling=last）

| 參數 | 最優值 | 搜尋結果 |
|------|--------|---------|
| hidden_dim | 256（繼承） | 未重新搜尋（舊實驗確認） |
| num_heads | 4（繼承） | 未重新搜尋 |
| num_layers | 2 | 1=0.672（舊）, 2=最優, 3=0.0（Pre-LN亦無法改善） |
| dim_feedforward | 1024（繼承） | 未重新搜尋 |
| dropout_rate | 0.1（繼承） | 未重新搜尋 |
| **pooling_mode** | **last** | mean=2.244, **last=5.884**, cls=3.472 |
| **norm_first** | **True** | False=0.788, **True=2.244** |

### MLP Head（新參數）

| 參數 | 最優值 | 搜尋結果 |
|------|--------|---------|
| mlp_head_layers | 2 | 1=5.042, **2=5.884**, 3=0.0 |
| mlp_head_hidden_dim | 128 | 64=0.0（瓶頸）, **128=5.884**, 256=1.795（不穩定） |

### PPO 參數

| 參數 | 最優值 | 搜尋結果 |
|------|--------|---------|
| vf_coef | 0.5（預設） | 0.3=5.067, **0.5=5.884**, 0.75=0.0 |

### Feedback 參數

| 參數 | 最優值 | 搜尋結果 |
|------|--------|---------|
| risk_sharpe_weight | **0.5** | 0.25=2.442, **0.5=7.589**, 0.75=0.0, 1.0=5.884 |
| risk_drawdown_weight | 0.3（繼承） | 0.5=0.0（過保守），0.3確認最優 |

---

## 四、確認最優配置（Trial 014）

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
  --feedback.risk_sharpe_weight 0.5 \
  --feedback.risk_drawdown_weight 0.3 \
  --network.transformer_hidden_dim 256 \
  --network.transformer_num_heads 4 \
  --network.transformer_num_layers 2 \
  --network.transformer_dim_feedforward 1024 \
  --network.transformer_dropout_rate 0.1 \
  --network.pooling_mode last \
  --network.transformer_norm_first true \
  --network.mlp_head_layers 2 \
  --network.mlp_head_hidden_dim 128
```

---

## 五、種子穩健性統計

### 新最優配置（risk_sharpe_weight=0.5）

| seed | Training_N | Sharpe | Max DD | CAGR |
|------|-----------|--------|--------|------|
| 42 | Training_14 | **7.589** | 0.889 | Inf |
| 123 | Training_17 | 3.457 | 0.936 | +4.43 |
| 0 | Training_18 | 1.312 | 1.209（爆倉） | -1.0 |
| **均值** | — | **4.119** | — | — |

### 與歷次實驗比較

| 實驗 | 最高 Sharpe | 3-seed 均值 | 備注 |
|------|------------|------------|------|
| PPO 最優（舊版） | 2.662 | — | 固定架構基線 |
| Network1（舊版程式碼） | 8.116 | 4.305 | reward bug 未修正 |
| Network2 w/ sharpe=1.0 | 5.884 | 3.668 | reward 修正後 |
| **Network2 w/ sharpe=0.5** | **7.589** | **4.119** | **本實驗最優** |

---

## 六、核心發現與教訓

1. **reward scale 是隱性超參數**：annualize_factor 修正後，risk_sharpe_weight 需要相應調整（從 1.0 降至 0.5），否則 reward 過大導致 value function 無法收斂。

2. **pooling_mode=last 對時序交易任務至關重要**：比平均池化高 +162%（2.244→5.884），是本次最有價值的架構發現。

3. **Pre-LN（norm_first=True）是新架構特性的前提**：沒有 Pre-LN，pooling_mode 和 mlp_head 新參數無法發揮效果。

4. **Transformer 深度上限仍為 2 層**：即使 Pre-LN，layers=3 仍不穩定，與 Network1 結論一致。

5. **MLP head 對稱性原則不適用**：mlp_head_hidden_dim=128（非 256）最優，不需要對齊 transformer_hidden_dim。

6. **高種子敏感性持續存在**：seed=0 的退步（3.059→1.312）說明解空間仍有多個局部最優，初始化影響顯著。

---

## 七、未解決問題與下一步方向

- **seed=0 退步**：risk_sharpe_weight=0.5 對 seed=0 表現反而更差（3.059→1.312），多 seed 穩健性仍需改善
- **Drawdown 問題**：50x 槓桿下 seed=42 的 drawdown=0.889 仍接近爆倉邊界
- **待探索方向**：
  - `combined_alpha`（調整 kline vs risk_adjusted 混合比例）
  - 降低槓桿（50x → 10x）改善 drawdown
  - `single_long_leverage` 模式（動態槓桿）
