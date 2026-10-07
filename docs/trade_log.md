# Trade Log 欄位與異常判讀

> 文中以反引號標示的路徑一律以 repo 根為基準。總覽見 [`../README.md`](../README.md)。

## Trade Log 欄位說明（`logs/training/trade_log_*.csv`）

| 欄位 | 說明 |
|------|------|
| `predict_action` | RL 模型原始預測動作（0=Sell, 1=Buy, 2=Hold） |
| `action_type` | Broker 實際執行的動作（0=Sell, 1=Buy, 2=Hold） |
| `reward` | 當步驟的獎勵值 |
| `trade_success` | 交易是否成功執行 |
| `trade_amount` | 實際成交量 |
| `current_position` | 執行後的持倉量 |

## predict_action vs action_type 差異的意義

兩個欄位通常相同。**當 `predict_action != action_type` 時，代表第二道防線（`trading_rules.py`）觸發**：

- `broker.execute()` 呼叫 `trading_rules.is_trade_allowed()` 返回 `False`
- Broker 強制將動作改為 Hold（`action_type=2`）
- 此為硬性護欄（overnight 約束等），理論上不應在正常運作中頻繁出現
- 若大量出現，代表 action_masks（第一道防線）設定有誤，未能在前端阻擋非法動作

## reward 異常值參考

| 現象 | 原因 |
|------|------|
| 前 N 步 reward=0（N ≈ SHARPE_WINDOW=20） | `RiskAdjustedFeedback` 需要 21+ 筆 portfolio_history 才開始計算 |
| 首次計算 reward 出現巨大負值衝擊 | `_prev_sharpe` 初始化為 0，delta_sharpe 從 0 跳至實際（含年化因子 ~602x）|
| Hold 且無持倉期間出現正向 reward | rolling Sharpe 視窗中舊的負報酬老化移出，Sharpe 改善給正向 delta（設計缺陷）|
| reward ≈ 1e-14 顯示為極小值而非 0 | 浮點數精度問題，已在 `trading_environment.py` step() 加入 `abs(reward) < 1e-10` 鉗制 |
