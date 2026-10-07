# 交易規則雙層防線

> 文中以反引號標示的路徑一律以 repo 根為基準。總覽見 [`../README.md`](../README.md)。

交易約束透過兩道防線實現，各自職責明確：

| 層級 | 模組 | 職責 | 觸發後果 |
|------|------|------|---------|
| **第一道防線** | `action_masks.py` | 透過 action mask 引導 RL 模型學習合法行為 | 模型自我修正（軟性約束） |
| **第二道防線** | `trading_rules.py` | 程式邏輯守衛，確保執行層不違規 | 返回 `False` 代表程式碼有 bug（硬性護欄） |

`action_masks.py` 的兩條規則（優先順序 A > C）：

| 規則 | 觸發條件 | 效果 |
|------|---------|------|
| **Rule A** | `settlement_times 非空` + `allow_day_trading=True` | 接近結算視窗：無倉禁開；有倉禁加碼；T-1min 強制平倉 |
| **Rule C** | `settlement_times 非空` + `allow_day_trading=False` + 跨日有倉 | mask hold + 同方向加碼 → 強制平倉 |

> **設計原則**：Rule A 與 Rule C 以 `allow_day_trading` 互斥，不會同時觸發。`settlement_times=[]` 時兩條規則皆不生效（台股長線策略）。

**Profile 對應關係**：

| Profile | kline_freq | settlement_times | allow_day_trading | 觸發規則 |
|---------|-----------|-----------------|-------------------|---------|
| `tw_stock`（長線） | `1DAY` | `[]` | False | 無 |
| `tw_stock_swing`（波段） | `1MIN` | `["13:30"]` | False | Rule C（跨日後強制平倉） |
| `tw_stock_daytrading`（當沖） | `1MIN` | `["13:30"]` | True | Rule A（接近13:30強制平倉） |
| `btcusdt` | `1MIN` | `["00:00","08:00","16:00"]` | True | Rule A（每8小時結算視窗） |
